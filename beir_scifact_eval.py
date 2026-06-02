"""
BEIR SciFacts benchmark evaluation with Milvus + Azure Blob Storage
====================================================================
Evaluates dense retrieval (sentence-transformers) on the BEIR SciFact dataset,
using Milvus as the vector store and Azure Blob Storage as the object backend.

SciFact stats:
  corpus  : 5,183 scientific abstracts
  queries : 300  test claims (fact-checking)
  metric  : NDCG@10, Recall@100, MAP

Pipeline:
  1. Download SciFact from HuggingFace / BEIR CDN
  2. Embed corpus with a sentence-transformer model
  3. Insert embeddings into a Milvus collection backed by Azure Blob Storage
  4. Embed queries and run ANN search
  5. Score with pytrec_eval (NDCG@10, MAP, Recall@100)

Usage:
  python beir_scifact_eval.py \
      --milvus-host localhost \
      --milvus-port 19530 \
      --model all-MiniLM-L6-v2 \
      --batch-size 256 \
      --top-k 100

Requirements: see requirements.txt
"""

import argparse
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
from beir import util
from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    MilvusClient,
    connections,
    utility,
)
from sentence_transformers import SentenceTransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

DATASET_NAME = "scifact"
COLLECTION_NAME = "beir_scifact"

# ── helpers ──────────────────────────────────────────────────────────────────

def download_dataset(data_path: Path) -> Path:
    """Download the SciFact dataset from the BEIR CDN if not already present."""
    dataset_dir = data_path / DATASET_NAME
    if dataset_dir.exists():
        log.info("Dataset already downloaded at %s", dataset_dir)
        return dataset_dir

    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{DATASET_NAME}.zip"
    log.info("Downloading SciFact dataset …")
    data_path.mkdir(parents=True, exist_ok=True)
    util.download_and_unzip(str(url), str(data_path))
    log.info("Dataset saved to %s", dataset_dir)
    return dataset_dir


def load_dataset(dataset_dir: Path):
    """Load corpus, queries, and qrels from disk."""
    log.info("Loading corpus, queries, and qrels …")
    corpus, queries, qrels = GenericDataLoader(
        data_folder=str(dataset_dir)
    ).load(split="test")
    log.info(
        "Loaded  corpus=%d  queries=%d  qrel-pairs=%d",
        len(corpus),
        len(queries),
        sum(len(v) for v in qrels.values()),
    )
    return corpus, queries, qrels


def embed_texts(
    texts: list[str],
    model: SentenceTransformer,
    batch_size: int,
    desc: str = "Embedding",
) -> np.ndarray:
    """Encode a list of texts into L2-normalised float32 vectors."""
    log.info("%s %d texts with batch_size=%d …", desc, len(texts), batch_size)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,  # cosine sim → inner product
        convert_to_numpy=True,
    )
    return embeddings.astype(np.float32)


# ── Milvus helpers ────────────────────────────────────────────────────────────

def connect_milvus(host: str, port: int, token: Optional[str] = None):
    """Connect to Milvus."""
    log.info("Connecting to Milvus at %s:%d …", host, port)
    kwargs = {"host": host, "port": str(port)}
    if token:
        kwargs["token"] = token
    connections.connect("default", **kwargs)
    log.info("Connected. Milvus version: %s", utility.get_server_version())


def get_or_create_collection(dim: int) -> Collection:
    """Return the Milvus collection, creating it if it does not exist."""
    if utility.has_collection(COLLECTION_NAME):
        log.info("Collection '%s' already exists, reusing it.", COLLECTION_NAME)
        col = Collection(COLLECTION_NAME)
        col.load()
        return col

    log.info("Creating collection '%s' (dim=%d) …", COLLECTION_NAME, dim)
    fields = [
        FieldSchema(name="doc_id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
        # Store title + text as a single payload string for retrieval
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
    ]
    schema = CollectionSchema(fields, description="BEIR SciFact corpus")
    col = Collection(name=COLLECTION_NAME, schema=schema)

    log.info("Building HNSW index on 'embedding' …")
    col.create_index(
        field_name="embedding",
        index_params={
            "metric_type": "IP",        # inner product (vectors are L2-normalised)
            "index_type": "HNSW",
            "params": {"M": 16, "efConstruction": 256},
        },
    )
    col.load()
    return col


def insert_corpus(
    col: Collection,
    corpus: dict,
    embeddings: np.ndarray,
    doc_ids: list[str],
    batch_size: int = 1000,
):
    """Insert corpus embeddings into Milvus in batches."""
    total = len(doc_ids)
    log.info("Inserting %d documents into Milvus …", total)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_ids = doc_ids[start:end]
        batch_embs = embeddings[start:end].tolist()
        # Truncate text to 4 KB to fit VARCHAR(4096)
        batch_texts = [
            (corpus[did]["title"] + " " + corpus[did]["text"])[:4095]
            for did in batch_ids
        ]
        col.insert([batch_ids, batch_embs, batch_texts])
        log.info("  inserted %d / %d", end, total)

    col.flush()
    log.info("Flush complete. Entity count: %d", col.num_entities)


def search_milvus(
    col: Collection,
    query_embeddings: np.ndarray,
    query_ids: list[str],
    top_k: int,
) -> dict[str, dict[str, float]]:
    """Run ANN search and return BEIR-compatible results dict."""
    log.info("Searching %d queries (top_k=%d) …", len(query_ids), top_k)
    results: dict[str, dict[str, float]] = {}

    search_params = {"metric_type": "IP", "params": {"ef": 512}}
    hits = col.search(
        data=query_embeddings.tolist(),
        anns_field="embedding",
        param=search_params,
        limit=top_k,
        output_fields=["doc_id"],
    )

    for qid, hit_list in zip(query_ids, hits):
        results[qid] = {h.entity.get("doc_id"): float(h.score) for h in hit_list}

    return results


# ── main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="BEIR SciFacts evaluation with Milvus")
    p.add_argument("--milvus-host", default="localhost", help="Milvus gRPC host")
    p.add_argument("--milvus-port", type=int, default=19530, help="Milvus gRPC port")
    p.add_argument("--milvus-token", default=None, help="Milvus auth token (user:password)")
    p.add_argument(
        "--model",
        default="all-MiniLM-L6-v2",
        help="Sentence-Transformers model name (HF Hub ID or local path). "
             "Suggested alternatives: BAAI/bge-small-en-v1.5, msmarco-distilbert-base-v4",
    )
    p.add_argument("--batch-size", type=int, default=256, help="Encoding batch size")
    p.add_argument("--top-k", type=int, default=100, help="Retrieval depth")
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path("./data"),
        help="Directory to download / cache the SciFact dataset",
    )
    p.add_argument(
        "--skip-insert",
        action="store_true",
        help="Skip embedding + inserting corpus (assume collection already populated)",
    )
    p.add_argument(
        "--drop-collection",
        action="store_true",
        help="Drop the Milvus collection before inserting (forces a fresh run)",
    )
    return p.parse_args()


def main():
    args = parse_args()

    # ── 1. Download & load dataset ──────────────────────────────────────────
    dataset_dir = download_dataset(args.data_dir)
    corpus, queries, qrels = load_dataset(dataset_dir)

    # ── 2. Load embedding model ─────────────────────────────────────────────
    log.info("Loading model '%s' …", args.model)
    model = SentenceTransformer(args.model)
    dim = model.get_sentence_embedding_dimension()
    log.info("Embedding dimension: %d", dim)

    # ── 3. Connect to Milvus ────────────────────────────────────────────────
    connect_milvus(args.milvus_host, args.milvus_port, args.milvus_token)

    if args.drop_collection and utility.has_collection(COLLECTION_NAME):
        log.info("Dropping existing collection '%s' …", COLLECTION_NAME)
        utility.drop_collection(COLLECTION_NAME)

    col = get_or_create_collection(dim)

    # ── 4. Embed & insert corpus ────────────────────────────────────────────
    if not args.skip_insert:
        doc_ids = list(corpus.keys())
        corpus_texts = [
            corpus[did]["title"] + " " + corpus[did]["text"] for did in doc_ids
        ]
        corpus_embeddings = embed_texts(
            corpus_texts, model, args.batch_size, desc="Embedding corpus"
        )
        insert_corpus(col, corpus, corpus_embeddings, doc_ids, batch_size=1000)
    else:
        log.info("--skip-insert: reusing existing collection data.")

    # ── 5. Embed queries ────────────────────────────────────────────────────
    query_ids = list(queries.keys())
    query_texts = [queries[qid] for qid in query_ids]
    query_embeddings = embed_texts(
        query_texts, model, args.batch_size, desc="Embedding queries"
    )

    # ── 6. Search ───────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    retrieval_results = search_milvus(col, query_embeddings, query_ids, args.top_k)
    elapsed = time.perf_counter() - t0
    log.info(
        "Search complete in %.2f s  (%.1f ms/query)",
        elapsed,
        elapsed / len(query_ids) * 1000,
    )

    # ── 7. Evaluate ─────────────────────────────────────────────────────────
    log.info("Evaluating with pytrec_eval …")
    evaluator = EvaluateRetrieval()
    ndcg, _map, recall, precision = evaluator.evaluate(
        qrels, retrieval_results, [1, 5, 10, 100]
    )

    # Print a concise summary
    print("\n" + "=" * 60)
    print(f"  BEIR SciFact — {args.model}")
    print(f"  Milvus @ {args.milvus_host}:{args.milvus_port} (HNSW/IP, top-{args.top_k})")
    print("=" * 60)
    for k in [1, 5, 10, 100]:
        print(
            f"  NDCG@{k:<3}  {ndcg.get(f'NDCG@{k}', 0):.4f}"
            f"   MAP@{k:<3}  {_map.get(f'MAP@{k}', 0):.4f}"
            f"   Recall@{k:<3}  {recall.get(f'Recall@{k}', 0):.4f}"
        )
    print("=" * 60 + "\n")

    # ── 8. Disconnect ────────────────────────────────────────────────────────
    connections.disconnect("default")


if __name__ == "__main__":
    main()
