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
    AnnSearchRequest,
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    RRFRanker,
    connections,
    utility,
)
from pymilvus.model.sparse import BM25EmbeddingFunction
from sentence_transformers import SentenceTransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

DATASET_NAME = "scifact"
# Separate collection name — the hybrid schema (dense + sparse) is incompatible
# with the old dense-only 'beir_scifact' collection.
COLLECTION_NAME = "beir_scifact_hybrid"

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
    """Return the Milvus collection (dense + sparse BM25), creating it if needed."""
    if utility.has_collection(COLLECTION_NAME):
        log.info("Collection '%s' already exists, reusing it.", COLLECTION_NAME)
        col = Collection(COLLECTION_NAME)
        col.load()
        return col

    log.info("Creating collection '%s' (dense_dim=%d + sparse BM25) …", COLLECTION_NAME, dim)
    fields = [
        FieldSchema(name="doc_id",    dtype=DataType.VARCHAR, is_primary=True, max_length=64),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
        FieldSchema(name="sparse",    dtype=DataType.SPARSE_FLOAT_VECTOR),
        FieldSchema(name="text",      dtype=DataType.VARCHAR, max_length=65535),
    ]
    schema = CollectionSchema(fields, description="BEIR SciFact corpus (dense + BM25)")
    col = Collection(name=COLLECTION_NAME, schema=schema)

    log.info("Building HNSW index on 'embedding' …")
    col.create_index(
        field_name="embedding",
        index_params={
            "metric_type": "IP",        # inner product (L2-normalised vectors)
            "index_type": "HNSW",
            "params": {"M": 16, "efConstruction": 256},
        },
    )

    log.info("Building SPARSE_INVERTED_INDEX on 'sparse' …")
    col.create_index(
        field_name="sparse",
        index_params={
            "metric_type": "IP",
            "index_type": "SPARSE_INVERTED_INDEX",
            "params": {"drop_ratio_build": 0.2},
        },
    )
    col.load()
    return col


def insert_corpus(
    col: Collection,
    corpus: dict,
    dense_embeddings: np.ndarray,
    sparse_embeddings,          # scipy csr_array, shape [N, vocab]
    doc_ids: list[str],
    batch_size: int = 1000,
):
    """Insert corpus dense + sparse embeddings into Milvus in batches."""
    total = len(doc_ids)
    log.info("Inserting %d documents (dense + BM25 sparse) …", total)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_ids   = doc_ids[start:end]
        batch_dense = dense_embeddings[start:end].tolist()
        batch_sparse = sparse_embeddings[start:end]      # scipy sparse slice
        batch_texts = [
            (corpus[did]["title"] + " " + corpus[did]["text"])[:65534]
            for did in batch_ids
        ]
        col.insert([batch_ids, batch_dense, batch_sparse, batch_texts])
        log.info("  inserted %d / %d", end, total)

    col.flush()
    log.info("Flush complete. Entity count: %d", col.num_entities)


# ── search functions ──────────────────────────────────────────────────────────

def search_dense(
    col: Collection,
    query_embeddings: np.ndarray,
    query_ids: list[str],
    top_k: int,
) -> dict[str, dict[str, float]]:
    """Dense ANN search over HNSW index."""
    log.info("[dense]  Searching %d queries (top_k=%d) …", len(query_ids), top_k)
    hits = col.search(
        data=query_embeddings.tolist(),
        anns_field="embedding",
        param={"metric_type": "IP", "params": {"ef": 512}},
        limit=top_k,
        output_fields=["doc_id"],
    )
    return {qid: {h.entity.get("doc_id"): float(h.score) for h in hl}
            for qid, hl in zip(query_ids, hits)}


def search_bm25(
    col: Collection,
    sparse_query_embeddings,    # scipy csr_array, shape [Q, vocab]
    query_ids: list[str],
    top_k: int,
) -> dict[str, dict[str, float]]:
    """BM25 sparse-vector search over SPARSE_INVERTED_INDEX."""
    log.info("[bm25]   Searching %d queries (top_k=%d) …", len(query_ids), top_k)
    hits = col.search(
        data=sparse_query_embeddings,
        anns_field="sparse",
        param={"metric_type": "IP", "params": {"drop_ratio_search": 0.2}},
        limit=top_k,
        output_fields=["doc_id"],
    )
    return {qid: {h.entity.get("doc_id"): float(h.score) for h in hl}
            for qid, hl in zip(query_ids, hits)}


def search_hybrid(
    col: Collection,
    query_embeddings: np.ndarray,
    sparse_query_embeddings,
    query_ids: list[str],
    top_k: int,
    rrf_k: int = 60,
) -> dict[str, dict[str, float]]:
    """Hybrid dense + BM25 search with Reciprocal Rank Fusion."""
    log.info("[hybrid] Searching %d queries (RRF k=%d, top_k=%d) …",
             len(query_ids), rrf_k, top_k)
    dense_req = AnnSearchRequest(
        data=query_embeddings.tolist(),
        anns_field="embedding",
        param={"metric_type": "IP", "params": {"ef": 512}},
        limit=top_k,
    )
    sparse_req = AnnSearchRequest(
        data=sparse_query_embeddings,
        anns_field="sparse",
        param={"metric_type": "IP", "params": {"drop_ratio_search": 0.2}},
        limit=top_k,
    )
    hits = col.hybrid_search(
        reqs=[dense_req, sparse_req],
        rerank=RRFRanker(k=rrf_k),
        limit=top_k,
        output_fields=["doc_id"],
    )
    return {qid: {h.entity.get("doc_id"): float(h.score) for h in hl}
            for qid, hl in zip(query_ids, hits)}


# ── evaluation helpers ────────────────────────────────────────────────────────

def run_eval(qrels, results) -> dict:
    """Return flat dict of metric → value via pytrec_eval."""
    evaluator = EvaluateRetrieval()
    ndcg, _map, recall, _ = evaluator.evaluate(qrels, results, [1, 5, 10, 100])
    return {
        **{f"NDCG@{k}":   ndcg.get(f"NDCG@{k}",   0) for k in [1, 5, 10, 100]},
        **{f"MAP@{k}":    _map.get(f"MAP@{k}",    0) for k in [1, 5, 10, 100]},
        **{f"Recall@{k}": recall.get(f"Recall@{k}", 0) for k in [1, 5, 10, 100]},
    }


def print_results_table(model_name: str, host: str, port: int, top_k: int,
                        mode_results: dict) -> None:
    """Print a side-by-side comparison of dense / bm25 / hybrid metrics."""
    modes = list(mode_results.keys())
    col_w = 13

    width = 12 + len(modes) * col_w
    print("\n" + "=" * width)
    print(f"  BEIR SciFact — {model_name}  |  Milvus @ {host}:{port}  |  top-{top_k}")
    print("=" * width)
    print(f"{'metric':<12}" + "".join(f"{m:>{col_w}}" for m in modes))
    print("-" * width)
    for k in [1, 5, 10, 100]:
        for prefix in ("NDCG", "MAP", "Recall"):
            key = f"{prefix}@{k}"
            row = f"{key:<12}" + "".join(
                f"{mode_results[m].get(key, 0):>{col_w}.4f}" for m in modes
            )
            print(row)
        if k < 100:
            print()
    print("=" * width + "\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="BEIR SciFacts evaluation with Milvus (dense + BM25 + hybrid)"
    )
    p.add_argument("--milvus-host",  default="localhost", help="Milvus gRPC host")
    p.add_argument("--milvus-port",  type=int, default=19530, help="Milvus gRPC port")
    p.add_argument("--milvus-token", default=None, help="Milvus auth token (user:password)")
    p.add_argument(
        "--model", default="all-MiniLM-L6-v2",
        help="Sentence-Transformers model for dense embeddings",
    )
    p.add_argument("--batch-size", type=int, default=256, help="Encoding batch size")
    p.add_argument("--top-k",      type=int, default=100, help="Retrieval depth")
    p.add_argument(
        "--data-dir", type=Path, default=Path("./data"),
        help="Directory to download / cache the SciFact dataset",
    )
    p.add_argument(
        "--skip-insert", action="store_true",
        help="Skip embedding + inserting (assume collection already populated)",
    )
    p.add_argument(
        "--drop-collection", action="store_true",
        help="Drop the Milvus collection before inserting (forces a fresh run)",
    )
    p.add_argument(
        "--mode", choices=["dense", "bm25", "hybrid", "all"], default="all",
        help="Retrieval mode — 'all' runs all three and prints a comparison table",
    )
    p.add_argument(
        "--rrf-k", type=int, default=60,
        help="RRF k parameter for hybrid search (default: 60)",
    )
    return p.parse_args()


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── 1. Download & load dataset ──────────────────────────────────────────
    dataset_dir = download_dataset(args.data_dir)
    corpus, queries, qrels = load_dataset(dataset_dir)

    # ── 2. Fit BM25 on corpus (always — needed to encode queries) ───────────
    doc_ids = list(corpus.keys())
    corpus_texts = [corpus[did]["title"] + " " + corpus[did]["text"] for did in doc_ids]
    log.info("Fitting BM25 on %d corpus documents …", len(corpus_texts))
    bm25_ef = BM25EmbeddingFunction()
    bm25_ef.fit(corpus_texts)
    log.info("BM25 ready.")

    # ── 3. Load dense embedding model ───────────────────────────────────────
    log.info("Loading model '%s' …", args.model)
    model = SentenceTransformer(args.model)
    dim = model.get_sentence_embedding_dimension()
    log.info("Embedding dimension: %d", dim)

    # ── 4. Connect to Milvus ────────────────────────────────────────────────
    connect_milvus(args.milvus_host, args.milvus_port, args.milvus_token)

    if args.drop_collection and utility.has_collection(COLLECTION_NAME):
        log.info("Dropping existing collection '%s' …", COLLECTION_NAME)
        utility.drop_collection(COLLECTION_NAME)

    col = get_or_create_collection(dim)

    # ── 5. Embed & insert corpus ────────────────────────────────────────────
    if not args.skip_insert:
        dense_corpus = embed_texts(
            corpus_texts, model, args.batch_size, desc="Embedding corpus (dense)"
        )
        log.info("Encoding corpus BM25 sparse vectors …")
        sparse_corpus = bm25_ef.encode_documents(corpus_texts)

        insert_corpus(col, corpus, dense_corpus, sparse_corpus, doc_ids)
    else:
        log.info("--skip-insert: reusing existing collection data.")

    # ── 6. Encode queries (dense + sparse) ──────────────────────────────────
    query_ids    = list(queries.keys())
    query_texts  = [queries[qid] for qid in query_ids]

    dense_queries  = embed_texts(query_texts, model, args.batch_size, "Embedding queries (dense)")
    log.info("Encoding query BM25 sparse vectors …")
    sparse_queries = bm25_ef.encode_queries(query_texts)

    # ── 7. Retrieve ─────────────────────────────────────────────────────────
    modes_to_run = ["dense", "bm25", "hybrid"] if args.mode == "all" else [args.mode]
    mode_results: dict = {}

    for mode in modes_to_run:
        t0 = time.perf_counter()
        if mode == "dense":
            results = search_dense(col, dense_queries, query_ids, args.top_k)
        elif mode == "bm25":
            results = search_bm25(col, sparse_queries, query_ids, args.top_k)
        else:
            results = search_hybrid(col, dense_queries, sparse_queries,
                                    query_ids, args.top_k, args.rrf_k)
        elapsed = time.perf_counter() - t0
        log.info("[%s] %.2f s  (%.1f ms/query)",
                 mode, elapsed, elapsed / len(query_ids) * 1000)
        mode_results[mode] = run_eval(qrels, results)

    # ── 8. Print results ─────────────────────────────────────────────────────
    print_results_table(args.model, args.milvus_host, args.milvus_port,
                        args.top_k, mode_results)

    # ── 9. Disconnect ────────────────────────────────────────────────────────
    connections.disconnect("default")


if __name__ == "__main__":
    main()
