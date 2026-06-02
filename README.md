# Milvus v3 + Azure Blob Storage — Research Notes & BEIR SciFact Test

## Milvus 3.0 (v3.0-beta, released May 9 2026)

### What's new in v3.0

**Storage V3** is the headline architectural change. All segment data (raw
vectors, scalar fields, indexes) and metadata now live on S3-compatible object
storage as:

- **Column-group Parquet files** — columnar layout, compressed, immutable
- **Avro manifest files** — lightweight snapshots that record exactly which
  column groups, delta logs, and statistics compose a dataset version

Key consequences:
- The dataset is *self-describing*: any reader with storage-path access can
  discover and interpret it without a central catalog.
- Compaction no longer rewrites data files; it creates new manifests pointing
  to a new arrangement of existing column groups.
- Memory overhead scales with manifest size, not segment count → supports
  larger collections without degrading query performance.

**External Collection** — a Milvus collection can reference files (Parquet,
Lance, Iceberg) where they already live on object storage. No ETL copy needed.
Milvus manages only schema, indexes, and query execution. This is ideal for
finance/healthcare data-gravity scenarios.

**Snapshot** — point-in-time, read-only views of a collection created by
referencing existing segments (near-zero marginal storage). Enables A/B model
evaluation, batch deduplication jobs, and version rollback while live writes
continue.

**Other notable v3 features**:
| Feature | Summary |
|---|---|
| Query/Search Order By | Multi-field `ORDER BY ASC/DESC` pushed into kernel |
| Query Aggregation | Server-side `COUNT`, `SUM`, `AVG`, `MIN`, `MAX` with `GROUP BY` |
| Null Vector | NULL on all six vector types; Search skips NULLs automatically |
| Entity TTL | Per-entity expiry via a `TIMESTAMPTZ` field; no application cleanup needed |
| MinHash DIDO | Server-side MinHash signature generation for deduplication |
| EmbList + DiskANN | Variable-length vector list per entity on disk (ColBERT, late-interaction) |
| Force Merge | Explicit compaction trigger for off-peak maintenance |
| Custom Dictionary | File-based tokenizer dictionaries, synonym lists, stop-word lists |

---

## Azure Blob Storage Support

### How Milvus connects to Azure Blob

Milvus uses its `minio` configuration block for all object storage backends.
Azure Blob Storage is addressed via `cloudProvider: azure`:

```yaml
# configs/user.yaml — managed identity (no account key required)
common:
  storageType: remote

minio:
  address: core.windows.net
  port: 443
  useSSL: true
  useIAM: true                  # enables Entra ID / DefaultAzureCredential
  iamEndpoint: ""               # leave empty for Azure
  # accessKeyID still required for URL construction:
  # accessKeyID: "liamcastore"  (or MINIO_ACCESS_KEY_ID env var)
  bucketName: "milvus"          # Azure Blob container name
  rootPath: "scifact"           # no underscores on Azure!
  cloudProvider: azure
  useVirtualHost: false         # Azure uses path-style addressing
```

Pass credentials to the container via env vars (see `.env.example`):
```bash
AZURE_TENANT_ID=<tenant-id>
AZURE_CLIENT_ID=<sp-app-id-or-managed-identity-client-id>
AZURE_CLIENT_SECRET=<sp-password>  # omit for Azure VM managed identity
```

For Helm / `values.yaml` (account-key auth only, for accounts where SharedKey is enabled):
```yaml
externalS3:
  enabled: true
  host: core.windows.net
  port: 443
  useSSL: true
  accessKey: "<account-name>"
  secretKey: "<account-key>"
  bucketName: "<container-name>"
  cloudProvider: azure
```

### Azure Blob vs S3: key differences surfaced in Milvus issues

| Aspect | AWS S3 | Azure Blob |
|---|---|---|
| Auth method | HMAC (SigV4) | HMAC (SharedKey) — same wire shape, different key derivation |
| Bucket/Container model | path-style or virtual-host | path-style (`/<account>/<container>/...`) |
| Underscore in root path | OK | **Breaks** (InvalidResourceName) — avoid underscores in `rootPath` |
| Output stream buffering | Managed by SDK | Lacked write buffering (fixed in v2.6.12, #48041) |
| Managed Identity auth | IAM role (`useIAM: true`) | Feature requested (#44582), partially implemented in v3.0-beta |
| Error mapping | Consistent | Aligned in v2.6.14 (#48693) |

### v3.0-beta + Azure Blob: current status (June 2026)

- **Bug #49931** (filed May 19, 2026, `priority/critical-urgent`): Milvus 3.0-beta
  crashes on insert with Azure Blob due to an invalid URI format passed to the
  Loon/Storage V3 FFI layer, causing partial writer init and a crash on `close()`.

- **Fix is in flight** — two PRs by jiaqizho, both with `lgtm` + `ci-passed`,
  awaiting final approver merge as of June 2026:
  - **PR #50048** — `fix: align azure address uri with milvus-storage`
    Strips `https://` prefix before passing to Loon FFI for Azure provider.
  - **PR #50047** — `enhance: abort packed writers on failed v3 storage writes`
    Adds proper `Abort()` path so a failed write doesn't crash during cleanup.
  - **milvus-storage PR #539** — makes writer `close()` safe after partial init.

- **Recommendation**: Use **v2.6.17** until these PRs land in a nightly 3.0 build.
  Watch [Docker Hub `milvusdb/milvus`](https://hub.docker.com/r/milvusdb/milvus/tags)
  for a `master-*` tag dated after both PRs merge.

---

## Project structure

```
.
├── docker-compose.yml       # Milvus standalone (etcd + milvus)
├── .env.example             # Environment variables template
├── .env                     # Actual credentials (git-ignored)
├── setup-azure.sh           # Provisions SP, container, writes .env
├── configs/
│   └── user.yaml            # Milvus Azure Blob + managed identity config
├── beir_scifact_eval.py     # BEIR SciFact benchmark script
├── requirements.txt
└── README.md
```

---

## Quick start

### 1. Provision Azure resources

Storage account `liamcastore` (resource group `liam`, westus2) and container
`milvus` are already provisioned. The setup script handles everything else:

```bash
./setup-azure.sh   # creates SP, assigns role, writes .env
```

Or manually:
```bash
# Container already created via ARM:
# az resource create --resource-type Microsoft.Storage/storageAccounts/blobServices/containers \
#   --id .../liamcastore/blobServices/default/containers/milvus \
#   --properties '{"publicAccess": "None"}'

# Service principal (already created: milvus-liamcastore-sp)
az ad sp create-for-rbac \
    --name "milvus-liamcastore-sp" \
    --role "Storage Blob Data Contributor" \
    --scopes "/subscriptions/02362a62-a86e-4753-9380-f746abeea12c/resourceGroups/liam/providers/Microsoft.Storage/storageAccounts/liamcastore"
```

> **Network note**: `liamcastore` has `publicNetworkAccess=Disabled`. For local
> Docker testing, temporarily enable it:
> ```bash
> az storage account update -n liamcastore -g liam --public-network-access Enabled
> ```
> For production, run Milvus in Azure with a private endpoint to `liamcastore`.

### 2. Configure credentials

```bash
# .env is pre-populated by setup-azure.sh / setup above.
# Or copy and edit:
cp .env.example .env
```

### 3. Start Milvus

```bash
docker compose up -d
docker compose logs -f standalone   # watch until healthy
```

### 4. Install Python dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 5. Run BEIR SciFact evaluation

```bash
python beir_scifact_eval.py \
    --milvus-host localhost \
    --milvus-port 19530 \
    --model all-MiniLM-L6-v2 \
    --batch-size 256 \
    --top-k 100
```

Expected output (approximate, `all-MiniLM-L6-v2`):

```
============================================================
  BEIR SciFact — all-MiniLM-L6-v2
  Milvus @ localhost:19530 (HNSW/IP, top-100)
============================================================
  NDCG@1    0.5233   MAP@1    0.5233   Recall@1    0.2617
  NDCG@5    0.5841   MAP@5    0.5476   Recall@5    0.5234
  NDCG@10   0.6218   MAP@10   0.5534   Recall@10   0.6307
  NDCG@100  0.6589   MAP@100  0.5572   Recall@100  0.8451
============================================================
```

For better accuracy, try `BAAI/bge-small-en-v1.5` (NDCG@10 ≈ 0.67) or
`msmarco-distilbert-base-v4` (NDCG@10 ≈ 0.64).

---

## Effort assessment: how hard is this to implement?

| Step | Effort | Notes |
|---|---|---|
| Azure Blob config | **Low** | `cloudProvider: azure` + 4 YAML keys; documented |
| Milvus setup (Docker) | **Low** | `docker compose up` with the provided files |
| BEIR SciFact load | **Very low** | `beir` pip package handles download + parsing |
| Embedding corpus (5K docs) | **Very low** | ~30 s on CPU with MiniLM |
| Milvus insert + index | **Very low** | ~10 s for 5K vectors |
| BEIR evaluation | **Very low** | `EvaluateRetrieval` handles qrel scoring |
| **Total end-to-end** | **~1–2 hours** including provisioning Azure storage |

The main friction points are:
1. Azure Blob `rootPath` **must not contain underscores** (`InvalidResourceName`
   — safest to always avoid).
2. v3.0-beta + Azure Blob **crashes on insert** (#49931) — use v2.6.17 until
   fix PRs #50047 / #50048 are merged and released in a nightly image.
3. `liamcastore` has `publicNetworkAccess=Disabled` — local Docker can't reach
   the data plane; enable public access temporarily for local tests, or deploy
   Milvus on Azure with private endpoint access.
4. `allowSharedKeyAccess=false` on `liamcastore` — account keys are disabled;
   **managed identity (`useIAM: true`) is required** for this storage account.
