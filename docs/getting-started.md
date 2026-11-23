[Docs home](README.md) › Getting started

# Getting started

> **Type:** Tutorial · **Audience:** new operators · **Last reviewed:** 2026-11-22 · **Owner:** @kevyn

Install rag_proxy, configure `.env`, run the proxy, and confirm RAG injection works before enabling cognitive features.

## Prerequisites

| Service | Role | Default URL |
| --- | --- | --- |
| Upstream chat API | Any `/v1`-compatible chat API (`LLAMA_SWAP_URL`) | `http://127.0.0.1:8080`. A local model router is typical; hosted providers and other inference servers also work |
| Embeddings API | OpenAI-compatible `/v1/embeddings` (`EMBED_URL`, `EMBED_MODEL=embed-pool` → Qwen3 Embedding 4B) | Often the same GPU host as chat; can be any reachable URL |
| Qdrant | Vector store | set `QDRANT_URL` in `.env` |

Optional (cognitive mode): sparse BM25 sidecar (`SPARSE_INDEX_URL`), reranker (`RERANKER_URL`). See [Configuration](configuration.md) and [docker/README.md](../docker/README.md).

```mermaid
flowchart TB
  subgraph clients["Your clients"]
    OW[Open WebUI]
    CU[Cursor / Continue]
    API[curl / SDKs]
  end

  subgraph core["Core stack: legacy RAG"]
    RP["rag_proxy :8088"]
    LS["upstream :8080\nLLAMA_SWAP_URL"]
    EM["Qwen embeddings API\nEMBED_URL"]
    QD["Qdrant :6333"]
  end

  OW & CU & API -->|"OpenAI API\n/v1"| RP
  RP --> LS
  RP <-->|"query vectors"| EM
  RP <-->|"chunk search"| QD
  LS --> MODEL["chat models\nlocal or hosted"]
```

## Install

### Linux

```bash
cd rag_proxy
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
$EDITOR .env   # set QDRANT_URL and QDRANT_COLLECTION
set -a; . ./.env; set +a
python rag_proxy.py
```

Alternative entrypoint: `python -m rag_proxy`.

> **NOTE:** The proxy reads only environment variables. It does not load `.env` by itself. Export it into your shell first (the `set -a` line above), or let systemd load it with `EnvironmentFile`.

### Windows (local dev)

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Edit .env and set QDRANT_URL and QDRANT_COLLECTION, then load it into this shell:
Get-Content .env | Where-Object { $_ -match '^\s*[^#].*=' } | ForEach-Object { $k, $v = $_ -split '=', 2; Set-Item "env:$($k.Trim())" $v }
python rag_proxy.py
```

Production deploy targets Linux systemd. See [Deployment](deployment.md).

### Docker

For **Docker** (proxy container; upstream APIs configured in `docker/.env`):

```bash
cp docker/.env.example docker/.env
# Set QDRANT_URL, LLAMA_SWAP_URL, EMBED_URL
docker compose up -d --build
```

Bundled Qdrant and cognitive sidecars: `docker compose --profile qdrant --profile cognitive up -d --build`. Optional bundled llama-swap: `--profile llama-swap`. See [docker/README.md](../docker/README.md).

## Configure `.env`

Minimum checklist:

| Variable | You must set | Typical value |
| --- | --- | --- |
| `QDRANT_URL` | Yes | `http://<qdrant-host>:6333` |
| `QDRANT_COLLECTION` | If not default | value from `.env.example` |
| `LLAMA_SWAP_URL` | Yes. `/v1`-compatible upstream | `http://127.0.0.1:8080` (local model router) |
| `EMBED_URL` | Yes for RAG | OpenAI-compatible Qwen embeddings base (`embed-pool`) |

Leave `ENABLE_COGNITIVE_PIPELINE=false` until legacy RAG injects chunks reliably. All other variables have safe defaults in [.env.example](../.env.example). Full reference: [Configuration](configuration.md).

Startup logs list embed URL, Qdrant URL/collection, and whether cognitive mode is enabled.

## Point your client

Use the **same paths and API key** as your upstream; only the client base URL changes to `http://<host>:8088/v1`.

| Client | Setting |
| --- | --- |
| Open WebUI | Settings → Connections → OpenAI API → URL |
| Continue / Cursor | OpenAI base URL override |
| curl / scripts | `POST http://<host>:8088/v1/chat/completions` |

Details and per-request headers: [Headers and clients](headers-and-clients.md).

## Verify the stack

Replace host/ports with your `.env` values. Expect JSON responses; errors usually mean a service is down or the URL is wrong.

```bash
# 1. Embed server (must return embedding vector): use your EMBED_URL / EMBED_MODEL
curl -s -X POST "http://127.0.0.1:8081/v1/embeddings" \
  -H "Content-Type: application/json" \
  -d '{"model":"embed-pool","input":"test query"}'
# Legacy nomic systemd (:8089, 768-d):
# curl -s -X POST "http://127.0.0.1:8089/v1/embeddings" \
#   -H "Content-Type: application/json" \
#   -d '{"model":"nomic-embed-text-v1.5","input":"test query"}'

# 2. Qdrant collection exists
curl -s "http://127.0.0.1:6333/collections/$QDRANT_COLLECTION"

# 3. Proxy forwards to upstream (no RAG required)
curl -s "http://127.0.0.1:8088/v1/models"

# 4. RAG path: question that should match your knowledge base
curl -s -X POST "http://127.0.0.1:8088/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_KEY" \
  -d '{"model":"your-model","messages":[{"role":"user","content":"question about your indexed docs"}],"stream":false}'
```

### Success signals in proxy logs

| Log line | Level | Meaning |
| --- | --- | --- |
| `RAG: injected N chunk(s) (scores: ...)` | INFO | Retrieval worked; context added to system message |
| `RAG: no chunks (retrieval=...) \| threshold=...` | DEBUG | Search ran but nothing scored high enough. Lower `SIMILARITY_THRESHOLD` or rephrase. Set `LOG_LEVEL=DEBUG` to see it |
| `QDRANT_URL still has placeholder` | WARNING | Fix `.env` before expecting retrieval |

For cognitive mode, look for `trace=...` lines. See [Observability](observability.md).

## Legacy RAG behaviour

On chat `POST` requests (when cognitive mode is off):

```mermaid
flowchart LR
  U["Last user message"] --> E["Embed via EMBED_URL"]
  E --> Q["Qdrant search\nTOP_K + threshold"]
  Q --> P["Extract chunk text\nfrom payload fields"]
  P --> I["Prepend to system message"]
  I --> F["Forward to upstream API"]
```

1. Last user message text is embedded via `EMBED_MODEL` (production: `embed-pool` / Qwen3 2560-d; legacy systemd may use `nomic-embed-text-v1.5`).
2. Qdrant vector search returns up to `TOP_K` hits above `SIMILARITY_THRESHOLD`.
3. Chunk text from payload fields: `text`, `content`, `chunk`, `document`, `page_content`.
4. Chunks prepended to the system message (or a new system message is inserted).

Embedding inputs are tail-truncated to `EMBED_MAX_CHARS` (default 2000). On batch overflow, retry at 1200 chars.

## Tests

```powershell
.\scripts\run-tests.ps1
```

Or on Linux:

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

Offline unit tests only. You don't need a live Qdrant or embed server.

## See also

- Enable cognitive features gradually: [Cognitive pipeline](cognitive-pipeline.md) and [COGNITIVE_RAG_PLAN.md](COGNITIVE_RAG_PLAN.md)
- Production deploy: [Deployment](deployment.md)
- Index new content: [Ingest and admin](ingest-and-admin.md)

## Linked from

<!-- backlinks:start -->
- [Cognitive pipeline](cognitive-pipeline.md)
- [Cognitive RAG Proxy: Operator Reference](COGNITIVE_RAG_PLAN.md)
- [Configuration](configuration.md)
- [Deployment](deployment.md)
- [Headers and clients](headers-and-clients.md)
- [Ingest and admin](ingest-and-admin.md)
- [Observability](observability.md)
- [rag_proxy](../README.md)
- [rag_proxy docs](README.md)
- [Troubleshooting](troubleshooting.md)
<!-- backlinks:end -->
