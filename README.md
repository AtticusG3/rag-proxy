# rag_proxy

> **Type:** Reference (front door) · **Audience:** everyone · **Last reviewed:** 2026-11-22 · **Owner:** @kevyn

**Local knowledge, wired into every chat, without changing your clients.**

rag_proxy is a small FastAPI proxy that sits in front of **any chat API that speaks `/v1/chat/completions`**: a local model router, an inference server or a hosted provider. Your chat UI, IDE plugin or curl scripts keep the same API paths and keys. You only point the client base URL at rag_proxy instead of your upstream. On each chat request, the proxy can embed your question, search a Qdrant knowledge base, inject relevant chunks into the prompt, and forward the enriched request to `LLAMA_SWAP_URL`.

Transparent middleware: retrieval happens in the open, errors fail open (chat still works), and advanced stages are opt-in.

## Who this is for

- **Homelab LLM setups**: put RAG in front of your local model router or inference server and give models access to your own docs, ZIM archives, PDFs, and notes.
- **Chat UI and IDE plugin users**: one base URL swap (`http://<host>:8088/v1`) adds RAG to any `/v1`-compatible client.
- **Operators who want control**: tune retrieval thresholds, roll out a tiered cognitive pipeline when you are ready, index content with rag_admin, or expose search via MCP tools.

You do **not** need a separate API key or client plugin. rag_proxy exposes the same OpenAI-compatible HTTP surface as your upstream, with optional context injection on chat `POST`s.

## How it works (default path)

With cognitive mode off (`ENABLE_COGNITIVE_PIPELINE=false`, the default), every chat request follows a simple pipeline:

```mermaid
flowchart LR
  Client["Client\nOpen WebUI / Cursor / curl"]
  Proxy["rag_proxy\n:8088"]
  Embed["Qwen embeddings API\nEMBED_URL"]
  Qdrant["Qdrant\nvector store"]
  Upstream["Upstream chat API\nLLAMA_SWAP_URL"]
  Model["Chat model"]

  Client -->|"POST /v1/chat"| Proxy
  Proxy <-->|"embed query"| Embed
  Proxy <-->|"dense search"| Qdrant
  Proxy -->|"enriched prompt"| Upstream
  Upstream --> Model
```

```mermaid
flowchart TB
  subgraph rag["Inside rag_proxy on each chat POST"]
    E["1. Embed last user message"] --> S["2. Qdrant dense search"]
    S --> I["3. Inject chunks into system message"]
  end
  rag --> F["4. Forward to upstream API"]
```

Non-chat routes (`GET /v1/models`, health checks, etc.) pass through unchanged. If embed or Qdrant fails, the proxy logs a warning and still forwards the request, so your chat does not break. If the upstream chat API itself is down or times out, the proxy returns `502` or `504` with a JSON error body.

Optional **cognitive pipeline** adds staged retrieval (gating, hybrid BM25, rerank, graph lookup, MemGraphRAG, tools, session memory) behind per-stage `ENABLE_*` flags. See [Architecture](docs/architecture.md) and [Cognitive pipeline](docs/cognitive-pipeline.md).

## Quick start

**Prerequisites:** an OpenAI-compatible upstream (`LLAMA_SWAP_URL`), an OpenAI-compatible embeddings API (`EMBED_URL`, typically Qwen3 Embedding 4B as `embed-pool`), and Qdrant with a populated collection. Homelab examples often use [llama-swap](https://github.com/mostlygeek/llama-swap) for both chat and embeddings.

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

### Linux

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set QDRANT_URL and QDRANT_COLLECTION
set -a; . ./.env; set +a
python rag_proxy.py
```

> **NOTE:** The proxy reads only environment variables. It does not load `.env` by itself, so export it in your shell (as above) or use systemd `EnvironmentFile`.

### Point your client

Use the same paths and API key as your upstream chat API; only the client base URL changes:

```mermaid
flowchart LR
  subgraph before["Before"]
    C1["Client"] -->|"base URL"| UP1["upstream :8080/v1\nllama-swap, OpenAI, …"]
  end
  subgraph after["After: one change"]
    C2["Client"] -->|"base URL"| RP["rag_proxy :8088/v1"]
    RP --> UP2["upstream\nLLAMA_SWAP_URL"]
  end
```

```text
http://<host>:8088/v1
```

### Verify

Run the smoke checks in [Getting started: Verify the stack](docs/getting-started.md#verify-the-stack). You want a log line like `RAG: injected N chunk(s)` for a question that matches your index.

Leave `ENABLE_COGNITIVE_PIPELINE=false` until legacy RAG injects chunks reliably.

### Minimum `.env`

| Variable | Required | Typical value |
| --- | --- | --- |
| `QDRANT_URL` | Yes | `http://<qdrant-host>:6333` |
| `QDRANT_COLLECTION` | If not default | see `.env.example` |
| `LLAMA_SWAP_URL` | Yes. Any `/v1`-compatible chat API | `http://127.0.0.1:8080` (local model router) |
| `EMBED_URL` | Yes for RAG | OpenAI-compatible Qwen base (`embed-pool`, 2560-d); often same GPU host as chat |

Full reference: [Configuration](docs/configuration.md).

## Feature highlights

| Feature | What you get |
| --- | --- |
| **Drop-in proxy** | OpenAI-compatible `/v1` API; swap base URL only |
| **Fail-open RAG** | Embed/Qdrant errors never block upstream chat |
| **Legacy mode (default)** | Embed, dense Qdrant search, inject. Simple and predictable |
| **Cognitive pipeline (optional)** | Tiered stages with latency budgets and per-stage flags |
| **Hybrid retrieval** | Dense + BM25 sparse merge when sidecars are enabled |
| **TurboVec (optional)** | Dense ANN sidecar to cut Qdrant RAM (`DENSE_BACKEND=turbovec`) |
| **rag_admin + ingest** | Web UI, worker, and capacity planner for ZIM/PDF/text into Qdrant |
| **MCP tools** | KB search (+ `facts` mode) and personal `memory_*` (`sidecars/mcp_rag/`) |
| **Observability** | Request traces, JSON logs, Prometheus `GET /metrics` |

Per-request overrides (`x-rag-mode`, `x-no-cache`, `x-conversation-id`): [Headers and clients](docs/headers-and-clients.md).

## Documentation

| Guide | Purpose |
| --- | --- |
| [docs/README.md](docs/README.md) | Full documentation index |
| [Getting started](docs/getting-started.md) | Install, verify, legacy RAG behaviour |
| [Architecture](docs/architecture.md) | Components, injection, fail-open |
| [Configuration](docs/configuration.md) | All environment variables |
| [Cognitive pipeline](docs/cognitive-pipeline.md) | Stage summary and rollout |
| [COGNITIVE_RAG_PLAN.md](docs/COGNITIVE_RAG_PLAN.md) | Detailed flag matrix and failure modes |
| [Headers and clients](docs/headers-and-clients.md) | Open WebUI, Cursor, per-request headers |
| [Deployment](docs/deployment.md) | systemd, Docker |
| [Observability](docs/observability.md) | Traces, metrics, logs |
| [Performance](docs/performance.md) | Latency trade-offs, caching, tuning |
| [Troubleshooting](docs/troubleshooting.md) | Common issues |
| [Ingest and admin](docs/ingest-and-admin.md) | Content indexing UI and worker |
| [MemGraphRAG](docs/memgraphrag.md) | Graph index build and rollout |

## Deployment

**Linux systemd** (production): edit `rag-proxy.service` paths, then `systemctl enable --now rag-proxy`. Prefer llama-swap `embed-pool` (Qwen3) for embeddings; the shipped `nomic-embed.service` is legacy 768-d. Walkthrough: [Deployment](docs/deployment.md).

**Docker** (rag-proxy container; chat, embed, and Qdrant URLs in `docker/.env`, which can point at remote hosts):

```powershell
copy docker\.env.example docker\.env
# Set QDRANT_URL, LLAMA_SWAP_URL, EMBED_URL to reachable APIs
docker compose up -d --build
```

Optional profiles: `qdrant`, `cognitive`, `llama-swap` (bundled GPU router for single-box dev). Details: [docker/README.md](docker/README.md).

Default client port: proxy `8088` (`PROXY_PORT` / `RAG_PROXY_HOST_PORT`).

## Tests

```powershell
.\scripts\run-tests.ps1
```

Or on Linux: `pip install -r requirements.txt -r requirements-dev.txt` then `python -m pytest -q`.

Offline unit tests only. You don't need a live Qdrant or embed server.

## Changes

Release notes are in [CHANGELOG.md](CHANGELOG.md).

## Licence

Private.
