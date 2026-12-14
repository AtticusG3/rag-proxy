[Docs home](README.md) › Configuration

# Configuration

> **Type:** Reference · **Audience:** operators · **Last reviewed:** 2026-12-14 · **Owner:** @kevyn

All settings load from environment variables. The proxy does not read `.env` by itself: export it in your shell (`set -a; . ./.env; set +a`), use systemd `EnvironmentFile`, or use Docker compose `env_file`. Defaults live in `rag_proxy/config.py`; [.env.example](../.env.example) is the bare-metal template; [docker/.env.example](../docker/.env.example) is the Docker / split-host template (`embed-pool`, remote URLs).

Restart the proxy after changing `.env`.

**Production typical (bare metal or Docker):** `EMBED_URL` and `LLAMA_SWAP_URL` point at reachable hosts (often the same llama-swap GPU box), `EMBED_MODEL=embed-pool`, `EMBED_ON_DEMAND=false`, `QDRANT_VECTOR_SIZE=2560`, collection name matching your Qwen index. The table below lists `config.py` fallbacks when variables are unset (legacy nomic `:8089` / 768-d).

## Core proxy and retrieval

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLAMA_SWAP_URL` | `http://127.0.0.1:8080` | Upstream OpenAI-compatible chat API base URL (historical name; not limited to llama-swap). Examples: llama-swap, llama-server, vLLM, OpenRouter, OpenAI |
| `EMBED_URL` | `http://127.0.0.1:8089` | OpenAI-compatible embeddings base. **Typical prod:** llama-swap or remote Qwen API (e.g. `:8081`). Legacy: nomic systemd `:8089` |
| `EMBED_MODEL` | `nomic-embed-text-v1.5` | Model id for `/v1/embeddings`. **Typical prod:** `embed-pool` (qwen3-embedding-4b, 2560-d on llama-swap) |
| `QDRANT_URL` | Proxy: a private-LAN address hard-coded in `rag_proxy/config.py`. Admin and ingest: `http://127.0.0.1:6333` | Qdrant HTTP API. The two defaults differ, so always set it explicitly |
| `QDRANT_COLLECTION` | `nomad_knowledge_base` | Collection name |
| `QDRANT_VECTOR_SIZE` | `768` | Dense vector width when creating collections (`2560` for full qwen3-embedding-4b) |
| `TOP_K` | `5` | Max chunks to retrieve |
| `SIMILARITY_THRESHOLD` | `0.65` | Minimum cosine score to inject |
| `PROXY_HOST` | `0.0.0.0` | Bind address |
| `PROXY_PORT` | `8088` | Listen port (use another port for a side-by-side second instance) |
| `LOG_LEVEL` | `INFO` | Python log level |
| `EMBED_MAX_CHARS` | `2000` | Truncate query text before embed |
| `EMBED_RETRIES` | `2` | Embed request retries |

### Llama-swap embed cutover (preferred)

Prefer serving embeddings through llama-swap (`embed-pool` → `qwen3-embedding-4b`, **2560-d**) instead of dedicated `nomic-embed*` units:

1. Point `EMBED_URL` at the model router's embed port (for example `http://127.0.0.1:8081` on the GPU host, not the chat gateway on `:8080`).
2. Set `EMBED_MODEL=embed-pool`, `EMBED_ON_DEMAND=false`, `QDRANT_VECTOR_SIZE=2560`.
3. Build a **new** collection (for example `knowledge_base_v2`) and re-ingest. 768-d and 2560-d vectors are not interchangeable.
4. Flip `QDRANT_COLLECTION` after validation; keep the old collection read-only until confident.
5. Clear `INGEST_EMBED_URLS` / disable nomic systemd units on the host.

When `EMBED_URL` is llama-swap, always set `EMBED_ON_DEMAND=false` so proxy/admin never `systemctl start nomic-embed*`.

**Buster host runbook (operator):**

```bash
# Confirm chat upstream is llama-swap :8081 (not gateway :8080)
# In rag-proxy.env / rag-admin.env:
#   LLAMA_SWAP_URL=http://127.0.0.1:8081
#   EMBED_URL=http://127.0.0.1:8081
#   EMBED_MODEL=embed-pool
#   EMBED_ON_DEMAND=false
#   QDRANT_VECTOR_SIZE=2560
#   QDRANT_COLLECTION=nomad_knowledge_base_qwen3
# Optional chunk align: INGEST_CHUNK_TOKENIZER=Qwen/Qwen3-Embedding-4B
# Cap concurrency (~2 embed slots): keep INGEST_EMBED_CONCURRENCY <= 2

curl -s http://127.0.0.1:8081/v1/models | head
curl -s -X POST http://127.0.0.1:8081/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"embed-pool","input":"smoke"}'
# Expect data[0].embedding length 2560

# Create empty collection via ensure_collection / admin ingest of a small slice
# Full ~3M re-ingest: long wall time; monitor llama-swap /running for CUDA contention
# Then rebuild MemGraph with MEMGRAPH_BUILD_EMBED_URL pointing at the same EMBED_URL
# Flip production QDRANT_COLLECTION (+ MCP/admin); keep old 768-d collection read-only
# systemctl disable --now nomic-embed; clear INGEST_EMBED_URLS

# Phase 2 rerank (after embed stable):
#   RERANKER_URL=http://127.0.0.1:8081
#   RERANK_API=openai
#   RERANK_MODEL=reranker-pool
```

Full ~3M point reindex is deferred to the host operator; do not kick it from a remote agent without confirmation.

## Upstream HTTP pool

Shared `httpx.AsyncClient` pools: one for the chat upstream, separate pools for embed, Qdrant, sparse, TurboVec, and the reranker.

| Variable | Default | Purpose |
| --- | --- | --- |
| `UPSTREAM_TIMEOUT_SEC` | `600` | Request timeout |
| `UPSTREAM_MAX_CONNECTIONS` | `50` | Connection pool cap (upstream and sidecars) |
| `UPSTREAM_MAX_KEEPALIVE` | `0` | Upstream keepalive (`0` = close after one-shot polls) |
| `SIDECAR_MAX_KEEPALIVE` | `20` | Keepalive for embed/Qdrant/sparse/TurboVec/rerank |
| `UPSTREAM_KEEPALIVE_EXPIRY_SEC` | `15` | Keepalive socket expiry |
| `UPSTREAM_IDLE_SWEEP_SEC` | `30` | Janitor interval for abandoned streams |
| `UPSTREAM_STREAM_ABANDON_SEC` | `120` | After the first SSE byte, close when nothing is relayed for this long |
| `UPSTREAM_FIRST_BYTE_SEC` | `UPSTREAM_TIMEOUT_SEC` | Before the first byte, wait this long (cold model load) |

## Proxy access control (optional)

| Variable | Default | Purpose |
| --- | --- | --- |
| `PROXY_INTERNAL_TOKEN` | *(empty)* | When set, require `X-Internal-Token` header on all proxy routes and `GET /metrics` |
| `SIDECAR_TOKEN` | *(empty)* | When set, sidecars require `X-Internal-Token` on their work-doing routes (rerank `/rerank`; sparse/TurboVec `/reindex`; TurboVec `/add` `/remove` `/save`) |

Default empty = no change (open proxy, same as before). Use when `PROXY_HOST=0.0.0.0` exposes the proxy on LAN or Tailscale. See [Deployment: Trust boundary](deployment.md#trust-boundary).

`SIDECAR_TOKEN` is opt-in and separate from `PROXY_INTERNAL_TOKEN`. Unset = no check (behaves exactly as before). Set = missing or wrong header is rejected `401` before any work, on the work-doing routes only; read-only routes (`/health`, `/search`) are unchanged. Set the same value on each sidecar and let every client that calls those routes (proxy, ingest worker, admin, migrate script) read it from its own environment. See [Deployment: Sidecars](deployment.md#sidecars).

## Cognitive pipeline master and stages

| Variable | Default | Purpose |
| --- | --- | --- |
| `ENABLE_COGNITIVE_PIPELINE` | `false` | Master switch; `false` = legacy always-retrieve |
| `ENABLE_TIER0_HEURISTICS` | `false` | Skip embed/Qdrant for greetings and short acks only (not FAQs) |
| `ENABLE_INTENT_ROUTER` | `false` | Rules + optional `INTENT_MODEL` |
| `ENABLE_RETRIEVAL_GATING` | `false` | Skip retrieval when not needed |
| `GATING_LOG_ONLY` | `false` | Log gating decisions without skipping (bake-in) |
| `ENABLE_QUERY_REWRITE` | `false` | Deterministic query normalization |
| `ENABLE_QUERY_REWRITE_LLM` | `false` | LLM query rewrite (requires rewrite enabled) |
| `ENABLE_HYBRID_RETRIEVAL` | `false` | Dense + sparse RRF merge |
| `ENABLE_RERANKER` | `false` | HTTP rerank sidecar |
| `ENABLE_SEMANTIC_DEDUPE` | `false` | Embedding-similarity dedupe before inject |
| `ENABLE_GRAPH_LOOKUP` | `false` | SQLite infra graph |
| `ENABLE_MEMGRAPHRAG` | `false` | Three-layer memory + PPR retrieval |
| `ENABLE_MODEL_ROUTING` | `false` | Model override by intent |
| `MODEL_ROUTING_MODE` | `suggest` | `suggest` or `force` |
| `ENABLE_TOOLS` | `false` | Whitelisted file reads |
| `ENABLE_ROLLING_MEMORY` | `false` | Last-question recall per conversation in SQLite (not a model summary) |
| `ENABLE_EMBED_CACHE` | `false` | In-request embed cache (respects `X-No-Cache`) |
| `EMBED_CACHE_MAX_ENTRIES` | `2048` | Bounded LRU capacity for the embed cache; oldest entries evicted past the cap, expired entries dropped on access |
| `ENABLE_TOKENIZER_ESTIMATE` | `false` | Use tiktoken (`cl100k_base`) for context budget and injection truncation |

Full rollout guidance: [Cognitive pipeline](cognitive-pipeline.md) and [COGNITIVE_RAG_PLAN.md](COGNITIVE_RAG_PLAN.md).

## Latency budgets

| Variable | Default | Purpose |
| --- | --- | --- |
| `COGNITIVE_LATENCY_BUDGET_MS` | `800` | Global budget; stages skip when remaining ms is below their `STAGE_BUDGET_*` |
| `STAGE_BUDGET_ROUTING_MS` | `0` | Min remaining ms to *start* model routing |
| `STAGE_BUDGET_REWRITE_MS` | `20` | Min remaining ms to start query rewrite |
| `STAGE_BUDGET_RETRIEVE_MS` | `50` | Min remaining ms to start embed + Qdrant/hybrid |
| `STAGE_BUDGET_GRAPH_MS` | `100` | Min remaining ms to start graph lookup |
| `STAGE_BUDGET_MEMGRAPHRAG_MS` | `200` | Min remaining ms to start MemGraphRAG |
| `STAGE_TIMEOUT_REWRITE_MS` | `2000` | Hard exec timeout for rewrite |
| `STAGE_TIMEOUT_RETRIEVE_MS` | `5000` | Hard exec timeout for retrieve (embed + search) |
| `STAGE_TIMEOUT_GRAPH_MS` | `2000` | Hard exec timeout for graph lookup |
| `STAGE_TIMEOUT_MEMGRAPHRAG_MS` | `5000` | Hard exec timeout for MemGraphRAG |
| `STAGE_EXEC_TIMEOUT_MS` | `30000` | Fallback exec timeout when a stage has no dedicated `STAGE_TIMEOUT_*` (tier0/intent/routing/memory/context) |
| `RETRIEVAL_CANDIDATE_K` | `20` | Candidate pool before rerank/top-k trim |
| `CONTEXT_BUDGET_RATIO` | `0.25` | Share of the context window reserved for RAG chunks (see rule below) |
| `CONTEXT_FALLBACK_CHARS` | `8000` | RAG budget in chars when the model's context size is unknown (tokenizer mode uses a quarter of this in tokens) |
| `DEFAULT_COMPLETION_RESERVE` | `1024` | Reserved tokens for model reply |
| `TIER0_MAX_CHARS` | `80` | Max query length for tier0 heuristic bypass |

Inject budget rule: RAG gets `CONTEXT_BUDGET_RATIO` of the window, capped by the room left after the conversation and `DEFAULT_COMPLETION_RESERVE` (`window - conversation - reserve`). A long chat only loses RAG once the prompt itself nearly fills the window. When the context size is unknown, the slice is `CONTEXT_FALLBACK_CHARS`, the window is assumed to be that slice divided by `CONTEXT_BUDGET_RATIO`, and the same cap applies. The trace shows `inject:budget0` only when the resolved budget is 0, and `inject:empty_text` when hits with blank text were dropped.

`STAGE_BUDGET_*` is only an entrance gate. `STAGE_TIMEOUT_*` / `RERANK_STAGE_TIMEOUT_MS` / `TOOL_BUDGET_MS` are hard `asyncio.wait_for` caps. Rerank uses `RERANK_TIMEOUT_MS` as its entrance minimum.

## Intent

| Variable | Default | Purpose |
| --- | --- | --- |
| `INTENT_MODEL` | *(empty)* | Model id for intent/rewrite calls, or `auto` to reuse the model llama-swap currently has loaded (via `/running`). Skips the LLM call when nothing is loaded, so it never forces a model swap |
| `INTENT_MODEL_URL` | *(empty)* | Optional dedicated endpoint for intent/rewrite calls; empty falls back to `LLAMA_SWAP_URL` |
| `INTENT_MODEL_AUTO_TTL_SEC` | `10` | Cache window for `auto` `/running` lookups; keep short so it tracks model swaps |
| `INTENT_CONFIDENCE_THRESHOLD` | `0.55` | Below this, intent may not gate retrieval |
| `INTENT_TIMEOUT_MS` | `150` | Intent call timeout |

## Hybrid retrieval and rerank

| Variable | Default | Purpose |
| --- | --- | --- |
| `HYBRID_DENSE_WEIGHT` | `0.7` | Dense weight in RRF merge (sparse weight is `1.0 - HYBRID_DENSE_WEIGHT`) |
| `SPARSE_RESERVE_FRACTION` | `0` | Fraction of `TOP_K` slots reserved for sparse-only hits after RRF. `0` = pure RRF (default; opt-in) |
| `SPARSE_INDEX_URL` | *(empty)* | BM25 sidecar base URL |
| `DENSE_BACKEND` | `qdrant` | Dense ANN: `qdrant` or `turbovec` |
| `TURBOVEC_URL` | *(empty)* | TurboVec dense sidecar (`sidecars/turbovec`, port 8097 typical) |
| `QDRANT_VECTORS_ON_DISK` | `false` | New collections store float32 vectors on disk (mmap); use after TurboVec is primary |
| `RECENCY_WEIGHT` | `0.1` | Recency boost on hits |
| `RERANKER_URL` | `http://127.0.0.1:8095` | Rerank base URL (cognitive sidecar, or llama-swap when `RERANK_API=openai`) |
| `RERANK_API` | `sidecar` | `sidecar` = `POST /rerank` pairs/indices; `openai` = `POST /v1/rerank` (llama-swap / llama-server) |
| `RERANK_MODEL` | `reranker-pool` | **Two meanings.** Proxy (`rag_proxy/config.py`): remote model id when `RERANK_API` selects the remote API mode (for example `reranker-pool`). Sidecar (`sidecars/rerank/app.py`): HuggingFace model name loaded at process start (the sidecar has its own default). Do not put `reranker-pool` in the sidecar unit or compose env, because that breaks the HF load. Proxy sidecar mode ignores this var in the POST body |
| `RERANK_TOP_K` | `5` | Chunks after rerank |
| `RERANK_TIMEOUT_MS` | `200` | Rerank entrance-gate minimum (ms of cognitive budget that must remain) |
| `RERANK_STAGE_TIMEOUT_MS` | `5000` | Rerank stage hard exec cap |

### TurboVec rollout (cut Qdrant RAM)

1. Run `turbovec-sidecar` / Docker `turbovec-index`; set `TURBOVEC_URL` (ingest dual-writes vectors).
2. Keep `DENSE_BACKEND=qdrant` until the sidecar is healthy; `POST /reindex` to rebuild from Qdrant if needed.
3. Flip `DENSE_BACKEND=turbovec`. Retune `SIMILARITY_THRESHOLD`, because TurboQuant scores are not identical to Qdrant cosine.
4. Set `QDRANT_VECTORS_ON_DISK=true` so new collections mmap float32. For an existing collection, PATCH without recreate (Qdrant rebuilds segments in the background; status goes `yellow` until green):

```bash
curl -X PATCH "$QDRANT_URL/collections/$QDRANT_COLLECTION" \
  -H 'Content-Type: application/json' \
  -d '{"vectors":{"":{"on_disk":true}},"hnsw_config":{"on_disk":true}}'
```

TurboVec remains the live ANN index; Qdrant is then payload (+ vector source for `/reindex`).

**Sidecar search:** `POST /search` runs top-k ANN first; `score_threshold` (and proxy `SIMILARITY_THRESHOLD`) filter hits *after* that shortlist, so you may get fewer than `limit` results.

**Id mapping:** ingest upserts use 32-char MD5 hex Qdrant ids. The sidecar maps the first 16 hex digits to TurboQuant uint64 keys and stores the full hex in SQLite (`*.ids.sqlite` beside the `.tvim` file). Qdrant scroll/retrieve often echoes the same point as a dashed UUID; the proxy folds dashed UUIDs onto bare hex before hybrid fusion and payload merge so TurboVec hits keep their chunk text.

**Persistence:** `TURBOVEC_AUTO_SAVE=true` (default) rewrites the `.tvim` file after every `/add`, `/remove`, and `/reindex`, plus on shutdown. During large bulk ingests, set `TURBOVEC_AUTO_SAVE=false` on the sidecar and call `POST /save` once when dual-write finishes to avoid heavy disk churn.

**Staged rebuild + live dual-write:** during `POST /reindex`, TurboVec builds a staged index and journals concurrent `/add` / `/remove` calls (`TurboRebuild.record_add` / `record_remove`), then replays the journal under the owner lock before swap (`commit`). Concurrent ingest during a rebuild is therefore safe; you do not need to pause the queue just because a reindex is running.

**`INGEST_TURBOVEC_REINDEX`:** keep `idle` (or `off`) at corpus scale. `each` triggers a full Qdrant scroll after every file (~10+ min on large collections) and is recovery-only. Dual-write is the steady-state path. Prefer Settings **Migrate Qdrant → sidecars** (or `scripts/migrate_qdrant_sidecars.py`) for a one-shot catch-up.

**After Qdrant collection clear:** dropping or clearing the Qdrant collection does not empty TurboVec. Run `POST /reindex` on the sidecar (or wipe `TURBOVEC_INDEX_PATH` and its `.ids.sqlite`) before serving with `DENSE_BACKEND=turbovec`.

## Graph, tools, memory, MemGraphRAG

| Variable | Default | Purpose |
| --- | --- | --- |
| `GRAPH_DB_PATH` | `/var/lib/rag_proxy/graph.sqlite` | Infra graph SQLite |
| `GRAPH_MAX_DEPTH` | `2` | Graph traversal depth |
| `TOOL_ALLOWED_ROOTS` | *(empty)* | Comma-separated absolute paths for file tools |
| `TOOL_TIMEOUT_SEC` | `5` | Per-tool call timeout |
| `TOOL_BUDGET_MS` | `300` | Tools stage min budget |
| `TOOL_MAX_OUTPUT_CHARS` | `4000` | Max chars read per tool |
| `MEMORY_DB_PATH` | `/var/lib/rag_proxy/memory.sqlite` | Rolling memory SQLite |
| `MEMORY_TTL_HOURS` | `72` | Saved memory older than this is not injected (`0` = never expires). Expired rows are skipped, not deleted; the next refresh overwrites them |
| `MEMORY_REFRESH_TURNS` | `8` | Save the current question every N user turns (`0` = never save) |
| `MEMGRAPHRAG_DB_PATH` | `/var/lib/rag_proxy/memgraphrag.sqlite` | MemGraphRAG index |
| `MEMGRAPHRAG_FACT_TOP_K` | `20` | Fact candidates for PPR |
| `MEMGRAPHRAG_PPR_DAMPING` | `0.85` | PageRank damping |
| `MEMGRAPHRAG_PPR_ITERATIONS` | `20` | PPR iterations |
| `MEMGRAPHRAG_PASSAGE_NODE_WEIGHT` | `0.5` | Passage node weight in graph |
| `MEMGRAPH_BUILD_LLM_URL` | `http://127.0.0.1:8080/v1` | LLM for offline entity/relation extraction |
| `MEMGRAPH_BUILD_LLM_MODEL` | `qwen3.5-9b-turbo` | Model name for build script |
| `MEMGRAPH_BUILD_MAX_CHUNKS` | `1000` | Qdrant sample size / chunk cap |
| `MEMGRAPH_BUILD_CONCURRENCY` | `3` | Parallel LLM calls during build |
| `MEMGRAPH_BUILD_EMBED_URL` | *(EMBED_URL)* | Embed endpoint for fact vectors at build time |
| `MEMGRAPH_BUILD_SKIP_RELATIONS` | `false` | Entity-only extraction (faster) |

Env-only defaults above come from `rag_proxy/config.py`. Rag-admin **Settings → MemGraphRAG index build** defaults `MEMGRAPH_BUILD_LLM_URL` to `http://192.168.1.202:8081/v1` (homelab remote qwen); override in Settings or env.

Build and rollout: [MemGraphRAG operator guide](memgraphrag.md). Rag-admin **Settings → MemGraphRAG index build** uses the same `MEMGRAPH_BUILD_*` keys (stored in admin SQLite; env vars are the fallback).

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_REGISTRY_TTL_SEC` | `300` | Cache TTL for `/v1/models` |
| `MODEL_CAPABILITIES_JSON` | *(empty)* | JSON overrides for model capabilities |
| `MODEL_ROUTES_JSON` | *(empty)* | JSON intent → model map |

## Transcript capture

Optional JSONL capture for fine-tuning exports and RAG improvement review. This is separate from observability logs and is disabled by default.

| Variable | Default | Purpose |
| --- | --- | --- |
| `ENABLE_TRANSCRIPT_CAPTURE` | `false` | Master switch for transcript JSONL capture |
| `FINETUNE_LOG_PATH` | `/var/lib/rag_proxy/capture/finetune.jsonl` | Sanitized request + assistant completion stream |
| `RAG_IMPROVEMENT_LOG_PATH` | `/var/lib/rag_proxy/capture/rag_improvement.jsonl` | Query, retrieval metadata, hits, and Q&A stream |
| `TRANSCRIPT_STRIP_PROXY_ARTEFACTS` | `true` | Strip injected RAG and rolling-memory system blocks from captured messages. Injection wraps each block in `<rag-context-start>` / `<rag-context-end>` markers (`rag_proxy/rag_context.py`) so blank lines inside chunks do not truncate the strip early (#23) |
| `TRANSCRIPT_HEADER_OPT_IN` | `false` | Require `X-Capture-Log: true` per request when enabled |
| `TRANSCRIPT_SAMPLE_RATE` | `1.0` | Capture sample rate from `0.0` to `1.0` |
| `TRANSCRIPT_HIT_PREVIEW_CHARS` | `300` | Max characters of each hit stored in RAG improvement records |
| `ENABLE_RAG_CORPUS_AUTO_INGEST` | `false` | Promote eligible RAG Q&A pairs to Qdrant after JSONL append |
| `RAG_CORPUS_COLLECTION` | `nomad_conversation_derived` | Derived Q&A collection; separate from `QDRANT_COLLECTION` by default |
| `RAG_CORPUS_MIN_ANSWER_CHARS` | `100` | Minimum answer length for auto-ingest promotion |
| `RAG_CORPUS_REQUIRE_CHUNKS` | `false` | Require at least one injected chunk before promotion |

Offline helpers:

```bash
python scripts/export_finetune_dataset.py --input /var/lib/rag_proxy/capture/finetune.jsonl --output finetune_messages.jsonl
python scripts/promote_rag_corpus.py --input /var/lib/rag_proxy/capture/rag_improvement.jsonl --dry-run
```

## Observability

| Variable | Default | Purpose |
| --- | --- | --- |
| `ENABLE_REQUEST_TRACE` | `true` | Per-request pipeline summary logs |
| `ENABLE_JSON_LOGS` | `false` | JSON pipeline logs instead of text |
| `ENABLE_METRICS` | `false` | Expose `GET /metrics` on proxy port |

Details: [Observability](observability.md).

## RAG admin and ingest (optional)

Used by `rag_admin/` and `ingest/`, which are separate from the proxy. Not required for proxy-only deploys.

| Variable | Default | Purpose |
| --- | --- | --- |
| `ADMIN_HOST` | `127.0.0.1` | Admin UI bind |
| `ADMIN_PORT` | `8087` | Admin UI port |
| `ADMIN_DB_PATH` | `/opt/ai/rag/admin.sqlite` | Admin SQLite |
| `ZIM_DIR` | `/opt/ai/rag/zim` | ZIM archive directory |
| `UPLOAD_DIR` | `/opt/ai/rag/uploads` | PDF/text uploads |
| `ADMIN_SESSION_SECRET` | *(must change)* | Session signing key |
| `ADMIN_PASSWORD` | *(must change)* | Login password |
| `ADMIN_SESSION_TTL_SECONDS` | `604800` (7 days) | Server-side session lifetime; cookie `max-age` matches |
| `ADMIN_LOGIN_MAX_ATTEMPTS` | `5` | Failed logins per client IP before lockout |
| `ADMIN_LOGIN_LOCKOUT_MINUTES` | `15` | Lockout window for failed logins (HTTP 429) |
| `ADMIN_TRUSTED_PROXIES` | *(empty)* | Comma-separated IPs/CIDRs allowed to set forwarding headers. Set this to your reverse proxy or tunnel address if admin sits behind one. If it is empty, all clients share the proxy's address for rate limiting. |
| `ADMIN_ALLOW_INSECURE_DEFAULTS` | none | Set `true` for local dev only |

**Session cookies (Track D):** Login creates a row in `admin_sessions` (same SQLite as `ADMIN_DB_PATH`). The cookie value is `session_id.exp.hmac` where `hmac` signs `session_id.exp` with `ADMIN_SESSION_SECRET`. Logout sets `revoked_at` on the row. Auth checks HMAC, expiry, and that the row exists and is not revoked. **Upgrading invalidates** old static `authenticated` cookies, so users must log in again.

**Login rate limit:** Per client IP. When `ADMIN_TRUSTED_PROXIES` is set and the TCP peer is inside one of those IPs/CIDRs, the key is `CF-Connecting-IP` when present, else the first hop of `X-Forwarded-For`; otherwise the peer address is used and forwarding headers are ignored, so they cannot be spoofed to dodge the limit. The forwarded value is used only if it parses as an IP address; blank or invalid values fall back to the next source and finally the peer. The trusted proxy must overwrite (not append to) these headers. After `ADMIN_LOGIN_MAX_ATTEMPTS` failures within `ADMIN_LOGIN_LOCKOUT_MINUTES`, `POST /login` returns HTTP 429 until the window elapses. Successful login clears the counter for that IP.

| Variable | Default | Purpose |
| --- | --- | --- |
| `INGEST_BATCH_SIZE` | `64` | Texts per embed HTTP request / Qdrant upsert batch |
| `INGEST_EMBED_CONCURRENCY` | `4` | Concurrent in-flight embed batches (match `llama-server --parallel`) |
| `INGEST_EMBED_URLS` | *(empty)* | Comma-separated embed endpoints for ingest round-robin; empty = `EMBED_URL` |
| `INGEST_MAX_ARTICLES` | `0` | ZIM article cap (`0` = unlimited) |
| `INGEST_SPARSE_REINDEX` | `idle` | Sparse sidecar reindex mode |
| `INGEST_TURBOVEC_REINDEX` | `idle` | TurboVec rebuild from Qdrant (`off` / `each` / `idle`; dual-write is primary) |
| `INGEST_STALL_MINUTES` | `15` | Stall detection for ingest jobs |
| `INGEST_HIDE_INDEXED_MINUTES` | `60` | Hide Indexed file rows on `/jobs` after N minutes (`0` = show all) |
| `QDRANT_UPSERT_TIMEOUT_SEC` | `180` | Per-batch upsert timeout (`ingest/qdrant_writer.py`); raise on slow Qdrant hosts |
| `QDRANT_UPSERT_RETRIES` | `4` | Retries on upsert disconnect/5xx before bisecting the batch |
| `QDRANT_UPSERT_BACKOFF_SEC` | `2` | Base backoff between upsert retries |
| `INGEST_CHUNK_SIZE_TOKENS` | `512` | Target chunk size in tokens (nomic-embed range) |
| `INGEST_CHUNK_OVERLAP_TOKENS` | `64` | Chunk overlap in tokens (~12.5%) |
| `INGEST_CHUNK_TOKENIZER` | `nomic-ai/nomic-embed-text-v1.5` | Tokenizer for chunk sizing |
| `INGEST_CHUNK_SEMANTIC` | `true` | Use semantic chunking when deps installed |
| `INGEST_CHUNK_SEMANTIC_MODEL` | `minishlab/potion-base-32M` | Embedding model for semantic boundaries |
| `INGEST_CHUNK_MIN_TOKENS` | `100` | Merge adjacent chunks below this token count before embed |
| `INGEST_FILE_CONCURRENCY` | auto | Parallel file worker threads (planner-set; hot-reloads via `resize_file_workers`) |
| `INGEST_CHUNK_CONCURRENCY` | `min(4, cores/2)` | Concurrent chunk executions across file workers |
| `RAG_PROXY_URL` | `http://127.0.0.1:8081` | Proxy URL for admin smoke hooks |
| `RAG_ADMIN_ENV_FILE` | `/opt/ai/config/rag-admin.env` | Admin/ingest env file (Settings UI writes here) |
| `RAG_PROXY_ENV_FILE` | `/opt/ai/config/rag-proxy.env` | Proxy env file (Settings UI writes cognitive/proxy groups here) |
| `RAG_REPO_ROOT` | repo root | Path for admin background jobs |
| `RAG_ADMIN_JOB_LOG_DIR` | `/var/lib/rag_proxy/admin_jobs` | Background job logs (MemGraph build + Qdrant→sidecar migrate) |
| `MIGRATE_HTTP_TIMEOUT_SEC` | `7200` | HTTP timeout for `scripts/migrate_qdrant_sidecars.py` (TurboVec/BM25 `/reindex`; min 60) |
| `RAG_PROXY_RESTART_CMD` | `systemctl restart rag-proxy` | Optional restart hook from Settings |
| `RAG_ADMIN_RESTART_CMD` | `systemctl restart rag-admin` | Optional restart hook from Settings |
| `PROXY_GRACEFUL_SHUTDOWN_SEC` | `15` | Max seconds uvicorn waits for open connections on proxy stop |
| `EMBED_IDLE_POLL_SEC` | `15` | Admin idle-guard poll interval |
| `EMBED_STARTUP_TIMEOUT_SEC` | `120` | Max wait for embed health after on-demand start |
| `EMBED_ACTIVITY_STAMP_PATH` | `/var/lib/rag_proxy/embed_last_activity` | Shared last-embed timestamp (ingest + proxy) |
| `EMBED_ON_DEMAND` | `true` | Start/stop nomic systemd units around embed work (Linux + systemctl). Set **`false`** when `EMBED_URL` is llama-swap |
| `EMBED_QUERY_ALWAYS_ON` | `false` | Keep the query embed (`nomic-embed.service`, :8089) loaded so RAG queries never wait for llama-server to start. Costs ~1 GiB VRAM |
| `EMBED_IDLE_STOP_SEC` | `180` | Unload all nomic units after this many idle seconds (queue empty) |
| `EMBED_IDLE_PAUSED_SEC` | `30` | Unload after pause when no embed activity |
| `NOMIC_QUERY_EMBED_PORT` | `8089` | Port bound by `nomic-embed.service`; on-demand start only touches this unit when `EMBED_URL` points here |
| `SIDECAR_ON_DEMAND` | `true` | Admin starts sidecars before ingest and stops the sparse sidecar during bulk ingest (Linux + systemctl) |
| `SIDECAR_STARTUP_TIMEOUT_SEC` | `600` | Max wait for the sparse sidecar to become healthy after on-demand start |
| `SIDECAR_RERANK_STARTUP_TIMEOUT_SEC` | `180` | Max wait for the rerank sidecar health after on-demand start |
| `SIDECAR_LIFECYCLE_POLL_SEC` | `20` | Admin sidecar guard poll interval |
| `SIDECAR_SYSTEMCTL` | a wrapper under `/opt/ai/bin/` (see `ingest/sidecar_lifecycle.py`) | `sudo -n` wrapper the guard uses for start/stop when it is not root. Falls back to `sudo -n systemctl` if the file is missing |
| `SIDECAR_RERANK_DURING_INGEST` | `true` | Keep the rerank sidecar running during ingest. Set `false` to let the guard stop it for bulk runs |
| `RAG_ADMIN_ENV_EXAMPLE_FILE` | repo `.env.example` | Env template the Settings UI falls back to for values not set in either env file |
| `SPARSE_SIDECAR_UNIT` | `sparse-sidecar.service` | systemd unit the sidecar guard starts/stops for BM25 |
| `RERANK_SIDECAR_UNIT` | `rerank-sidecar.service` | systemd unit the sidecar guard starts for rerank |
| `TURBOVEC_SIDECAR_UNIT` | `turbovec-sidecar.service` | systemd unit ensured up during ingest (not stopped; dual-write) |
| `ADMIN_GRACEFUL_SHUTDOWN_SEC` | `15` | Max seconds uvicorn waits for open connections on admin stop |
| `ARXIV_USER_AGENT` | *(built-in default)* | User-Agent for arXiv catalog API |

## Sidecar services (optional)

Not loaded by `rag_proxy/config.py`. Set in Docker compose or sidecar unit env.

| Service | Key vars | Default bind |
| --- | --- | --- |
| Rerank (`sidecars/rerank/`) | `RERANK_MODEL` (HF id, default `BAAI/bge-reranker-base`), `RERANK_HOST`, `RERANK_PORT` | `8095` |
| Sparse BM25 (`sidecars/sparse/`) | `SPARSE_HOST`, `SPARSE_PORT`, `SPARSE_REFRESH_SEC`, `SPARSE_INITIAL_RETRY_SEC`, `SPARSE_RETRY_MAX_SEC`, `SPARSE_SCROLL_BATCH`, `SPARSE_MAX_POINTS`, `SPARSE_INDEX_PATH`, `SPARSE_MMAP`, `SPARSE_N_THREADS`, `QDRANT_URL` (default `http://qdrant:6333`), `QDRANT_COLLECTION` | `8096` |
| MCP RAG (`sidecars/mcp_rag/`) | `MCP_HOST`, `MCP_PORT`, `MCP_TRANSPORT`, `MCP_RAG_USER_AGENT`, `MCP_PERSONAL_STORE_PATH` | `9001` |
| TurboVec dense (`sidecars/turbovec/`) | `TURBOVEC_HOST`, `TURBOVEC_PORT`, `TURBOVEC_DIM`, `TURBOVEC_BIT_WIDTH`, `TURBOVEC_INDEX_PATH`, `TURBOVEC_SCROLL_BATCH`, `TURBOVEC_AUTO_SAVE`, `QDRANT_URL` (default `http://qdrant:6333`), `QDRANT_COLLECTION` | `8097` |

### TurboVec tuning

TurboVec `TURBOVEC_AUTO_SAVE` defaults to `true` (save after each mutating request). Set `false` during bulk ingest dual-write; finish with `POST /save`. See [TurboVec rollout](#turbovec-rollout-cut-qdrant-ram).

### Sparse BM25 tuning

Sparse `SPARSE_N_THREADS` defaults to `0` (all CPUs). Regex tokenize fans out on that pool and runs while Qdrant pages are still scrolling, so a rebuild is not a single-thread tail after the fetch. Search is one query at a time and does not use the pool. Set a lower number if a rebuild should leave cores for llama-server.

Sparse `SPARSE_MAX_POINTS` defaults to `0` (index the whole collection). A full rebuild still materialises the BM25 CSC on the heap (measured ~6.3 KB/doc, so 1.5M docs peak near 12.8 GB). Set `SPARSE_INDEX_PATH` (default in the shipped unit: `/var/lib/rag_proxy/sparse`) so that after finalize the sidecar writes the CSC + jsonl corpus to NVMe and reopens both with `numpy`/`jsonl` mmap (`SPARSE_MMAP=true`). Steady-state RSS then tracks the working set rather than the whole inverted index plus document text, and a restart loads the snapshot instead of scrolling Qdrant. Empty `SPARSE_INDEX_PATH` keeps the old heap-only behaviour. Cap `SPARSE_MAX_POINTS` only on memory-constrained hosts; `GET /health` reports `truncated: true` when the cap is hiding part of the corpus, plus `mmap` / `persist_dir` when a snapshot is live. Every `SPARSE_REFRESH_SEC` tick rebuilds from scratch (~12 min at 1.5M docs), so keep that interval long. The shipped unit uses 6 h. It is only a safety net, because the ingest worker already reindexes on idle via `INGEST_SPARSE_REINDEX`.

Failed syncs (Qdrant still booting, network blip) do **not** wait a full `SPARSE_REFRESH_SEC`. The refresh loop uses capped exponential backoff: start at `SPARSE_INITIAL_RETRY_SEC` (default `5`), double until `SPARSE_RETRY_MAX_SEC` (default `300`), then return to `SPARSE_REFRESH_SEC` after a successful sync.

Proxy references rerank/sparse/turbovec via `RERANKER_URL`, `SPARSE_INDEX_URL`, and `TURBOVEC_URL` only.

Details: [docker/README.md](../docker/README.md).

## Docker compose (`docker/.env`)

`docker compose up -d --build` starts **rag-proxy only**. Chat, embeddings, and Qdrant are external unless you enable profiles:

| Profile | Adds |
| --- | --- |
| *(default)* | `rag-proxy` |
| `qdrant` | Bundled Qdrant on the compose network |
| `cognitive` | Rerank, sparse BM25, TurboVec sidecars (URLs wired in `docker-compose.yml`) |
| `llama-swap` | Optional bundled GPU router for single-box dev. Not started by default |

Set `LLAMA_SWAP_URL`, `EMBED_URL`, and `QDRANT_URL` in `docker/.env` before `up`. There is no nomic-embed container. Walkthrough: [docker/README.md](../docker/README.md).

## Runtime config: proxy vs rag_admin

**rag_proxy** has no in-process settings API. Change `.env` (or systemd `EnvironmentFile`) and restart the proxy. Per-request overrides use HTTP headers. See [Headers and clients](headers-and-clients.md).

**rag_admin** persists operator knobs via `GET /settings`, `POST /settings/save/{group}`, and `GET /api/settings/status`. Saved values are written to `RAG_ADMIN_ENV_FILE` / `RAG_PROXY_ENV_FILE`; ingest worker hot-reloads some keys; proxy and cognitive flags require a proxy restart.

## See also

- [Getting started](getting-started.md#configure-env): the minimum `.env` to get a first answer.
- [Deployment](deployment.md): where the env files live under systemd and Docker.
- [Ingest and admin](ingest-and-admin.md): the Settings UI that writes these env files for you.

## Linked from

<!-- backlinks:start -->
- [Admin Codemap](CODEMAPS/admin.md)
- [Architecture](architecture.md)
- [Codemaps](CODEMAPS/INDEX.md)
- [Cognitive pipeline](cognitive-pipeline.md)
- [Cognitive RAG Proxy: Operator Reference](COGNITIVE_RAG_PLAN.md)
- [Deployment](deployment.md)
- [Getting started](getting-started.md)
- [Headers and clients](headers-and-clients.md)
- [Ingest and admin](ingest-and-admin.md)
- [MemGraphRAG operator guide](memgraphrag.md)
- [Observability](observability.md)
- [Performance tuning](performance.md)
- [rag_proxy](../README.md)
- [rag_proxy docs](README.md)
- [Scripts](../scripts/README.md)
- [Sidecars Codemap](CODEMAPS/sidecars.md)
<!-- backlinks:end -->
