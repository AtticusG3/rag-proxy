[Docs home](README.md) › Ingest and admin

# Ingest and admin

> **Type:** How-to · **Audience:** operators · **Last reviewed:** 2026-11-30 · **Owner:** @kevyn

Optional content management stack for indexing ZIM archives, PDFs, and text into Qdrant. It is separate from the core proxy. You can run `rag_proxy` against an existing Qdrant collection without ever running admin/ingest.

## Deployment topology

| Component | Typical placement |
| --- | --- |
| `rag_proxy` | Any host with network access to Qdrant, embed, and the upstream chat API (`LLAMA_SWAP_URL`) |
| `rag_admin` + ingest | Optional; same host or a dedicated indexing machine |

Admin upserts vectors to Qdrant; the proxy reads the same `QDRANT_URL` / `QDRANT_COLLECTION`. Nothing needs to share a host. Only reachable URLs and paths matter.

```mermaid
flowchart TB
  subgraph optional["Optional: indexing host"]
    ADMIN["rag_admin UI"]
    WORKER["IngestWorker"]
    SRC["ZIM / PDF / text uploads"]
  end

  subgraph shared["Shared infrastructure"]
    QD["Qdrant collection"]
    EM["embed endpoint"]
    SP["Sparse index\noptional BM25"]
  end

  subgraph runtime["Any host: chat runtime"]
    RP["rag_proxy"]
    LS["upstream API"]
  end

  SRC --> ADMIN --> WORKER
  WORKER -->|"chunk, embed, upsert"| QD
  WORKER --> EM
  WORKER -.->|"reindex sparse"| SP
  RP -->|"read chunks"| QD
  RP --> LS
```

This repository ships `rag-proxy.service`, `rag-admin.service`, and `nomic-embed.service` examples. Edit paths and `User=` before install. Cron helpers load admin env via `RAG_ADMIN_ENV_FILE` (default `/opt/ai/config/rag-admin.env`); `catalog_weekly_update.py` also accepts legacy alias `RAG_ADMIN_ENV`.

## Components

| Component | Path | Role |
| --- | --- | --- |
| RAG admin UI | `rag_admin/` | Web UI: catalog, uploads, job queue, content explorer |
| Ingest worker | `ingest/` | Background worker: chunk, embed, upsert to Qdrant |
| Offline MemGraphRAG index | `scripts/build_memgraphrag_index.py` | Build MemGraphRAG SQLite from chunks |

Admin embeds the ingest worker in-process (`IngestWorker` started from `rag_admin/app.py` lifespan).

## RAG admin UI

### Run

```bash
# From repo root with shared .env
python -m rag_admin
```

Uses uvicorn; bind and paths from environment (see below).

### Features

- Dashboard and ingest job status
- ZIM catalog subscriptions and downloads
- PDF/text upload queue
- Content Explorer: browse remote catalogs and manage subscriptions (`/explorer`)
- arXiv and archive catalog providers (`rag_admin/catalog/`)
- **Settings** (`/settings`): persist ingest, proxy, cognitive, MemGraphRAG, and observability knobs to env files (see below)

### Content Explorer (catalog browse)

`/explorer` browses remote catalogs so you can subscribe and download into the ingest queue. It is not a viewer for already-indexed Qdrant chunks.

| Source id | Tab label | Role |
| --- | --- | --- |
| `kiwix` | Kiwix (official) | Official ZIM mirror (`lb.download.kiwix.org`). **Default** when you open `/explorer` with no `source=` query |
| `dotsrc` | Kiwix (dotsrc) | Danish dotsrc mirror. Still enabled for existing subscriptions and deep paths, but its root listing is category folders with no ZIM links, so it is a poor first screen |
| `archive` | Internet Archive | Collections and item files (ZIM, PDF, text) |
| `arxiv` | arXiv | Category browse and paper PDF subscribe |

`DEFAULT_SOURCE` in `rag_admin/catalog/providers.py` is `kiwix` (#55). HTML and JSON browse endpoints (`GET /explorer`, `GET /api/catalog/browse`) both default to that id. Pass `?source=dotsrc` (or another enabled id) when you need a different tab. Planned sources (`gutenberg`, `openlibrary`, `wikimedia`) stay in the registry with `enabled=False` until wired.

### Settings UI

The admin UI writes overrides to env files on disk. It does **not** hot-reload `rag_proxy` in memory. After saving proxy or cognitive groups, restart the proxy (or use **Restart proxy** when `RAG_PROXY_RESTART_CMD` is set).

| Tab | Env file target | Hot-reload in admin |
| --- | --- | --- |
| Dense ingest & BM25 | `RAG_ADMIN_ENV_FILE` | Yes: ingest worker picks up batch size, pool URLs, `EMBED_MODEL`, pause |
| Proxy RAG retrieval | `RAG_PROXY_ENV_FILE` | No: restart proxy |
| Cognitive pipeline | `RAG_PROXY_ENV_FILE` | No: restart proxy |
| MemGraphRAG runtime | `RAG_PROXY_ENV_FILE` | No: restart proxy |
| MemGraphRAG index build | admin SQLite + env fallback | Build jobs via **Start build** |
| Logging & metrics | `RAG_PROXY_ENV_FILE` | No: restart proxy |

Paths default to `/opt/ai/config/rag-admin.env` and `/opt/ai/config/rag-proxy.env` (`RAG_ADMIN_ENV_FILE`, `RAG_PROXY_ENV_FILE`). Shared keys on the ingest tab (`EMBED_URL`, `QDRANT_URL`, `QDRANT_COLLECTION`, `SPARSE_INDEX_URL`) are mirrored into both files.

**One value per line:** `POST /settings/save/{group}` and `write_env_file` reject any admin/proxy field value that contains CR, LF, or NUL (`rag_admin/env_file.validate_env_values`). The save redirects with an error flash (for example `EMBED_URL must not contain CR, LF, or NUL`) and leaves both env files and admin SQLite unchanged. Paste single-line URLs and paths only. Multiline secrets or accidental newline injection cannot be written into `KEY=VALUE` env files.

**Env-only (not in Settings UI):** `UPSTREAM_*`, model registry JSON, transcript capture (except `ENABLE_TRANSCRIPT_CAPTURE`), and most latency-budget knobs. Set these in env and restart. Chunk size changes require `python scripts/requeue_all_ingest.py` for existing files.

**Port topology:** Settings **Primary embed URL** defaults to `http://127.0.0.1:8089` in schema (legacy embed unit). Set it to your production `EMBED_URL` (for example the model router's `embed-pool` on `:8081`). The value is mirrored to `rag-proxy.env`. Bulk ingest uses `EMBED_URL` unless **Ingest embed URLs** (`INGEST_EMBED_URLS`) is set (comma-separated round-robin; empty = `EMBED_URL`).

Status API: `GET /api/settings/status` (service reachability for the Settings page).

### Security

Startup **refuses** default `ADMIN_SESSION_SECRET` and `ADMIN_PASSWORD` unless `ADMIN_ALLOW_INSECURE_DEFAULTS=true` (local dev only). Set strong secrets before exposing beyond localhost.

Auth is session-cookie based (`rag_admin_session`). Unauthenticated **page** requests redirect to `/login` (303). Unauthenticated **`/api/*`** requests return JSON `401` with `{"detail": "Not authenticated"}` from the auth middleware (`rag_admin/auth.py`). Raising `HTTPException` inside that middleware used to surface as a bare `500`; clients should treat `401` as "log in again", not as a server fault (#19).

Public without a session: `/health`, `/login`, `/static`, `/favicon.ico`.

Default bind: `127.0.0.1:8087`. Configure **Primary embed URL** to match proxy (`embed-pool` typical); set **Ingest embed URLs** to override the embed endpoint used by bulk ingest alone.

## Environment variables

Proxy and admin share many vars (`EMBED_URL`, `QDRANT_URL`, `QDRANT_COLLECTION`). When unset, defaults differ: `rag_proxy/config.py` uses `QDRANT_URL=http://192.168.1.36:6333`; `rag_admin/config.py` uses `http://127.0.0.1:6333`. Set explicitly in `.env` for both services.

Admin-specific (from `.env.example` comments and `rag_admin/config.py`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `ADMIN_HOST` | `127.0.0.1` | UI bind address |
| `ADMIN_PORT` | `8087` | UI port |
| `ADMIN_DB_PATH` | `/opt/ai/rag/admin.sqlite` | Job/catalog SQLite |
| `ZIM_DIR` | `/opt/ai/rag/zim` | Downloaded ZIM files |
| `UPLOAD_DIR` | `/opt/ai/rag/uploads` | Uploaded PDFs/text |
| `ADMIN_SESSION_SECRET` | *(required)* | Session cookie signing |
| `ADMIN_PASSWORD` | *(required)* | Login password |
| `ADMIN_ALLOW_INSECURE_DEFAULTS` | none | `true` for local dev only |
| `INGEST_BATCH_SIZE` | `64` | Texts per embed HTTP request / Qdrant upsert batch |
| `INGEST_EMBED_CONCURRENCY` | `4` | Concurrent in-flight embed batches (auto-set when using VRAM pool) |
| `INGEST_EMBED_URLS` | none | Comma-separated embed endpoints for ingest round-robin (generated pool file) |
| `INGEST_MAX_ARTICLES` | `0` | ZIM article limit (`0` = unlimited) |
| `INGEST_SPARSE_REINDEX` | `idle` | When to trigger sparse sidecar reindex |
| `INGEST_TURBOVEC_REINDEX` | `idle` | When to rebuild TurboVec from Qdrant (`off` / `each` / `idle`). Dual-write is primary; use `idle` at corpus scale, because `each` full-scrolls after every file |
| `INGEST_STALL_MINUTES` | `15` | Mark jobs stalled after no progress |
| `INGEST_HIDE_INDEXED_MINUTES` | `60` | Hide Indexed rows on `/jobs` after this many minutes (`0` = show all; `?show_indexed=1` overrides) |
| `RAG_PROXY_URL` | `http://127.0.0.1:8081` | Optional proxy URL for admin smoke hooks |

Full list: [Configuration: RAG admin and ingest](configuration.md#rag-admin-and-ingest-optional).

## Ingest pipeline

1. **Queue**: jobs created from UI (ZIM path, upload, catalog subscription).
2. **Read**: ZIM (`ingest/zim_reader.py`), PDF (`ingest/pdf_reader.py`), or plain text.
   - ZIM HTML is sanitized in `ingest/zim_sanitize.py` before chunking: drop `script`/`style`/`noscript` and site chrome (`nav`/`header`/`footer`), prefer the largest main-content root when it keeps enough text (DevDocs `._content`, NHS `#maincontent`, SE `#content`, MediaWiki `#mw-content-text`), and preserve paragraph breaks.
   - **MediaWiki-like** titles/paths only: skip non-article namespaces (`Category:`, `File:`, …) and drop wiki chrome plus trailing References / See also / External links sections.
   - **PDFs:** many "searchable" scans use owner encryption with an empty user password. `ingest/pdf_reader.py` tries `decrypt("")` via pypdf; install `cryptography` (`requirements-admin.txt`) for AES. A real user password raises `ValueError` and fails the file.
   - Existing indexed ZIM points stay as-is until you re-queue (`python scripts/requeue_all_ingest.py` or re-ingest per file).
3. **Chunk**: `ingest/chunking_strategy.py` picks a Chonkie strategy per document; `ingest/chunking.py` loads token size/overlap from env and runs the chunker with strategy-specific fallbacks. Default **512 tokens / 64 overlap** (~12.5%) using the `INGEST_CHUNK_TOKENIZER` tokenizer when available.
4. **Embed**: `ingest/embedder.py` calls `EMBED_URL` (the same `/v1/embeddings` API as the proxy).
5. **Write**: `ingest/qdrant_writer.py` upserts to `QDRANT_COLLECTION`.
6. **Sparse reindex**: optional POST to `SPARSE_INDEX_URL` when `INGEST_SPARSE_REINDEX` triggers (hybrid cognitive mode).
7. **TurboVec dual-write**: when `TURBOVEC_URL` is set, each upsert also `POST /add` to the dense sidecar; optional `INGEST_TURBOVEC_REINDEX` rebuilds from Qdrant. Mid-rebuild dual-writes are journaled and replayed before the staged index swaps in ([Configuration: TurboVec](configuration.md#turbovec-rollout-cut-qdrant-ram)).

### Migrate Qdrant → sidecars

Settings **Dense ingest** tab → **Migrate Qdrant → sidecars** (`POST /settings/sidecars/migrate`) runs `scripts/migrate_qdrant_sidecars.py` as a background job (`JOB_SIDECAR_MIGRATE`). It compares TurboVec/BM25 `/health` counts to Qdrant `points_count`, `POST /reindex` only when out of sync, then `POST /save` for TurboVec. Already-synced or unconfigured sidecars are skipped. Does **not** flip `DENSE_BACKEND`: switch to `turbovec` yourself after TurboVec is full. Logs under `RAG_ADMIN_JOB_LOG_DIR`; Stop calls `POST /settings/sidecars/migrate/stop`. CLI equivalent: `python scripts/migrate_qdrant_sidecars.py --qdrant-url … --collection … --turbovec-url … --sparse-url …` (`MIGRATE_HTTP_TIMEOUT_SEC`, default 7200).

If you **clear or drop the Qdrant collection** (`clear_collection`, admin wipe, or recreate), TurboVec still holds the old vectors until you **`POST /reindex`** on the sidecar (or run Migrate). With `DENSE_BACKEND=turbovec`, stale sidecar data causes wrong or missing retrieval until reindex completes. For bulk dual-write runs, set sidecar `TURBOVEC_AUTO_SAVE=false` and `POST /save` once when ingest finishes ([Configuration: TurboVec rollout](configuration.md#turbovec-rollout-cut-qdrant-ram)).

With `SIDECAR_ON_DEMAND=true` (default), admin starts the rerank/sparse sidecars before ingest and **stops the sparse sidecar during bulk ingest** to free RAM, reindexing once the run settles. Override the units with `SPARSE_SIDECAR_UNIT` / `RERANK_SIDECAR_UNIT` ([Configuration](configuration.md#rag-admin-and-ingest-optional)).

### Chunk strategy selection

| Strategy | When | Typical sources |
| --- | --- | --- |
| `recursive` | Markdown structure (headers, frontmatter, tables) | `.md`, fleet docs, schema nodes |
| `sentence` | Flowing prose without reliable formatting | ZIM articles, plain PDFs, narrative `.txt` |
| `semantic` | Dense technical writing where topics do not follow layout | arXiv PDFs, academic papers (requires `chonkie[semantic]`) |
| `token` | Unstructured scrapes / OCR dumps | Long single-line text, weak paragraph breaks |
| `code` | Source-heavy content | Scripts, playbooks (requires `chonkie[code]`) |

**Evaluation order** (`select_chunk_strategy` in `ingest/chunking_strategy.py`). The first match wins:

1. `code`: fenced blocks or >=25% code-like lines in the first 120 lines
2. `token`: unstructured/OCR dumps (long lines, few paragraph breaks)
3. `recursive`: `.md` suffix or markdown structure (headers, frontmatter, tables) on any file type
4. `semantic`: arXiv path/stem or >=2 academic markers in the first 4k chars (when `INGEST_CHUNK_SEMANTIC=true`)
5. `sentence`: `file_type` is `pdf`, then `zim`, then `text`
6. `recursive`: default

Code-heavy academic PDFs can match step 1 before step 4; they will not use semantic chunking unless code detection fails.

On failure or empty output, each primary strategy walks its own fallback chain (`ingest/chunking.py`):

| Primary | Fallback chain |
| --- | --- |
| `semantic` | `sentence` → `recursive` → `token` |
| `code` | `recursive` → `token` |
| `sentence` | `recursive` → `token` |
| `recursive` | `sentence` → `token` |
| `token` | `recursive` |

Tokenizer resolution tries `INGEST_CHUNK_TOKENIZER` (default `nomic-ai/nomic-embed-text-v1.5`), then `gpt2`, then `word`. On startup, rag-admin logs **`ingest chunking ready`** with the active tokenizer; a **`FALLBACK`** warning means chunk sizes may not match nomic-embed. Set `INGEST_CHUNK_SEMANTIC=false` to skip semantic selection even when `chonkie[semantic]` is installed.

HuggingFace tokenizers can raise a pyo3 `PanicException` (`BaseException`). The file worker catches that per file (marks failed / continues), and the Jobs status poll calls `IngestWorker.ensure_workers()` so a dead thread is respawned without restarting rag-admin.

The `token` strategy (scraped/unstructured text) strips cookie banners and nav fluff before chunking. Semantic chunks log a distribution summary; adjacent pieces below `INGEST_CHUNK_MIN_TOKENS` are merged before embed.

Optional Chonkie extras (after `pip install -r requirements-admin.txt`):

```bash
pip install 'chonkie[semantic]'   # semantic strategy (arXiv / dense PDFs)
pip install 'chonkie[code]'       # code strategy; otherwise falls back to recursive
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `INGEST_CHUNK_SIZE_TOKENS` | `512` | Target chunk size (nomic-embed sweet spot) |
| `INGEST_CHUNK_OVERLAP_TOKENS` | `64` | Overlap (~12.5%; use 50-100 for 512-token chunks) |
| `INGEST_CHUNK_TOKENIZER` | `nomic-ai/nomic-embed-text-v1.5` | Tokenizer aligned with embed model |
| `INGEST_CHUNK_SEMANTIC` | `true` | Enable semantic strategy when deps installed |
| `INGEST_CHUNK_SEMANTIC_MODEL` | `minishlab/potion-base-32M` | Local model for semantic boundary detection |
| `INGEST_CHUNK_MIN_TOKENS` | `100` | Merge adjacent undersized chunks before embed |

Bulk ZIM ingest uses `ingest/pipeline.py`: multiple embed batches run concurrently (`INGEST_EMBED_CONCURRENCY`) while Qdrant upserts stay in chunk order. Set `llama-server --parallel` on the embed endpoint to at least the same value (e.g. `16` on a dedicated nomic-embed GPU). Smaller `INGEST_BATCH_SIZE` (e.g. `32`) with higher concurrency often beats one huge batch per request.

Chunking defaults to **512 tokens** with **64-token overlap** so each chunk fits nomic-embed-text-v1.5's effective range without diluting the vector. The embedder still bisects batches on `exceed_context_size` responses.

For bulk ingest on a GPU host, serve embeddings from a `/v1/embeddings` endpoint (`EMBED_URL`, or comma-separated `INGEST_EMBED_URLS` for round-robin, for example a model router `embed-pool` selector). Set the embed server's `--parallel` / selector concurrency high enough for `INGEST_EMBED_CONCURRENCY`. The embedder fails over to alternate URLs on HTTP 404/5xx.

Payload fields written for proxy retrieval: `text`, `content`, `chunk`, `document`, `page_content` (proxy checks in that order).

### Jobs queue priority and sorting

The Jobs page (`/jobs`) lets operators reprioritise the queue and sort the file table:

- **Priority**: per-file `high` / `mid` / `low` (default `mid`) via the per-row select. Priority is always the primary queue order (`high` → `mid` → `low`). Promoting a pending file to `high` moves it to the top priority band and immediately yields lower-priority running work.
- **Sortable columns**: click a header to reorder the table. That sort is display-only. The live status poll does not change which file the worker claims next.
- **Switch to top of queue**: shown while something is running and files are pending. This writes the visible column sort as the claim order, aborts the current file(s), re-queues them, and makes workers claim from the top of that order. Chunk IDs are deterministic, so re-ingest overwrites rather than duplicates points. Priority (`high` → `mid` → `low`) still wins over the column sort.

Priority changes post to `POST /api/ingest/priority-form`. The added **size** column shows on-disk file size alongside chunk progress.

### Stall detection and endpoint outages

`ingest/stall.py` marks long-idle jobs using `INGEST_STALL_MINUTES` **only while embed and Qdrant are healthy**. If the embed model is down, ingest waits and keeps already-upserted chunks; Retry / Restart stalled resume from `chunks_embedded` instead of deleting Qdrant points and starting at zero. Use `python scripts/requeue_all_ingest.py` only when you intend to re-chunk.

When a file hits `EndpointUnavailable`, the worker re-queues it with chunks kept, then pauses about **1 second** (`_OUTAGE_BACKOFF_SEC` in `ingest/worker.py`) before the next claim. The wait is interruptible (`self._stop.wait`), so stop/shutdown still returns promptly. Without that pause the loop reclaimed the same file as fast as the CPU allowed, flooded SQLite with writes, and API readers saw `database is locked` (#45).

Every ingest SQLite connection also sets `PRAGMA busy_timeout = 5000` (`ingest/db.py`), so a competing writer waits up to 5 seconds instead of failing the admin Jobs/status poll immediately.

The Jobs page auto-refreshes while files are pending or running and shows embed rate (chunks/min). A waiting banner appears when an ingest endpoint is down.

### Tuning bulk ingest throughput

| Lever | Variable | Notes |
| --- | --- | --- |
| Parallel files | `INGEST_FILE_CONCURRENCY` | Default `max(1, min(4, embed URL count))`; hot-reloads when the worker is running |
| Parallel chunking | `INGEST_CHUNK_CONCURRENCY` | Default `min(4, cores / 2)`; concurrent chunk executions |
| Batch size | `INGEST_BATCH_SIZE` | Raise (e.g. `256`) when embed server supports large batches |
| Parallel embeds | `INGEST_EMBED_CONCURRENCY` | Default `4`; raise if embed server keeps up |
| GPU embed | llama-swap `embed-pool` or legacy `nomic-embed` | Prefer swap + `EMBED_ON_DEMAND=false`; see [Deployment](deployment.md) |
| Sparse rebuild | `INGEST_SPARSE_REINDEX=off` | Disable during bulk; reindex once at end |

The capacity planner sets all of these automatically from the host profile; manual overrides still work. Effective values appear read-only on the Dashboard and Jobs pages.

## Qdrant ownership

If you do not control the Qdrant collection schema, coordinate index params and payload fields with the collection owner. rag_proxy and ingest can upsert points but cannot change upstream schema.

## MemGraphRAG

MemGraphRAG builds a separate SQLite graph index from your Qdrant chunks (or text files). It is not part of the ingest worker. Run the offline build after content is in Qdrant.

Full operator guide: [MemGraphRAG](memgraphrag.md).

## Re-chunk after strategy or size change

After changing `INGEST_CHUNK_*` vars or upgrading chunking logic, re-index all tracked files:

```bash
python scripts/requeue_all_ingest.py
```

Loads `RAG_ADMIN_ENV_FILE` (default `/opt/ai/config/rag-admin.env`). For each on-disk file in admin SQLite, deletes existing Qdrant points for that source and resets chunk progress to `pending`. Run with `rag_admin` (ingest worker) active so the queue is processed; missing files on disk are skipped.

## Catalog weekly updates

Cron helper for subscription update checks:

```bash
python scripts/catalog_weekly_update.py
```

For Kiwix/DevDocs packages, auto-update keeps **only the newest dated ZIM** per
`package_key`. When a newer archive is downloaded, older siblings are removed from
disk and from all indexes (Qdrant, BM25, MemGraphRAG, ingest state). Running
"Check updates" (or the weekly cron) also retires orphans left from earlier
version bumps.

## MCP retrieval tools

`sidecars/mcp_rag/` exposes MCP tools for IDE and agent clients, separate from the HTTP proxy path. It runs on Python MCP SDK 2, which serves protocol `2026-07-28` (stateless requests) and 2025-era session clients from the same streamable HTTP endpoint:

| Tool | Role |
| --- | --- |
| `search_knowledge_base` | Curated KB read. Modes: `passages` (default; `hybrid` is an alias), `dense`, `sparse`, `facts` (MemGraphRAG). `min_score` gates the dense leg only. |
| `knowledge_base_status` | Qdrant / sparse / embed / MemGraph health |
| `memory_store` / `memory_recall` / `memory_forget` | Personal agent notes in `MCP_PERSONAL_STORE_PATH` (SQLite). **Not** Qdrant ingest. |

Use the same `EMBED_URL` / `QDRANT_URL` as the proxy (`embed-pool` typical; hybrid/rerank off until enabled). Keep `MCP_HOST=127.0.0.1`. See [`sidecars/mcp_rag/README.md`](../sidecars/mcp_rag/README.md).

## See also

- Proxy retrieval behaviour: [Architecture](architecture.md)
- Hybrid/sparse sidecar: [docker/README.md](../docker/README.md)
- Verify indexed content reaches chat: [Getting started: Verify the stack](getting-started.md#verify-the-stack)

## Linked from

<!-- backlinks:start -->
- [Admin Codemap](CODEMAPS/admin.md)
- [Codemaps](CODEMAPS/INDEX.md)
- [Configuration](configuration.md)
- [Deployment](deployment.md)
- [Getting started](getting-started.md)
- [Ingest Codemap](CODEMAPS/ingest.md)
- [MemGraphRAG operator guide](memgraphrag.md)
- [rag_proxy](../README.md)
- [rag_proxy docs](README.md)
- [Scripts](../scripts/README.md)
- [Troubleshooting](troubleshooting.md)
<!-- backlinks:end -->
