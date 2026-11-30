[Docs home](README.md) › Troubleshooting

# Troubleshooting

> **Type:** How-to · **Audience:** operators · **Last reviewed:** 2026-11-30 · **Owner:** @kevyn

Common symptoms when operating rag_proxy. Start with [Getting started: Verify the stack](getting-started.md#verify-the-stack) if you have not already.

```mermaid
flowchart TD
  START["Chat returns 200 but\ncontext feels wrong?"] --> EMBED{"Embed server\nresponds?"}
  EMBED -->|no| FIXE["Fix EMBED_URL / Qwen embeddings API"]
  EMBED -->|yes| QD{"Qdrant collection\nhas points?"}
  QD -->|no| FIXQ["Index content via ingest\nor fix QDRANT_COLLECTION"]
  QD -->|yes| TH{"DEBUG log shows\nRAG: no chunks?"}
  TH -->|yes| LOW["Lower SIMILARITY_THRESHOLD\nor rephrase query"]
  TH -->|no| GATE{"Cognitive mode +\nretrieval=skip in trace?"}
  GATE -->|yes| FORCE["Try X-RAG-Mode: force\nor tune gating flags"]
  GATE -->|no| LOGS["Raise LOG_LEVEL=DEBUG\nread WARNING lines"]
```

## Chat works but no knowledge-base context

| Check | Action |
| --- | --- |
| Threshold too high | `LOG_LEVEL=DEBUG`; look for `RAG: no chunks (retrieval=...)`, then lower `SIMILARITY_THRESHOLD` (e.g. `0.55`) |
| Empty collection | `curl "$QDRANT_URL/collections/$QDRANT_COLLECTION"` and confirm points exist for the topic |
| Wrong collection | Verify `QDRANT_COLLECTION` matches indexed data |
| Gating skipped retrieval | Cognitive mode: `ENABLE_REQUEST_TRACE=true`; look for `retrieval=skip`, then try `X-RAG-Mode: force` |
| Query mismatch | Rephrase; embed uses last **user** message only |
| TurboVec hits with empty text | Proxy folds Qdrant dashed UUIDs onto bare MD5 hex before payload merge (`canonical_point_id`). On older builds without that fold, dense ids and Qdrant payloads miss. Upgrade, or confirm ingest dual-write and TurboVec `*.ids.sqlite` match the collection |
| TurboVec/BM25 counts lag Qdrant after bulk load | Dual-write missed older points, or collection was wiped without sidecar reindex | Settings **Migrate Qdrant → sidecars** (or `scripts/migrate_qdrant_sidecars.py`); already-synced sidecars skip. Then flip `DENSE_BACKEND=turbovec` only if TurboVec is primary |
| Ingest queue crawls after every file | `INGEST_TURBOVEC_REINDEX=each` full-scrolls Qdrant per file | Set `idle` or `off`; use Migrate / `POST /reindex` for recovery |
| Reindex running while ingest continues | Expected | TurboVec journals live `/add`/`/remove` during staged rebuild and replays before swap. No need to pause solely for reindex |
| Embed 500 / context overflow on long queries | Query embed shrinks to 1200 chars and retries without probing llama-swap `/running`. Lower `EMBED_MAX_CHARS` if the embed model context is smaller than your default |

## Never injects / RAG silent

| Check | Action |
| --- | --- |
| Placeholder URL | Startup warning `QDRANT_URL still has placeholder`. Fix `.env` |
| Embed down | `curl -X POST "$EMBED_URL/v1/embeddings" ...`. See the smoke test in getting started |
| Qdrant unreachable | `curl "$QDRANT_URL/collections/..."` from proxy host |
| Fail-open masking errors | Chat still returns 200. Read WARNING lines in logs |

## Only some messages get RAG

Open WebUI "follow-up" / `### Task:` prompts may be skipped by design. Send a normal user question or use `X-RAG-Mode: force` for testing.

## Streaming broken or truncated

Usually an upstream or model issue. Test the same `stream: true` request against `LLAMA_SWAP_URL` directly. The proxy relays SSE as-is. It also streams ndjson and any chunked body with no `Content-Length` instead of buffering it; those non-SSE streams are not idle-reaped.

After the first SSE byte, upstream streams are closed after `UPSTREAM_STREAM_ABANDON_SEC` with no relayed bytes. Increase it if clients pause consumption for long periods. Before the first byte the wait is `UPSTREAM_FIRST_BYTE_SEC` (default: `UPSTREAM_TIMEOUT_SEC`) so a cold model load is not cut off.

Client cancel during a buffered (non-SSE) upstream read raises `CancelledError` (`BaseException`). Builds that close the upstream response in that path avoid leaking sockets into the shared pool; if `UPSTREAM_MAX_CONNECTIONS` appears exhausted after many aborted polls, confirm you are on that fix (`rag_proxy/app.py`).

## Browser UI shows `ERR_CONTENT_DECODING_FAILED`

The proxy strips `content-encoding` on relayed upstream responses because httpx already decoded the body. If you see this error on llama-server / Open WebUI assets served through the proxy, confirm you are on a build that includes that strip (`rag_proxy/app.py`). Do not re-add `content-encoding` to passthrough headers.

## Cognitive mode feels random

| Check | Action |
| --- | --- |
| Traces off | Set `ENABLE_REQUEST_TRACE=true`, `LOG_LEVEL=INFO` |
| Gating too aggressive | `GATING_LOG_ONLY=true`; inspect `gating_would_skip` in JSON logs |
| Intent threshold | Lower `INTENT_CONFIDENCE_THRESHOLD` or disable `ENABLE_INTENT_ROUTER` temporarily |
| Budget skips stages | Compare total `latency_ms` to `COGNITIVE_LATENCY_BUDGET_MS`; raise global budget or lower `STAGE_BUDGET_*` floors. For hung stages, raise `STAGE_TIMEOUT_*` / `STAGE_EXEC_TIMEOUT_MS` |

See [COGNITIVE_RAG_PLAN.md: Failure modes](COGNITIVE_RAG_PLAN.md#failure-modes).

## MemGraphRAG index looks stale

| Check | Action |
| --- | --- |
| Rebuilt index, old passages | Proxy caches `MemoryIndex` keyed on the SQLite file's mtime, size and inode. Restart `rag-proxy` after rebuild |
| Same file path, in-place edit | Touch or re-save the DB so mtime advances; or restart workers |
| Multi-worker deploy | Each process has its own cache; all pick up changes after mtime change or restart |

See [MemGraphRAG: Runtime index cache](memgraphrag.md#runtime-index-cache).

## Request succeeds when RAG fails

**Expected**: fail-open by design. RAG errors must not break upstream chat. Fix the underlying embed/Qdrant issue; do not expect HTTP 5xx from RAG alone.

## Chat returns 502 or 504

The upstream chat API (`LLAMA_SWAP_URL`) is down, refused the connection or did not answer in time. RAG has nothing to do with it.

| Status | Body | Cause | Fix |
| --- | --- | --- | --- |
| `502` | `{"error": {"message": "upstream unreachable"}}` | Connection refused, reset or closed before headers | Check the upstream is running and `LLAMA_SWAP_URL` is right from the proxy host |
| `504` | `{"error": {"message": "upstream timeout"}}` | No response headers within `UPSTREAM_TIMEOUT_SEC` | Check for a stuck or slow model load; raise `UPSTREAM_TIMEOUT_SEC` if cold loads are slow |

The proxy logs a WARNING line `upstream unreachable: <url>` or `upstream timeout: <url>` for each one.

## systemd / startup

| Symptom | Fix |
| --- | --- |
| `status=203/EXEC` | Missing `.venv` at `ExecStart` path |
| `Address already in use` | Change `PROXY_PORT` or stop conflicting service |
| Env not applied | Confirm `EnvironmentFile=` path; restart after edits |

## Metrics 404

Set `ENABLE_METRICS=true`. Hit `http://<proxy_host>:<PROXY_PORT>/metrics`. It is not a separate port.

## No trace logs

`ENABLE_REQUEST_TRACE=true` and `LOG_LEVEL=INFO`. Pipeline summaries use `trace=` in both legacy and cognitive modes; injected chunks also log `RAG: injected ...` at INFO.

## Docker / sidecars

Default `docker compose up` runs **rag-proxy only**. Chat, embeddings, and Qdrant must be reachable from the container via `docker/.env` (`LLAMA_SWAP_URL`, `EMBED_URL`, `QDRANT_URL`), not `127.0.0.1`, unless the service shares the container network namespace.

| Symptom | Action |
| --- | --- |
| Proxy up, embed/Qdrant fail from container | Use LAN/Tailscale hostnames in `docker/.env`, not host loopback |
| Expected llama-swap not running | Bundled GPU router needs `docker compose --profile llama-swap`; otherwise point URLs at an external swap host |
| Hybrid no sparse hits | `SPARSE_INDEX_URL` set; sparse sidecar healthy (`:18096/health`); reindex after Qdrant changes |
| Sparse index empty (`docs: 0`, `last_sync: 0.0` in `/api/settings/status`) | If `SPARSE_INDEX_PATH` has a snapshot, restart loads it via mmap (seconds). Otherwise the sidecar rebuilds from Qdrant; `/health` answers with `status=starting` until docs load. `POST /reindex` forces a Qdrant rebuild and rewrites the snapshot |
| Sparse sync keeps failing while Qdrant boots | Expected: backoff from `SPARSE_INITIAL_RETRY_SEC` (5s) up to `SPARSE_RETRY_MAX_SEC` (300s), then normal `SPARSE_REFRESH_SEC` after success. Check Qdrant URL/collection in the sidecar unit env |
| Lexical-only junk crowding hybrid results | Keep `SPARSE_RESERVE_FRACTION=0` (default). Raise only if you intentionally want reserved sparse-only slots |
| Rerank stalls | Increase `RERANK_STAGE_TIMEOUT_MS` or `ENABLE_RERANKER=false` |
| First rerank start slow | Downloads `BAAI/bge-reranker-base` (~400MB) |

[docker/README.md](../docker/README.md)

## Tools path leaks

Narrow `TOOL_ALLOWED_ROOTS` to comma-separated absolute paths. Never set to `/` in production.

## Quick diagnostic commands

```bash
# Passthrough
curl -s "http://127.0.0.1:8088/v1/models"

# Force RAG on a short query
curl -s -X POST "http://127.0.0.1:8088/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "X-RAG-Mode: force" \
  -d '{"model":"your-model","messages":[{"role":"user","content":"test"}],"stream":false}'

# Follow logs
journalctl -u rag-proxy -f | grep -E 'RAG:|trace=|WARNING'
```

## Per-request overrides

| Goal | Header |
| --- | --- |
| Always retrieve | `X-RAG-Mode: force` |
| Skip RAG once | `X-RAG-Mode: off` |
| Bypass embed cache | `X-No-Cache: true` |

[Headers and clients](headers-and-clients.md)

## Settings save fails with flash error (rag-admin)

| Symptom | Check | Action |
| --- | --- | --- |
| Flash: `<KEY> must not contain CR, LF, or NUL` | Value pasted into Settings includes a line break or null byte | Re-enter a single-line value and save again. Env files and SQLite are left unchanged on rejection (`validate_env_values` in `rag_admin/env_file.py`) |
| Save appears to succeed but proxy unchanged | Saved a proxy/cognitive tab without restart | Restart rag-proxy (or **Restart proxy** when `RAG_PROXY_RESTART_CMD` is set) |
| Migrate / MemGraph **Start** disabled with no live process | Admin restarted while SQLite still had `status=running` | Current builds call `reconcile_orphans()` on startup and mark dead rows `failed`; restart rag-admin or clear the stuck row, then Start again |
| PDF ingest: password-protected / AES errors | Owner-encrypted "empty password" PDF, or missing `cryptography` | Install admin deps (`requirements-admin.txt` includes `cryptography` for pypdf AES). True user passwords cannot be opened. Remove protection or skip the file |

## Ingest slow or stuck (rag-admin)

| Symptom | Check | Action |
| --- | --- | --- |
| `status=203/EXEC` on rag-proxy/rag-admin | `ExecStart` python path or `WorkingDirectory` wrong | Run `bash scripts/install-systemd-units.sh` from repo root; verify `ls -l /opt/ai/venv/bin/python` or `$REPO/.venv/bin/python` |
| Chunks not increasing | Open **Jobs** (live refresh) | If the page says it is waiting for embed/Qdrant, fix that endpoint and ingest will resume from the last chunk. If the file is `stalled` while endpoints are healthy, click Restart (this keeps existing chunks). |
| Jobs / status returns `database is locked` while embed is down | Worker was spinning on `EndpointUnavailable` and starving SQLite readers | Current builds pause ~1 s before retry after an outage and set `PRAGMA busy_timeout = 5000` on ingest connections. Fix the embed/Qdrant endpoint; upgrade if you are on a build before #45 |
| Unauthenticated `/api/*` call returns `500` | Old auth middleware raised inside middleware | Current builds return JSON `401` `{"detail": "Not authenticated"}`. Log in (or send the session cookie); do not treat this as an ingest crash (#19) |
| Content Explorer root shows folders but no ZIM files | Browse is on `dotsrc` (or an old bookmark with `?source=dotsrc`) | Open `/explorer` with no `source=` (defaults to `kiwix`), or switch to the Kiwix (official) tab. The dotsrc root is category folders only (#55); deep paths and existing subscriptions still work |
| Queue idle forever after a crash | Admin logs for `ingest file worker thread(s) missing` or a HuggingFace `PanicException` | HF tokenizers can raise a pyo3 `PanicException` (`BaseException`). Current builds catch it per file and `GET /api/ingest/status` (Jobs live refresh) calls `ensure_workers()` to respawn dead threads. Open Jobs or hit status once; no service restart needed |
| Very slow embed | Dashboard tuning panel | Raise `INGEST_EMBED_CONCURRENCY` and `INGEST_BATCH_SIZE`; use GPU embed for bulk |
| Wrong embed host | `EMBED_URL` on admin host | Admin defaults differ from the proxy if unset. Set it explicitly (the `embed-pool` API, not the legacy `:8089` embed unit) |
| Remote Qdrant latency | Upsert RTT to `QDRANT_URL` | Run admin near Qdrant or accept slower upserts |
| End-of-run delay | `INGEST_SPARSE_REINDEX=idle` | Full BM25 rebuild when the queue drains. Set `off` during bulk |
| Slow `systemctl stop rag-admin` | Shutdown used to run BM25 flush (up to 5 min) | Fixed in recent builds: shutdown skips flush; use **Rebuild BM25 now** if needed |
| Pause seems ineffective | Pause only blocked new files; in-flight ZIM kept embedding | Pause now aborts at batch boundaries and re-queues the current file |
| Nomic still on GPU after pause | `EMBED_ON_DEMAND=false` or idle timer not elapsed | Default: units unload after `EMBED_IDLE_PAUSED_SEC` (30s) when paused; set `EMBED_IDLE_PAUSED_SEC=5` for faster VRAM free |
| First RAG query slow after idle | Cold-start on embed host (nomic on-demand or llama-swap model load) | Expected when embed was unloaded; set `EMBED_ON_DEMAND=false` with llama-swap or use `EMBED_QUERY_ALWAYS_ON` for legacy nomic |
| `systemctl stop` hangs on proxy | Uvicorn waited forever for open SSE streams | Set `PROXY_GRACEFUL_SHUTDOWN_SEC=15` (default); unit `TimeoutStopSec=30` |
| Upload not ingesting | Jobs page status | Uploads queue automatically; use **Scan** only for files copied outside Admin |

```bash
# Ingest API status (same data as Jobs live view)
curl -s -b "rag_admin_session=..." "http://127.0.0.1:8087/api/ingest/status" | head
```

See [Ingest and admin](ingest-and-admin.md).

## See also

- [Observability](observability.md): log lines, trace fields and metrics to check first.
- [Getting started: Verify the stack](getting-started.md#verify-the-stack): the smoke checks, one hop at a time.
- [Deployment](deployment.md): systemd and Docker set-up these fixes refer to.

## Linked from

<!-- backlinks:start -->
- [Architecture](architecture.md)
- [Cognitive RAG Proxy: Operator Reference](COGNITIVE_RAG_PLAN.md)
- [Deployment](deployment.md)
- [Headers and clients](headers-and-clients.md)
- [Observability](observability.md)
- [rag_proxy](../README.md)
- [rag_proxy docs](README.md)
<!-- backlinks:end -->
