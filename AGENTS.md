# rag_proxy: Agent Guide

Transparent RAG middleware: optional tiered cognitive pipeline, then forward to any OpenAI-compatible upstream (`LLAMA_SWAP_URL`). Default remains embed → Qdrant dense search → inject (fail-open).

## Commands

Overnight agents (autodev) read this first. Run these from the repo root.

- **Install:** `python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt -r requirements-dev.txt` (add `requirements-admin.txt` only for ZIM/PDF ingest work)
- **Test (the full suite, what autodev runs):** `python -m pytest -q`
- **One file or test:** `python -m pytest -q tests/test_env_file.py` or `python -m pytest -q tests -k <name>`
- **Typecheck:** none configured
- **Lint:** none configured
- **Docs lint:** `python3 <skills>/kevyn-docs-standard/scripts/docs_lint.py .` (`<skills>` is your lane's skills folder; the lint already skips dot folders). Must report 0 errors before you push. Repo words it should accept live in `.docs-lint-allow`.
- **Baseline on `main` (`1bcf459`):** about 515 passed, 14 skipped. `tests/test_listing_parser.py::test_parse_live_dotsrc_root` fails because it goes to the internet (#21), and `tests/test_memgraphrag_cache.py` is sometimes flaky (#22). Anything else failing is yours.

## No-go areas

- No network in unit tests. Fake HTTP at the client seam (httpx transports / monkeypatched clients).
- Don't edit real env files, `.env`, or anything under `/opt`; only `.env.example` gets new keys.
- Don't change the systemd units (`*.service`), `docker-compose.yml` published ports or `deploy/` unless the ticket names them.
- Don't touch `.agents/skills/`, `.cursor/`, the issue tracker, GitHub or the GitHub mirror.
- Fail-open stays: a cognitive or retrieval error must never break the upstream request.

## Documentation rule (mandatory)

Docs are part of done. Follow the `kevyn-docs-standard` skill.

1. Any change to behaviour, config, CLI, API, deploy steps or user-visible output updates the matching docs **in the same PR**.
2. Update `Last reviewed:` on every page you touch.
3. Add a CHANGELOG line under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md) when users or operators will notice.
4. New pages: add breadcrumbs, `See also`, a `Linked from` block, and list them in [docs/README.md](docs/README.md).
5. Run the docs lint (see **Commands**) with `--fix-backlinks` and fix every error before pushing.
6. If no docs change is needed, say "no docs impact" and why in the PR description.

## Engineering principles

All work follows `.cursor/rules/engineering-principles.mdc` (Rules 1–8).

## Repository map

| Path | Purpose |
| --- | --- |
| `rag_proxy.py` | Shim entrypoint + backward-compat exports |
| `rag_proxy/app.py` | FastAPI proxy route |
| `rag_proxy/orchestrator.py` | Pipeline runner (budget-aware stage loop) |
| `rag_proxy/pipeline_stages.py` | Declarative stage registry (`build_pipeline_stages()`) |
| `rag_proxy/retrieval_policy.py` | Tier0 bypass + gating policy |
| `rag_proxy/context.py` | `RequestContext`, pipeline enums |
| `rag_proxy/observability.py` | Trace IDs, pipeline summaries, `GET /metrics` |
| `rag_proxy/legacy_rag.py` | Embed, Qdrant, extract, inject |
| `rag_proxy/clients/` | Embed/Qdrant/sparse/TurboVec retrieval helpers (async + sync) |
| `rag_proxy/capture.py` / `capture_writer.py` | Optional transcript JSONL + RAG corpus promotion |
| `rag_proxy/config.py` | Settings / feature flags |
| `rag_proxy/upstream_client.py` | Shared upstream httpx pool, `relay_upstream`, stream janitor |
| `rag_proxy/stages/` | Tier 0–3 stage implementations |
| `rag_proxy/memgraphrag/` | MemGraphRAG: three-layer memory (schema/fact/passage) + PPR retrieval |
| `rag_proxy/memgraphrag/memory.py` | `ThreeLayerMemory`: SQLite-backed three-layer memory with inter-layer indices |
| `rag_proxy/memgraphrag/retrieval.py` | `MemGraphRetriever`: fact scoring → rerank → PPR graph walk → passage retrieval |
| `rag_proxy/stages/tier3_memgraphrag.py` | MemGraphRAG pipeline stage (after graph, before tools) |
| `scripts/build_memgraphrag_index.py` | Offline indexing: chunk → entity/rel extraction → ontology filter → memory build |
| `tests/` | Offline pytest |
| `sidecars/` | Rerank, BM25 sparse, TurboVec dense HTTP sidecars (Docker `cognitive` / `turbovec` profiles) |
| `sidecars/mcp_rag/` | MCP tools: KB search (+ MemGraph `facts` mode) and personal `memory_*` store (Python MCP SDK 2; requires Python >= 3.10) |
| `sidecars/turbovec/` | TurboQuant dense ANN sidecar (`TURBOVEC_URL`, `DENSE_BACKEND=turbovec`) |
| `rag_admin/` | Content Explorer UI, catalog subscriptions, ingest queue |
| `rag_admin/settings_schema.py` | Settings UI field groups and defaults |
| `rag_admin/settings_store.py` | Persist Settings to env files + admin SQLite |
| `ingest/worker.py` | Ingest queue worker (`IngestWorker`) |
| `ingest/endpoint_health.py` | Embed + Qdrant probes; ingest waits instead of wiping chunks |
| `docker/` | Compose: default `rag-proxy` only; profiles `qdrant`, `cognitive`, `llama-swap` (see `docker/README.md`) |
| `ingest/` | ZIM/PDF/text ingest worker (Qdrant + sparse reindex) |
| `ingest/chunking_strategy.py` | Per-document Chonkie strategy selection (recursive, sentence, semantic, token, code) |
| `ingest/chunking.py` | Chonkie chunk execution, env-backed chunk config (`INGEST_CHUNK_*`), tokenizer resolution |
| `scripts/catalog_weekly_update.py` | Cron helper for subscription update checks |
| `scripts/requeue_all_ingest.py` | Re-queue all ingest files after chunk strategy/size change |
| `rag_proxy/chunk_text.py` | Shared Qdrant payload text extraction (dense + sparse) |
| `.env.example` | Env template |
| `docs/COGNITIVE_RAG_PLAN.md` | Operator architecture reference |

## Agent skills

Matt Pocock's engineering and productivity skills are vendored in `.agents/skills/` (pinned upstream commit and licence in `.agents/skills/README.md`). Start with `/ask-matt` if you're not sure which one fits. Typical flow: `/grill-with-docs` to align, `/to-spec` to publish a spec, `/to-tickets` to slice it, `/implement` or `/tdd` to build, `/code-review` before the PR.

### Issue tracker

Gitea issues on `default/rag-proxy` at git.kevynwatkins.com, through the `/api/v1` REST API (no sub-issues; parents use a checklist plus issue dependencies). The old GitHub issues were copied over on 22 Oct 2026. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`) plus `prd`, `review-finding`, `severity:*` and `priority:*`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Running and testing

```bash
# Linux / macOS
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt   # add requirements-admin.txt for rag_admin/ingest work
pytest tests/ -q

# Run the proxy (reads env; source .env first)
set -a; . ./.env; set +a
python rag_proxy.py           # listens on PROXY_HOST:PROXY_PORT (default 0.0.0.0:8088)
python -m rag_admin           # admin UI, needs ADMIN_PASSWORD / ADMIN_SESSION_SECRET
```

Windows: `.\scripts\run-tests.ps1` (see Learned Workspace Facts).

Known state: see **Commands** above. CI runs the offline suite on every push and PR (`.gitea/workflows/ci.yaml`, #7); the two known-red nodes (the internet-dependent listing parser test and the sometimes-flaky memgraphrag cache file) are deselected there.

## Issue workflow

- **Spec:** the PRD lives as a Gitea issue labelled `prd` (currently #6), not as a file. Implementation tickets carry `Parent: #6` and the PRD depends on them.
- **Tickets:** vertical slices with `## What to build`, `## Acceptance criteria` and `## Blocked by`. Pick from `ready-for-agent`, lowest `priority:p*` first, nothing with an open blocker.
- **Review findings:** labelled `review-finding` + `severity:*`, grouped under a tracking issue (currently #12). Each has file/line permalinks and a suggested fix; confirm the finding still holds before fixing it.
- **Branches and PRs:** one ticket per branch, PR on Gitea into `main` with `Closes #<n>`. Never push to `main`. Run `/code-review` against `main` before opening the PR.
- **Gitea vs GitHub:** Gitea is the primary remote and the only place to branch from or open PRs; GitHub is a mirror (#11).

## Skills (project)

| Skill | Use when |
| --- | --- |
| `rag-proxy-change` | RAG logic, paths, injection, env config |
| `rag-proxy-test` | Tests |
| `rag-proxy-debug` | Missing/wrong RAG context |
| `rag-proxy-deploy` | systemd, `.env`, homelab |

These live in `.cursor/skills/`. The vendored Matt Pocock skills are in `.agents/skills/` (see **Agent skills** above).

## Skills (user level, in your home folder)

| Skill | Use when |
| --- | --- |
| `bencium-controlled-ux-designer` | rag_admin UI/UX, layout, tokens, accessibility (systematic, ask-first) |
| `bencium-innovative-ux-designer` | Bold/creative rag_admin surfaces, campaigns, distinctive pages |
| `bencium-impact-designer` | High-impact production UI with strong aesthetic direction |

Stack profiles for all `C:\Cursor IDE\*` projects: `WORKSPACE-STACKS.md` inside each bencium skill directory.

## Upstream pool (`UPSTREAM_*`)

Shared `httpx.AsyncClient` started in app lifespan (`startup_upstream_client` / `shutdown_upstream_client`). Tune via `.env.example`:

- `UPSTREAM_MAX_CONNECTIONS`: pool size cap
- `UPSTREAM_MAX_KEEPALIVE` / `UPSTREAM_KEEPALIVE_EXPIRY_SEC`: upstream keepalive (0 = close after one-shot polls). Sidecar pools use `SIDECAR_MAX_KEEPALIVE` (default 20)
- `UPSTREAM_IDLE_SWEEP_SEC`: janitor interval for abandoned streams
- `UPSTREAM_STREAM_ABANDON_SEC`: after the first SSE byte, close when nothing is relayed for this long (not total stream age)
- `UPSTREAM_FIRST_BYTE_SEC`: before the first byte, wait this long (default: `UPSTREAM_TIMEOUT_SEC`) so a cold model load is not reaped

`close_upstream_response` closes the Response only; `relay_upstream` handles streaming relay and registration for the janitor.

## Default success criteria

- `pytest tests/ -q` passes; no network in unit tests.
- Fail-open: cognitive errors never break upstream request.
- New env vars in `.env.example` plus the module that reads them (`rag_proxy/config.py`, `rag_admin/config.py`, `ingest/chunking.py`, or sidecar `app.py` as appropriate).

## User-facing docs

Operator guides: **docs/README.md** (index). Entry point: **README.md** (quick start + links).

| Topic | Doc |
| --- | --- |
| Install, verify, legacy RAG | `docs/getting-started.md` |
| Env vars | `docs/configuration.md` |
| Architecture | `docs/architecture.md` |
| Cognitive rollout (summary) | `docs/cognitive-pipeline.md` |
| Cognitive rollout (detail) | `docs/COGNITIVE_RAG_PLAN.md` |
| Clients and headers | `docs/headers-and-clients.md` |
| Traces and metrics | `docs/observability.md` |
| Performance / tuning | `docs/performance.md` |
| systemd / Docker | `docs/deployment.md` |
| Troubleshooting | `docs/troubleshooting.md` |
| Admin UI and ingest | `docs/ingest-and-admin.md` |
| MemGraphRAG | `docs/memgraphrag.md` |
| Codemaps (module map) | `docs/CODEMAPS/INDEX.md` |
| Release notes | `CHANGELOG.md` |

## Cognitive pipeline

- Master switch: `ENABLE_COGNITIVE_PIPELINE` (default **false** = legacy).
- Stage order (from `pipeline_stages.py`): tier0 → intent → gating → routing → rewrite → retrieve → rerank → graph → memgraphrag → tools → memory → context.
- Per-stage skip: orchestrator skips a stage when remaining budget `< min_budget_ms` (from `STAGE_BUDGET_*` and related timeouts).
- Subsystems: `ENABLE_TIER0_HEURISTICS`, `ENABLE_RETRIEVAL_GATING`, `ENABLE_INTENT_ROUTER`, `ENABLE_HYBRID_RETRIEVAL`, `ENABLE_RERANKER`, `ENABLE_GRAPH_LOOKUP`, `ENABLE_MEMGRAPHRAG`, `ENABLE_TOOLS`, `ENABLE_ROLLING_MEMORY`, etc. Full matrix: `docs/COGNITIVE_RAG_PLAN.md`.
- Hybrid: dense Qdrant + optional `SPARSE_INDEX_URL` sidecar, RRF merge when `ENABLE_HYBRID_RETRIEVAL=true`.
- Reranker: HTTP sidecar at `RERANKER_URL`, not in-process.
- Observability: `ENABLE_REQUEST_TRACE`, `ENABLE_JSON_LOGS`, `ENABLE_METRICS` (`GET /metrics` on proxy port, not a separate listener).

## Learned User Preferences

- Windows PowerShell: chain shell commands with `;`, not `&&` (bash-style chaining fails).
- Prefer commits in vertical slices and PRs in small logical batches for review.

## Learned Workspace Facts

- Git remotes: `origin` (Gitea primary) `https://git.kevynwatkins.com/kevyn/rag-proxy.git`; `github` (secondary) `https://github.com/AtticusG3/rag-proxy.git`
- `gh` CLI works for GitHub (`AtticusG3/rag-proxy`); Gitea `origin` pull requests use the Gitea web UI, not `gh`
- Default ports (all overridable in `.env`): proxy `8088`, llama-swap chat `8080`; embeddings are `EMBED_URL` (Qwen `embed-pool` / OpenAI-compatible API), not a nomic-embed sidecar and not served on the proxy port
- `rag_admin` and ingest are optional and separate from the proxy. They run on any host with reachable Qdrant/embed URLs
- Docker: `docker compose up` starts **rag-proxy** only; set remote `LLAMA_SWAP_URL` / `EMBED_URL` / `QDRANT_URL` in `docker/.env`. Compose has no embed container and no default `depends_on` on the model router
- Example systemd units: `rag-proxy.service` and an optional legacy GPU embed unit. Edit paths before install; missing venv causes systemd 203/EXEC
- Shell sessions do not auto-load `.env`; source explicitly (`set -a; . ./.env; set +a`) before smoke scripts
- Production tuning reference: `SIMILARITY_THRESHOLD=0.65`, `TOP_K=5`, `EMBED_MAX_CHARS=2000`
- The production sparse sidecar (`:18096`) is populated: 2.11M docs. Snapshot at `/var/lib/rag_proxy/sparse` (~5.1G: CSC + jsonl). After mmap load, RSS is ~0.75G (was 17.0G heap / 24.9G rebuild peak). Restart answers `/health` immediately (`status=starting` until the snapshot is mapped) and skips the Qdrant scroll. First boot or `POST /reindex` still rebuilds from Qdrant and peaks near the old heap size. TurboVec (`:18097`, 2.1M vectors, ~8G RSS) already snapshots `.tvim` but `IdMapIndex.load` copies the index into RAM, because the library has no mmap view.
- Proxy has no in-process settings API (change `.env` / systemd and restart). `rag_admin` Settings UI writes env files (`GET /settings`, `POST /settings/save/{group}`, `GET /api/settings/status`). Per-request `x-rag-mode` / `x-no-cache` / `x-conversation-id` headers; `GET /metrics` is Prometheus counters only
- Run offline tests from repo root with `.\scripts\run-tests.ps1` (uses `.venv\Scripts\python.exe` when present)
