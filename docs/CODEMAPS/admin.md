[Docs home](../README.md) › [Codemaps](INDEX.md) › Admin codemap

# Admin Codemap

> **Type:** Reference · **Audience:** developers, agents · **Last reviewed:** 2026-11-30 · **Owner:** @kevyn

**Entry Points:** `python -m rag_admin`, `rag_admin/app.py` (`create_app`)

## Architecture

```text
Browser
   |
   v
rag_admin FastAPI (:ADMIN_PORT, default 8087)
   |
   +-- routes/dashboard, explorer, zim, ingest, settings
   +-- settings_store -> env_file.validate_env_values
   |                    -> RAG_ADMIN_ENV_FILE / RAG_PROXY_ENV_FILE
   +-- IngestWorker (background)
   +-- embed / sidecar lifecycle guards (Linux systemd)
```

## Key Modules

| Module | Purpose |
| --- | --- |
| `rag_admin/app.py` | App factory, lifespan (worker + guards) |
| `rag_admin/auth.py` | Session cookie HMAC + SQLite sessions; unauthenticated `/api/*` → JSON 401 (pages → `/login`) |
| `rag_admin/config.py` | Admin/ingest env defaults |
| `rag_admin/db.py` | Admin SQLite (queue, sessions, catalog) |
| `rag_admin/env_file.py` | Atomic `KEY=VALUE` read/write; rejects CR/LF/NUL in values |
| `rag_admin/settings_schema.py` | Settings field groups / defaults |
| `rag_admin/settings_store.py` | Persist settings to env files + SQLite |
| `rag_admin/settings_ui.py` | Settings form rendering helpers |
| `rag_admin/job_runner.py` | Background jobs (`memgraph_build`, `sidecar_migrate`); `reconcile_orphans` on startup |
| `rag_admin/routes/dashboard.py` | Dashboard / jobs views |
| `rag_admin/routes/explorer.py` | Catalog Content Explorer + subscriptions; default browse source `kiwix` (`DEFAULT_SOURCE`) |
| `rag_admin/catalog/providers.py` | Catalog source registry (`SOURCES`, `DEFAULT_SOURCE`) |
| `rag_admin/routes/zim.py` | ZIM / upload pages |
| `rag_admin/routes/ingest.py` | `/api/ingest/*` queue API |
| `rag_admin/routes/settings.py` | Settings HTML + save / status / restart / sidecar migrate / MemGraph build |

## UI templates

`dashboard`, `jobs`, `explorer`, `subscriptions`, `zim`, `upload`, `settings`, `login` under `rag_admin/templates/`.

## Data Flow

1. Operator configures via Settings UI (or env files).
2. `save_group` validates admin/proxy values (no CR/LF/NUL) before writing env files or SQLite; invalid saves flash an error and leave disk unchanged.
3. Ingest worker consumes queue rows from admin SQLite.
4. Proxy cognitive flags written to `RAG_PROXY_ENV_FILE` require proxy restart.
5. Some ingest keys hot-reload in the worker (batch size, pool URLs, `EMBED_MODEL`, pause, reindex modes).
6. Background jobs: **Migrate Qdrant → sidecars** (`scripts/migrate_qdrant_sidecars.py`) and MemGraph build; logs under `RAG_ADMIN_JOB_LOG_DIR`. On admin startup, `reconcile_orphans()` marks SQLite `running` rows whose process is gone as `failed` so Start/Stop work again after a restart.

## See also

- [ingest.md](ingest.md)
- [Ingest and admin](../ingest-and-admin.md)
- [Configuration](../configuration.md): admin/ingest env tables

## Linked from

<!-- backlinks:start -->
- [Codemaps](INDEX.md)
- [Ingest Codemap](ingest.md)
- [rag_proxy docs](../README.md)
<!-- backlinks:end -->
