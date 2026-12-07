[Docs home](../README.md) › [Codemaps](INDEX.md) › Sidecars codemap

# Sidecars Codemap

> **Type:** Reference · **Audience:** developers, agents · **Last reviewed:** 2026-12-07 · **Owner:** @kevyn

**Entry Points:** each `sidecars/*/app.py` (Docker `--profile cognitive` or systemd units; MCP standalone)

## Architecture

```text
rag_proxy / ingest / MCP
        |
        +-- RERANKER_URL ---------> sidecars/rerank   (:8095)
        +-- SPARSE_INDEX_URL -----> sidecars/sparse   (:8096)
        +-- TURBOVEC_URL ---------> sidecars/turbovec (:8097)
        +-- MCP HTTP/stdio -------> sidecars/mcp_rag  (:9001)
```

## Key Modules

| Service | Path | Purpose | Typical port |
| --- | --- | --- | --- |
| Rerank | `sidecars/rerank/` | Cross-encoder reorder | `8095` |
| Sparse BM25 | `sidecars/sparse/` | Sparse index + search; NVMe mmap snapshot, Qdrant scroll rebuild; failed syncs use capped exponential backoff | `8096` |
| TurboVec | `sidecars/turbovec/` | TurboQuant dense ANN (`/search`, `/add`, `/reindex`, `/save`); staged rebuild journals live writes then replays on commit | `8097` |
| MCP RAG | `sidecars/mcp_rag/` | MCP tools: KB search modes + personal `memory_*` (SDK 2; 2026-07-28 and 2025 clients) | `9001` |

Each HTTP sidecar follows `app.py` + `core.py` (+ `Dockerfile` / `requirements.txt`).

**Mutating-route auth:** when `SIDECAR_TOKEN` is set, rerank `/rerank`, sparse `/reindex`, and TurboVec `/add` `/remove` `/reindex` `/save` require `X-Internal-Token` (`require_sidecar_token` in each `app.py`). Clients build that header via `rag_proxy/sidecar_auth.sidecar_auth_headers` (proxy, ingest, migrate script, MCP retrieve). Unset = no check. Read-only `/health` and `/search` never require it. See [Deployment: Sidecars](../deployment.md#sidecars).

## MCP tools (`sidecars/mcp_rag/`)

| Tool | Role |
| --- | --- |
| `search_knowledge_base` | Modes: `passages` (`hybrid` alias), `dense`, `sparse`, `facts` |
| `knowledge_base_status` | Health of Qdrant / sparse / embed / MemGraph |
| `memory_store` / `memory_recall` / `memory_forget` | Personal SQLite notes (not KB ingest) |

See [`sidecars/mcp_rag/README.md`](../../sidecars/mcp_rag/README.md).

## Data Flow

- Proxy retrieve/rerank stages call sidecars over HTTP; failures fail-open.
- Ingest dual-writes TurboVec when `TURBOVEC_URL` is set; sparse/TurboVec reindex modes are operator-controlled (`each` is recovery-only at corpus scale).
- Admin **Migrate Qdrant → sidecars** (or `scripts/migrate_qdrant_sidecars.py`) rebuilds TurboVec/BM25 from Qdrant when counts disagree; skips synced sidecars.
- Admin can start/stop sidecars on demand (Linux + systemd) around ingest work.

## See also

- [proxy.md](proxy.md)
- [Configuration: Sidecar services](../configuration.md#sidecar-services-optional)
- [Configuration: TurboVec rollout](../configuration.md#turbovec-rollout-cut-qdrant-ram)
- [docker/README.md](../../docker/README.md)

## Linked from

<!-- backlinks:start -->
- [Codemaps](INDEX.md)
- [Proxy Codemap](proxy.md)
- [rag_proxy docs](../README.md)
<!-- backlinks:end -->
