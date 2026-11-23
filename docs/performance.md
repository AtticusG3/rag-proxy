[Docs home](README.md) › Performance tuning

# Performance tuning

> **Type:** How-to · **Audience:** operators · **Last reviewed:** 2026-11-22 · **Owner:** @kevyn

Operator guide for latency, memory, and observability trade-offs. Complements [Configuration](configuration.md) and [Observability](observability.md).

## Measure first

1. Set `ENABLE_METRICS=true` and scrape `GET /metrics` (protect with `PROXY_INTERNAL_TOKEN` when set).
2. Enable `ENABLE_REQUEST_TRACE=true` (default) and grep `latency_ms` per stage.
3. Use `GET /debug` (same auth as metrics) for a live snapshot of pools, cache, and feature flags.

Histograms exported when metrics are on:

| Metric | Use |
| --- | --- |
| `rag_stage_latency_seconds{stage}` | Which cognitive stage dominates |
| `rag_augment_duration_seconds` | Total RAG path before upstream |
| `proxy_request_duration_seconds` | End-to-end handler (streaming completes when the stream ends) |
| `rag_embed_cache_hits_total` / `misses_total` | Embed cache effectiveness |

## Legacy vs cognitive

| Mode | Typical cost | When to use |
| --- | --- | --- |
| Legacy (`ENABLE_COGNITIVE_PIPELINE=false`) | Embed + Qdrant + inject | Default homelab; lowest overhead |
| Full cognitive | +intent, gating, rerank, graph, memgraphrag, tools | Higher quality routing; tune `COGNITIVE_LATENCY_BUDGET_MS` |

`COGNITIVE_LATENCY_BUDGET_MS` (default `800`) skips stages that need more remaining budget than their `STAGE_BUDGET_*` minimum. Expensive stages drop first when time runs out.

## Feature flag latency impact

Approximate relative cost (depends on hardware and corpus size):

| Flag | Extra work | Notes |
| --- | --- | --- |
| `ENABLE_HYBRID_RETRIEVAL` | +sparse HTTP call (parallel with dense) | Better recall; needs `SPARSE_INDEX_URL` sidecar. Set sidecar `SPARSE_INDEX_PATH` so BM25 mmaps from NVMe instead of holding the corpus in RAM. Keep `SPARSE_RESERVE_FRACTION=0` unless you want reserved sparse-only slots |
| `DENSE_BACKEND=turbovec` | Dense ANN via TurboVec; Qdrant payload fetch | Cuts Qdrant RAM; retune `SIMILARITY_THRESHOLD` (see [TurboVec rollout](configuration.md#turbovec-rollout-cut-qdrant-ram)). The `.tvim` file is a snapshot the process still loads into RAM; turbovec 0.8 has no mmap view |
| `ENABLE_RERANKER` | +rerank HTTP call | CPU sidecar; set `RERANK_STAGE_TIMEOUT_MS` |
| `ENABLE_QUERY_REWRITE` / `ENABLE_QUERY_REWRITE_LLM` | Regex and/or LLM rewrite | LLM path adds tens–hundreds of ms |
| `ENABLE_INTENT_ROUTER` | Rules + optional tiny LLM | `INTENT_TIMEOUT_MS` caps model call |
| `ENABLE_GRAPH_LOOKUP` | SQLite graph walk (off event loop) | Infra intents only |
| `ENABLE_MEMGRAPHRAG` | Fact scoring + PPR + embed | Heaviest retrieval stage; `STAGE_BUDGET_MEMGRAPHRAG_MS` |
| `ENABLE_TOOLS` | Filesystem reads | `TOOL_BUDGET_MS` |
| `ENABLE_SEMANTIC_DEDUPE` | CPU substring checks | Cheap; reduces duplicate chunks |
| `ENABLE_EMBED_CACHE` | In-process SHA cache (600s TTL) | Good for repeated queries; respect `X-No-Cache` |
| `ENABLE_TOKENIZER_ESTIMATE` | tiktoken encode for budget | Better context fit vs char heuristic |

## Caching

**Embed cache** (`ENABLE_EMBED_CACHE=false` by default):

- Turn on when the same queries repeat (IDE assistants, smoke tests).
- Bypass per request with `X-No-Cache: true`.
- Check `embed_cache` in `GET /debug` and `rag_embed_cache_*` metrics.

HTTP connection pools for embed, Qdrant, and sparse start at app lifespan, so there is no per-request client creation on the retrieval path. Sidecar keepalive is `SIDECAR_MAX_KEEPALIVE` (default 20). `UPSTREAM_MAX_KEEPALIVE=0` applies only to the chat upstream.

## Context budget

| Setting | Default | Role |
| --- | --- | --- |
| `CONTEXT_BUDGET_RATIO` | `0.25` | Share of model context window reserved for RAG chunks (capped by room left; see `docs/configuration.md`) |
| `CONTEXT_FALLBACK_CHARS` | `8000` | RAG budget when model context length unknown |
| `DEFAULT_COMPLETION_RESERVE` | `1024` | Tokens reserved for assistant reply |
| `ENABLE_TOKENIZER_ESTIMATE` | `false` | Use tiktoken (`cl100k_base`) instead of chars/4 |

When tokenizer estimate is on, injection truncates by **tokens**, aligning better with upstream context limits. When off, char-based budget remains (legacy behaviour).

Embed input uses **tail** truncation (`prepare_embed_text`) so the latest user text is preserved in long prompts.

## Stage timeouts

`STAGE_BUDGET_*` is only an entrance gate (skip starting a stage when remaining global budget is below that floor). Hard exec timeouts are separate:

| Setting | Default | Stage |
| --- | --- | --- |
| `STAGE_TIMEOUT_REWRITE_MS` | `2000` | rewrite |
| `STAGE_TIMEOUT_RETRIEVE_MS` | `5000` | retrieve |
| `STAGE_TIMEOUT_GRAPH_MS` | `2000` | graph |
| `STAGE_TIMEOUT_MEMGRAPHRAG_MS` | `5000` | memgraphrag |
| `RERANK_STAGE_TIMEOUT_MS` | `5000` | rerank |
| `TOOL_BUDGET_MS` | `300` | tools |
| `STAGE_EXEC_TIMEOUT_MS` | `30000` | fallback when a stage has no dedicated timeout |

Timeouts fail-open: the stage records an error and the request continues.

## Linux production runtime

`uvicorn[standard]` pulls in `uvloop` and `httptools` on Linux. The default `rag_proxy.py` entrypoint uses uvicorn defaults. On Linux production hosts this typically selects uvloop automatically when installed.

Example explicit start (Linux):

```bash
uvicorn rag_proxy.app:app --host 0.0.0.0 --port 8088 --loop uvloop --http httptools
```

Windows dev does not use uvloop.

## Profiling (dev)

Offline investigation tools (not automated in CI):

```bash
py-spy record -o profile.svg -- python rag_proxy.py
python -m cProfile -o proxy.prof rag_proxy.py
```

## Benchmark regression checks

Optional micro-benchmarks live in `tests/test_benchmarks.py` (requires `pytest-benchmark`).

Install dev dependencies, then run only benchmark tests:

```bash
python -m pip install -r requirements-dev.txt
pytest tests/test_benchmarks.py --benchmark-only
```

If the plugin is missing, these tests auto-skip and do not affect regular unit test runs.

## See also

- [Observability](observability.md): traces, metrics, greps
- [Configuration](configuration.md): all env vars
- [Cognitive pipeline](cognitive-pipeline.md): stage order and flags
- [Deployment](deployment.md): systemd and Docker

## Linked from

<!-- backlinks:start -->
- [Observability](observability.md)
- [rag_proxy](../README.md)
- [rag_proxy docs](README.md)
<!-- backlinks:end -->
