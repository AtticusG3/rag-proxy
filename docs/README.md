[Project README](../README.md) › Docs home

# rag_proxy docs

> **Type:** Reference (index) · **Audience:** everyone · **Last reviewed:** 2026-11-22 · **Owner:** @kevyn

Operator and integrator guides for rag_proxy: transparent RAG middleware in front of any `/v1`-compatible chat API (`LLAMA_SWAP_URL`). Diagrams use [Mermaid](https://mermaid.js.org/), which renders on Gitea and GitHub.

## Start here

| You are | Start with | Then |
|---|---|---|
| New user | [Repository README](../README.md) | [Getting started](getting-started.md), then [Verify the stack](getting-started.md#verify-the-stack) |
| Operator | [Deployment](deployment.md) | [Troubleshooting](troubleshooting.md) and [Configuration](configuration.md) |
| Client integrator | [Headers and clients](headers-and-clients.md) | [Cognitive pipeline](cognitive-pipeline.md) |
| Developer | [Architecture](architecture.md) | [Codemaps](CODEMAPS/INDEX.md) |
| Agent | [AGENTS.md](../AGENTS.md) | [Issue tracker](agents/issue-tracker.md) |

## Map

```mermaid
flowchart TD
  H[Docs home]:::hub --> T[Tutorial<br/>Getting started]:::page
  H --> G[How-to<br/>Deployment, Troubleshooting,<br/>Ingest, MemGraphRAG, Performance]:::page
  H --> R[Reference<br/>Configuration, Headers,<br/>Observability, Codemaps]:::page
  H --> E[Explanation<br/>Architecture, Cognitive pipeline,<br/>ADRs and specs]:::page
  H --> A[Agent notes<br/>Issue tracker, labels, domain]:::page
  classDef hub  fill:#0d47a1,stroke:#082f6b,color:#ffffff
  classDef page fill:#eceff1,stroke:#607d8b,color:#263238
```

## All pages

Legend: 🟢 current (checked against the code) · 🟡 needs review (style and links checked, content not re-checked against the code) · 🔴 known wrong · 🔵 planned

| Section | Page | Type | Status | Last reviewed |
|---|---|---|---|---|
| Tutorial | [Getting started](getting-started.md) | Tutorial | 🟢 current | 2026-11-22 |
| How-to | [Deployment](deployment.md) | How-to | 🟡 needs review | 2026-11-22 |
| How-to | [Troubleshooting](troubleshooting.md) | How-to | 🟢 current | 2026-11-22 |
| How-to | [Ingest and admin](ingest-and-admin.md) | How-to | 🟡 needs review | 2026-11-22 |
| How-to | [MemGraphRAG](memgraphrag.md) | How-to | 🟡 needs review | 2026-11-22 |
| How-to | [Performance tuning](performance.md) | How-to | 🟡 needs review | 2026-11-22 |
| Reference | [Configuration](configuration.md) | Reference | 🟢 current | 2026-11-22 |
| Reference | [Headers and clients](headers-and-clients.md) | Reference | 🟢 current | 2026-11-22 |
| Reference | [Observability](observability.md) | Reference | 🟢 current | 2026-11-22 |
| Reference | [Cognitive operator reference](COGNITIVE_RAG_PLAN.md) | Reference | 🟡 needs review | 2026-11-23 |
| Reference | [Scripts](../scripts/README.md) | Reference | 🟡 needs review | 2026-11-22 |
| Reference | [Docker stack](../docker/README.md) | Reference | 🟡 needs review | 2026-11-22 |
| Reference | [MCP RAG sidecar](../sidecars/mcp_rag/README.md) | Reference | 🟡 needs review | 2026-11-22 |
| Explanation | [Architecture](architecture.md) | Explanation | 🟢 current | 2026-11-22 |
| Explanation | [Cognitive pipeline](cognitive-pipeline.md) | Explanation | 🟡 needs review | 2026-11-22 |
| Codemaps | [Codemaps index](CODEMAPS/INDEX.md) | Reference | 🟡 needs review | 2026-09-22 |
| Codemaps | [Proxy codemap](CODEMAPS/proxy.md) | Reference | 🟡 needs review | 2026-11-16 |
| Codemaps | [Admin codemap](CODEMAPS/admin.md) | Reference | 🟡 needs review | 2026-11-16 |
| Codemaps | [Ingest codemap](CODEMAPS/ingest.md) | Reference | 🟡 needs review | 2026-09-22 |
| Codemaps | [Sidecars codemap](CODEMAPS/sidecars.md) | Reference | 🟡 needs review | 2026-11-16 |
| Decisions | [ADR 0001: sparse sidecar serves from a snapshot](adr/0001-sparse-sidecar-snapshot-serving.md) | Explanation (ADR) | 🟡 needs review | 2026-11-13 |
| Specs | [Spec 0001: streamed sparse rebuild](specs/0001-streamed-sparse-rebuild.md) | Explanation (spec) | 🟡 needs review | 2026-11-13 |
| Tickets | [Ticket 0001: injectable Qdrant scroll](tickets/0001-injectable-qdrant-scroll.md) | Reference (ticket) | 🟡 needs review | 2026-11-13 |
| Tickets | [Ticket 0002: streamed rebuild](tickets/0002-streamed-rebuild-bounded-memory.md) | Reference (ticket) | 🟡 needs review | 2026-11-13 |
| Tickets | [Ticket 0003: rebuild health and failure retention](tickets/0003-rebuild-health-and-failure-retention.md) | Reference (ticket) | 🟡 needs review | 2026-11-13 |
| Agent notes | [Issue tracker](agents/issue-tracker.md) | Reference | 🟡 needs review | 2026-10-22 |
| Agent notes | [Triage labels](agents/triage-labels.md) | Reference | 🟡 needs review | 2026-10-22 |
| Agent notes | [Domain docs](agents/domain.md) | Reference | 🟡 needs review | 2026-10-22 |

## Quick reference

| Topic | Default or typical value |
|---|---|
| Proxy port | `8088` (`PROXY_PORT`) |
| Upstream chat API | `http://127.0.0.1:8080` (`LLAMA_SWAP_URL`) |
| Embeddings API | `EMBED_URL`, usually the `embed-pool` model (2560-d) on an external host. Not served on the proxy port, and there is no embed container in Docker |
| Docker default stack | `rag-proxy` only. See the [Docker stack](../docker/README.md) |
| Qdrant | Set `QDRANT_URL` (for example `http://127.0.0.1:6333`) |
| Cognitive pipeline | Off (`ENABLE_COGNITIVE_PIPELINE=false`) |
| Client base URL | `http://<host>:8088/v1` |
| Metrics | `GET /metrics` on the proxy port when `ENABLE_METRICS=true` |

## See also

- [CHANGELOG](../CHANGELOG.md): what changed and when.
- [Glossary](../GLOSSARY.md): terms such as tier0, dual-write and snapshot.
- [.env.example](../.env.example): the bare-metal environment template.

## Linked from

<!-- backlinks:start -->
- [0001: Make the Qdrant scroll an injectable page provider (prefactor)](tickets/0001-injectable-qdrant-scroll.md)
- [0002: Stream the rebuild: page-wise tokenize to temporary artefacts](tickets/0002-streamed-rebuild-bounded-memory.md)
- [0003: Rebuild health states, progress, and failure retention](tickets/0003-rebuild-health-and-failure-retention.md)
- [Admin Codemap](CODEMAPS/admin.md)
- [Architecture](architecture.md)
- [Codemaps](CODEMAPS/INDEX.md)
- [Cognitive pipeline](cognitive-pipeline.md)
- [Cognitive RAG Proxy: Operator Reference](COGNITIVE_RAG_PLAN.md)
- [Configuration](configuration.md)
- [Deployment](deployment.md)
- [Docker stack (rag-proxy)](../docker/README.md)
- [Domain Docs](agents/domain.md)
- [Getting started](getting-started.md)
- [Headers and clients](headers-and-clients.md)
- [Ingest and admin](ingest-and-admin.md)
- [Ingest Codemap](CODEMAPS/ingest.md)
- [Issue tracker: Gitea](agents/issue-tracker.md)
- [MCP RAG context server](../sidecars/mcp_rag/README.md)
- [MemGraphRAG operator guide](memgraphrag.md)
- [Observability](observability.md)
- [Performance tuning](performance.md)
- [Proxy Codemap](CODEMAPS/proxy.md)
- [rag_proxy](../README.md)
- [rag_proxy: Agent Guide](../AGENTS.md)
- [Sidecars Codemap](CODEMAPS/sidecars.md)
- [Sparse sidecar serves from a snapshot; rebuild is a streamed exception](adr/0001-sparse-sidecar-snapshot-serving.md)
- [Spec: Streamed sparse-sidecar rebuild with bounded memory](specs/0001-streamed-sparse-rebuild.md)
- [Triage Labels](agents/triage-labels.md)
- [Troubleshooting](troubleshooting.md)
<!-- backlinks:end -->
