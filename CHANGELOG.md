# Changelog

All notable changes to this project are recorded here.
Format: [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/). Versions: [SemVer 2.0.0](https://semver.org/spec/v2.0.0.html).
Dates are YYYY-MM-DD (AEST). Numbers in brackets are Gitea issues or pull requests.

## [Unreleased]

### Added

- `CHANGELOG.md` (this file), back-filled from the v1.1.0 and v1.2.0 release commits (#68).
- Docs index lists every page with its type, status and review date (#68).
- Operator docs for Content Explorer catalog sources (kiwix default browse), ingest outage backoff / SQLite `busy_timeout`, and admin `/api/*` JSON 401 behaviour.
- Sidecars codemap notes optional `SIDECAR_TOKEN` / `X-Internal-Token` on mutating routes (#56).
- Proxy codemap covers JSON `502`/`504` upstream header failures, non-SSE stream relay rules, and `sidecar_auth` / RAG block markers.

### Changed

- Docs follow the house docs standard: Australian spelling, no em dashes, `Last reviewed` stamps, breadcrumbs, `See also` and `Linked from` on every page. `AGENTS.md` now carries the mandatory docs rule (#68).
- Transcript capture docs note the `<rag-context-start>` / `<rag-context-end>` markers used when stripping injected blocks (#23).
- Trace docs list `inject:budget0` and `inject:empty_text` stage markers.
- Rolling memory docs note that `MEMORY_TTL_HOURS` skips expired rows on load (they are not deleted) and that saves store the latest question verbatim.

### Fixed

- Quick start now loads `.env` into the shell before `python rag_proxy.py`. The proxy reads only environment variables (#68).
- Docs now describe the `502`/`504` JSON errors for a dead or slow upstream, the real `RAG: no chunks` log line, the `stages=` trace markers, streaming of non-SSE chunked bodies, and the Linux test install line (#68).
- Content Explorer feature line no longer claims the page browses already-indexed material; it browses remote catalogs.

## [1.2.0] - 2026-11-19

### Added

- Transparent fail-open RAG in front of any `/v1`-compatible chat API, as specified in the PRD (#6, #53).
- Optional `SIDECAR_TOKEN` shared-token check on the work-doing sidecar routes (#56, #57).

### Changed

- The catalog browse source defaults to kiwix, now the dotsrc root hides its links (#55, #60).

### Fixed

- The proxy returns `502` or `504` with a JSON error when the upstream is unreachable or times out, instead of a bare `500` (#26, #67).
- Long chats keep their RAG context after they pass the inject budget, and the budget is capped when the context size is unknown (#28, #64, #65, #66).
- Non-SSE chunked upstream responses stream through instead of being buffered (#62, #63).
- Rolling memory stores a real summary and applies `MEMORY_TTL_HOURS` (#25, #59).
- The tools stage uses the query and no longer injects compose files into every retrieval (#24, #58).
- Glossary entries for Tier0 and Dual-write match the code (#54, #61).

## [1.1.0] - 2026-11-18

### Fixed

- The MemGraphRAG index cache keys on `mtime_ns`, size and inode, so a rebuilt index is picked up (#22, #46).
- `rag_admin` returns `401`, not `500`, for unauthenticated `/api/*` calls (#19, #38).
- Ingest backs off after an endpoint outage so readers stop seeing a locked database (#45).

### Changed

- Docs cover the cognitive pipeline flags, the internal-token strip and Docker host ports (#8, #49).
- CI no longer runs automatically on mirrored GitHub PR branches (`gh-pr/*`) and can be started by hand (#50).
