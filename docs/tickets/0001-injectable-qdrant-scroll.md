[Docs home](../README.md) › Ticket 0001

# 0001: Make the Qdrant scroll an injectable page provider (prefactor)

> **Type:** Reference (ticket) · **Audience:** developers, agents · **Last reviewed:** 2026-11-13 · **Owner:** @kevyn

**Parent:** docs/specs/0001-streamed-sparse-rebuild.md
**Blocked by:** None (can start immediately)
**Status:** ready-for-agent

## What to build

The sparse sidecar's rebuild path currently reaches out to Qdrant itself, so
rebuild behaviour can only be tested against a live server. This ticket makes
the scroll an injectable async page provider at the sidecar route seam:
production wires the existing Qdrant client exactly as today, and tests can
supply a fake scroll. End to end: an offline test drives the sidecar's
reindex route against a fake multi-page scroll and observes the same
result as today: no behaviour change, no memory change yet.

## Acceptance criteria

- [ ] The sidecar routes (or the collection-sync path) receive their Qdrant
      page source as an injected async provider; the production default is
      behaviour-identical to today.
- [ ] An offline test drives a rebuild via the route with a fake scroll
      serving multiple pages and passes.
- [ ] No change to tokenization, scoring, snapshot layout, or memory profile.
- [ ] No network in tests; follows the patterns in the existing sidecar
      contract and sparse index tests.

## See also

- [Spec 0001](../specs/0001-streamed-sparse-rebuild.md): the parent spec.
- [Ticket 0002](0002-streamed-rebuild-bounded-memory.md): the next slice, which needs this seam.

## Linked from

<!-- backlinks:start -->
- [0002: Stream the rebuild: page-wise tokenize to temporary artefacts](0002-streamed-rebuild-bounded-memory.md)
- [rag_proxy docs](../README.md)
- [Spec: Streamed sparse-sidecar rebuild with bounded memory](../specs/0001-streamed-sparse-rebuild.md)
<!-- backlinks:end -->
