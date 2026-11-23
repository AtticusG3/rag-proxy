[Docs home](../README.md) › Ticket 0002

# 0002: Stream the rebuild: page-wise tokenize to temporary artefacts

> **Type:** Reference (ticket) · **Audience:** developers, agents · **Last reviewed:** 2026-11-13 · **Owner:** @kevyn

**Parent:** docs/specs/0001-streamed-sparse-rebuild.md
**Blocked by:** 0001-injectable-qdrant-scroll (needs the fake-scroll seam)
**Status:** ready-for-agent

## What to build

The full rebuild stops holding the corpus in RAM: each scroll page is slimmed
and tokenized immediately, and tokenized batches are written to temporary
on-disk artefacts as they go; the CSC matrix and metadata are finalized from
those artefacts. End to end: an operator (or offline test) triggers a rebuild
of a large collection and the process memory stays bounded to roughly one
page batch, while the resulting snapshot returns the same top hits as the old
in-RAM rebuild. Small corpora keep using the existing fast path unchanged.

## Acceptance criteria

- [ ] A route-level test with a fake multi-page scroll shows only one page
      batch is retained at a time (observable via the injected provider or
      the temp-artifact growth pattern, not internal buffers).
- [ ] A rebuilt snapshot's search results (ids, order, scores) match the
      previous in-RAM rebuild for the same corpus, including the zero-score
      padding drop.
- [ ] Tokenization parity: vocabulary, token ids, and threading threshold
      behaviour are unchanged; the existing tokenizer parity test still
      passes.
- [ ] Interrupted rebuild's temporary artefacts are cleaned up, and a
      retry rebuilds from scratch safely.
- [ ] The live snapshot is untouched and keeps serving for the whole
      rebuild; the completed rebuild installs via the existing atomic swap.

## See also

- [Spec 0001](../specs/0001-streamed-sparse-rebuild.md): the parent spec.
- [Ticket 0001](0001-injectable-qdrant-scroll.md): the blocker. [Ticket 0003](0003-rebuild-health-and-failure-retention.md): the next slice.

## Linked from

<!-- backlinks:start -->
- [0001: Make the Qdrant scroll an injectable page provider (prefactor)](0001-injectable-qdrant-scroll.md)
- [0003: Rebuild health states, progress, and failure retention](0003-rebuild-health-and-failure-retention.md)
- [rag_proxy docs](../README.md)
- [Spec: Streamed sparse-sidecar rebuild with bounded memory](../specs/0001-streamed-sparse-rebuild.md)
<!-- backlinks:end -->
