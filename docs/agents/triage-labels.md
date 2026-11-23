[Docs home](../README.md) › Agent notes › Triage labels

# Triage Labels

> **Type:** Reference · **Audience:** agents · **Last reviewed:** 2026-10-22 · **Owner:** @kevyn

The skills speak in terms of five canonical triage roles. This file maps those roles to the actual label strings used in this repo's issue tracker.

| Label in mattpocock/skills | Label in our tracker | Meaning                                  |
| -------------------------- | -------------------- | ---------------------------------------- |
| `needs-triage`             | `needs-triage`       | Maintainer needs to evaluate this issue  |
| `needs-info`               | `needs-info`         | Waiting on reporter for more information |
| `ready-for-agent`          | `ready-for-agent`    | Fully specified, ready for an AFK agent  |
| `ready-for-human`          | `ready-for-human`    | Requires human implementation            |
| `wontfix`                  | `wontfix`            | Will not be actioned                     |

When a skill mentions a role (e.g. "apply the AFK-ready triage label"), use the corresponding label string from this table.

Edit the "Label in our tracker" column to match whatever vocabulary you actually use.

All five labels exist on Gitea `default/rag-proxy`, alongside `prd`, `bug`, `enhancement`, `documentation`, `review-finding`, `severity:*` and `priority:*`. `auto-agent` (created by autodev) opts a `ready-for-agent` ticket into the overnight worker; never put it on `ready-for-human`, `needs-*` or `prd` issues.

## See also

- [Issue tracker](issue-tracker.md): how to apply these labels through the API.

## Linked from

<!-- backlinks:start -->
- [Issue tracker: Gitea](issue-tracker.md)
- [rag_proxy docs](../README.md)
<!-- backlinks:end -->
