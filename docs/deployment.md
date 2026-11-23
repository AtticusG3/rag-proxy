[Docs home](README.md) › Deployment

# Deployment

> **Type:** How-to · **Audience:** operators · **Last reviewed:** 2026-11-22 · **Owner:** @kevyn

Production patterns for **rag_proxy** on any Linux host or via Docker. Components are node-agnostic. Set URLs in `.env` to match where each service actually runs.

```mermaid
flowchart TB
  subgraph lan["Typical homelab layout"]
    CL["Clients\nLAN / Tailscale"]
    RP["rag_proxy :8088"]
    LS["upstream :8080\nLLAMA_SWAP_URL"]
    EM["Qwen embeddings API\nEMBED_URL"]
    QD["Qdrant :6333"]
    AD["rag_admin :8087\noptional"]
  end

  subgraph cognitive["Cognitive sidecars: optional"]
    RR["reranker :8095"]
    SP["sparse BM25 :8096"]
  end

  CL --> RP
  RP --> LS
  RP <--> EM
  RP <--> QD
  RP -.-> RR
  RP -.-> SP
  AD -.->|"ingest upsert"| QD
  AD -.-> EM
```

## Typical port layout

Default ports from `.env.example` (all overridable):

| Service | Port | Notes |
| --- | --- | --- |
| rag-proxy | `8088` | `PROXY_PORT` |
| rag-proxy (second instance) | `8087` | Side-by-side dev with `PROXY_PORT=8087` |
| Upstream chat API | `8080` | `LLAMA_SWAP_URL` (llama-swap typical) |
| Embeddings API | `EMBED_URL` | OpenAI-compatible Qwen (`embed-pool`); not served on the proxy port |
| Qdrant | `6333` | `QDRANT_URL`, same host or remote |
| Reranker (optional) | `8095` | Cognitive sidecar |
| Sparse index (optional) | `8096` | BM25 sidecar |
| TurboVec dense (optional) | `8097` | Cognitive sidecar (`TURBOVEC_URL`, `DENSE_BACKEND=turbovec`) |
| RAG admin UI (optional) | `8087` | `ADMIN_PORT`, only if `rag_admin` runs on this host |

**Port collision:** default `ADMIN_PORT` and the documented second proxy instance both use `8087`. On one host, set `ADMIN_PORT` or `PROXY_PORT` to different values before running both.

The proxy calls the embed API directly at `EMBED_URL`. It is not proxied through `PROXY_PORT`.

When running smoke scripts in a shell, `.env` is not auto-loaded:

```bash
set -a; . ./.env; set +a
```

## systemd (Linux)

### Unit files

Repository ships example units:

- `rag-proxy.service`: FastAPI proxy (required)
- Legacy GPU embed unit: **optional** 768-d query embed server on the GPU (`-ngl 99`, ~1 GiB VRAM)
- Its env example file: copy it to `/opt/ai/config/` when you use that unit (see [GPU embed](#gpu-embed-legacy-embed-unit-optional))

**Edit paths before install**: `User`, `WorkingDirectory`, `LLAMA_SERVER_BIN`, model path, and `ExecStart` are placeholders.

`rag-proxy.service` essentials: **run `bash scripts/install-systemd-units.sh`** on the host (detects repo path and venv). Example output:

```ini
WorkingDirectory=/home/kevyn/projects/rag-proxy
EnvironmentFile=-/opt/ai/config/rag-proxy.env
ExecStart=/opt/ai/venv/bin/python rag_proxy.py
```

Raw `cp` of the repo units fails with **status=203/EXEC** when `WorkingDirectory` or `ExecStart` paths do not exist (wrong clone dir name or missing `.venv`). Use the install script or edit paths before `systemctl enable`.

### Install (preferred: external chat + Qwen embed)

Point `LLAMA_SWAP_URL` and `EMBED_URL` at your GPU host (the model router's `embed-pool` is typical). Set `EMBED_ON_DEMAND=false` so the proxy does not try to start the legacy embed unit. See [Configuration: embed cutover](configuration.md#llama-swap-embed-cutover-preferred).

```bash
sudo cp rag-proxy.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now rag-proxy
```

### Operations

```bash
sudo systemctl status rag-proxy
sudo systemctl restart rag-proxy          # after .env changes
journalctl -u rag-proxy -f
```

The shipped `rag-proxy.service` does **not** require `nomic-embed.service`. Nomic starts on demand only when `EMBED_ON_DEMAND=true` and `EMBED_URL` points at the nomic query port.

### Common startup failures

| Symptom | Fix |
| --- | --- |
| `status=203/EXEC` | `.venv` missing or wrong path in `ExecStart`. Recreate the venv at `WorkingDirectory` |
| Proxy up, never injects | Wrong `QDRANT_URL` or embed down. See [Verify the stack](getting-started.md#verify-the-stack) |
| `Address already in use` | Another process on `PROXY_PORT` |

## Side-by-side prod and dev

Run one checkout on `PROXY_PORT=8088`. Clone a second checkout, set `PROXY_PORT=8087`, and run it by hand or with a separate unit. You don't need to stop the first instance.

## Docker

Docker Compose starts **rag-proxy** by default. Set `LLAMA_SWAP_URL`, `EMBED_URL`, and `QDRANT_URL` in `docker/.env` so the proxy can run on a different host from your LLMs and vector DB. Optional profiles add bundled Qdrant (`qdrant`), cognitive sidecars (`cognitive`), or a single-box **llama-swap:cuda** router (`llama-swap`). There is no nomic-embed service.

```bash
# Proxy only (set remote URLs in docker/.env)
docker compose up -d --build

# Qdrant + cognitive sidecars on this host
docker compose --profile qdrant --profile cognitive up -d --build

# Optional single-box GPU llama-swap
# docker compose --profile llama-swap up -d --build
```

Service map, env wiring, host-port overrides (`RAG_PROXY_HOST_PORT`, sidecar `*_HOST_PORT`, `QDRANT_MEM_LIMIT`), and sidecar APIs: [docker/README.md](../docker/README.md).

## Cognitive rollout

Recommended sequence after legacy RAG is stable:

1. Deploy with `ENABLE_COGNITIVE_PIPELINE=false` (no behaviour change).
2. Enable pipeline + tier0 + `GATING_LOG_ONLY=true`, then watch the traces.
3. Enable `ENABLE_RETRIEVAL_GATING=true`, `GATING_LOG_ONLY=false`.
4. Enable one subsystem per week (intent, rewrite, hybrid, rerank, tier 3).

Details: [Cognitive pipeline](cognitive-pipeline.md) and [COGNITIVE_RAG_PLAN.md](COGNITIVE_RAG_PLAN.md).

## Production tuning (reference)

| Variable | Typical value |
| --- | --- |
| `SIMILARITY_THRESHOLD` | `0.65` |
| `TOP_K` | `5` |
| `EMBED_MAX_CHARS` | `2000` |

Align `nomic-embed.service` `-ub 2048` with embed batch limits for large inputs.

## Trust boundary

Default `PROXY_HOST=0.0.0.0` binds on all interfaces so LAN clients and Tailscale peers can reach the proxy without SSH tunnels. That is convenient for homelab use but means anyone who can reach the port can forward chat traffic to your upstream (rag_proxy does not validate upstream API keys).

Mitigations:

| Layer | Approach |
| --- | --- |
| Network | Firewall or Tailscale ACLs so only trusted hosts reach `PROXY_PORT` |
| Application | Set `PROXY_INTERNAL_TOKEN` and configure clients to send `X-Internal-Token: <value>` on every request (including `GET /metrics`) |

`PROXY_INTERNAL_TOKEN` is opt-in. When unset, behaviour is unchanged. When set, missing or wrong tokens receive HTTP 401 before any upstream relay. The `X-Internal-Token` request header is always stripped before upstream forwarding so the shared secret never reaches the model router or other backends. Header details: [Headers and clients: Internal token](headers-and-clients.md#internal-token-proxy_internal_token).

### Sidecars

The rerank, sparse and TurboVec sidecars have no auth by default, and some of their endpoints are mutating: sparse `POST /reindex` starts a full rebuild from Qdrant (peaks at many GB of RAM), and TurboVec `POST /add`, `/remove`, `/reindex` and `/save` change or rewrite the dense index. The rerank sidecar has no mutating state, but `POST /rerank` runs the cross-encoder model, so anyone who can reach it can spend CPU on it.

So the sidecars bind to `127.0.0.1` by default. `RERANK_HOST`, `SPARSE_HOST` and `TURBOVEC_HOST` override this. Run them on the same host as the proxy and ingest worker and point `RERANKER_URL`, `SPARSE_INDEX_URL` and `TURBOVEC_URL` at `127.0.0.1`.

Setting a sidecar host to `0.0.0.0`, or publishing its port, exposes these endpoints to anyone on the LAN. Only do that behind a firewall or ACL that admits trusted hosts, or set `SIDECAR_TOKEN`.

`SIDECAR_TOKEN` is opt-in, like `PROXY_INTERNAL_TOKEN`, and separate from it. When unset, behaviour is unchanged: no check, same as today. When set, each sidecar requires the `X-Internal-Token` header with that value on its work-doing routes (rerank `POST /rerank`, sparse `POST /reindex`, TurboVec `POST /add` / `/remove` / `/reindex` / `/save`) and missing or wrong tokens receive HTTP 401 before any work. Read-only routes (`/health`, `/search`) never require the header. Set `SIDECAR_TOKEN` in the environment of every sidecar you want to protect **and** of every client that calls those routes (rag_proxy, the ingest worker, rag-admin, `scripts/migrate_qdrant_sidecars.py`, the MCP RAG sidecar); the clients only send the header when they see the var set.

#### Sidecars under Docker

The sidecar images set the host to `0.0.0.0` inside the container so the proxy container can reach them, and the `cognitive` profile publishes ports `8095`–`8097` on all interfaces. To keep a published port on loopback, put the address in its host-port variable in `docker/.env`, for example `SPARSE_INDEX_HOST_PORT=127.0.0.1:8096` (likewise `RERANKER_HOST_PORT` and `TURBOVEC_HOST_PORT`). With published ports, set `SIDECAR_TOKEN` in `docker/.env`: compose passes it to the three sidecar containers and rag-proxy reads the same value from its `env_file`.

Live deployments that bind a sidecar wider than loopback (a non-default `RERANK_HOST` / `SPARSE_HOST` / `TURBOVEC_HOST`, or a published host port without the `127.0.0.1:` prefix) are exactly the ones that need `SIDECAR_TOKEN` set (the compose `cognitive` profile publishes `8095`–`8097` on all interfaces by default). Inventory your own with `ss -ltnp | grep -E '809[567]'` and set the token where the bind is not `127.0.0.1`.

### GPU embed: legacy embed unit (optional)

Use this path only when you keep a dedicated 768-d query embed on `:8089`. **Preferred:** the model router's `embed-pool` (2560-d) via `EMBED_URL`. See the section above and [Configuration: embed cutover](configuration.md#llama-swap-embed-cutover-preferred).

Default nomic units use **full GPU offload** (`NOMIC_GPU_LAYERS=99`). nomic-embed is small (~1 GiB VRAM).

```bash
sudo cp nomic-embed.env.example /opt/ai/config/nomic-embed.env
# edit LLAMA_SERVER_BIN and NOMIC_EMBED_MODEL for your host
sudo cp nomic-embed.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now nomic-embed
```

Query RAG uses `:8089` (`nomic-embed.service`). With `EMBED_ON_DEMAND=true` (default on Linux), the unit stops and disables when idle; a RAG query or ingest starts it again automatically.

**Preferred path:** route embeddings through the model router (`EMBED_URL` → router, `EMBED_MODEL=embed-pool`, `EMBED_ON_DEMAND=false`) and retire the legacy unit after a parallel 2560-d reindex. See [Configuration: embed cutover](configuration.md#llama-swap-embed-cutover-preferred).

#### Pin embedding to a specific GPU

By default the embed server lands on the first CUDA device. On a multi-GPU host you can keep a large card free for LLM inference and run the small embed model on a smaller one. Set `CUDA_VISIBLE_DEVICES` in the unit's env file under `/opt/ai/config/` to move embedding to that card.

**Two different indexes.** `CUDA_VISIBLE_DEVICES` uses the CUDA runtime order, which frequently does **not** match `nvidia-smi`. Check the mapping first:

```bash
/opt/ai/bin/llama-server --list-devices
#   CUDA0: NVIDIA GeForce RTX 4060 ...   <- CUDA index 0
#   CUDA1: Tesla V100-SXM2-32GB ...      <- CUDA index 1  (but nvidia-smi calls this GPU 0)
```

```bash
# embed unit env file: embed on the 4060 (CUDA0 above)
NOMIC_GPU_LAYERS=99
CUDA_VISIBLE_DEVICES=0
```

Apply with `systemctl restart nomic-embed.service`, then confirm placement with `nvidia-smi`.

> **Binary must match the GPU architecture.** llama-server only runs on CUDA archs it was compiled for (`system_info: ... CUDA : ARCHS = ...`). A V100-only build (`sm_70`) aborts with `ggml-cuda.cu: CUDA error` on an Ada card like the RTX 4060 (`sm_89`). Rebuild with the target arch included, e.g. `cmake -B build -DCMAKE_CUDA_ARCHITECTURES="70;89"` (verify with `llama-server --list-devices`).

## Optional admin / ingest

`rag_admin` and the ingest worker are separate from the proxy. Run them on the same machine or another host. See [Ingest and admin](ingest-and-admin.md). Example unit: `rag-admin.service` in the repo root.

## Dev / host-specific scripts

Internal homelab helpers are listed in [scripts/README.md](../scripts/README.md#dev--homelab-scripts).

## Config changes

There is no hot reload. Edit `.env` or systemd `EnvironmentFile` and restart:

```bash
sudo systemctl restart rag-proxy
```

Per-request overrides without restart: [Headers and clients](headers-and-clients.md).

## See also

- [Configuration](configuration.md): every env var and its default.
- [Troubleshooting](troubleshooting.md): what to check when a unit won't start or never injects.
- [Docker stack](../docker/README.md): compose profiles, sidecar routes and host ports.

## Linked from

<!-- backlinks:start -->
- [Configuration](configuration.md)
- [Docker stack (rag-proxy)](../docker/README.md)
- [Getting started](getting-started.md)
- [Headers and clients](headers-and-clients.md)
- [Ingest and admin](ingest-and-admin.md)
- [Performance tuning](performance.md)
- [rag_proxy](../README.md)
- [rag_proxy docs](README.md)
- [Troubleshooting](troubleshooting.md)
<!-- backlinks:end -->
