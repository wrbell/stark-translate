# Linux/CUDA Docker — v2026.7+

Single-command deployment for the Linux/NVIDIA target audience: church PCs with
an Ada/Ampere GPU and a fresh Ubuntu install.

```bash
# Set where models live on the host (anywhere with ~10 GB free)
export STARK_MODELS_DIR="$HOME/.cache/stark-translate/models"
export STARK_DATA_DIR="$HOME/.local/share/stark-translate/sessions"

# Pull a previously published image; merging source to main does not upload one
docker compose pull

# Bring up operator + llama-server. First boot loads E4B which takes ~90 s.
docker compose up
```

Then open <http://localhost:9000/operator/>.

Status: this stack has not been run end to end on Linux/NVIDIA hardware. The
tests run the entrypoint, `start_server.sh` and the compose settings without
Docker.

---

## What ships

| Service | Image | Purpose |
|---|---|---|
| `operator` | `ghcr.io/wrbell/stark-translate:${TAG:-latest}` | FastAPI control plane on `:9000` + audience HTTP on `:8080` + transcript WS on `:8765` + TTS WS on `:8766` |
| `llama-server` | same image, different `command` | llama.cpp HTTP API on `:8090` on the compose network only; not published to the host (auto-picks E4B if present, falls back to E2B with `--no-draft`) |
| `audio-bridge` | same image, profile-gated | Phase 9.4.2 stub. Run with `docker compose --profile audio-bridge up` when host PulseAudio passthrough doesn't work. |

The image is built from a multi-stage `Dockerfile` against
`nvidia/cuda:12.6.3-devel-ubuntu24.04` (builder) and
`nvidia/cuda:12.6.3-runtime-ubuntu24.04` (runtime). Final size is ~3 GB —
llama.cpp is built once in the builder and only the binary copies through.

GGUFs are **bind-mounted, never baked** — same pattern OpenWebUI, LocalAI,
LM Studio, vLLM all use. Run `stark-translate setup` (Track 4 PyPI install) or
manually copy the GGUFs into `$STARK_MODELS_DIR` first; see
[`models.md`](./models.md) for the lockfile format.

---

## Network and operator access

- The operator has no authentication. Compose publishes port `9000` on the
  host loopback address only (`127.0.0.1:9000`).
- In the container, the entrypoint starts the operator through
  `python -m operator_app.cli operator --host 0.0.0.0`. This sets the request
  guard for a remote bind. A request must still name an allowed host in its
  `Host` header.
- Allowed hosts are the loopback names, the container's own interface
  addresses, and `STARK_OPERATOR_ALLOWED_HOSTS` (exact names or IP addresses,
  no ports). The compose default is `localhost,127.0.0.1`.
- For LAN access, set both variables in `.env`, for example
  `STARK_OPERATOR_PUBLISH_HOST=0.0.0.0` and
  `STARK_OPERATOR_ALLOWED_HOSTS=church-pc.local,192.168.1.20`. Put each name
  or host IP address that users type in the list. Use a trusted network only.
- A client in another container that uses `http://operator:9000` (for example
  Prometheus or the `audio-bridge` profile) needs `operator` in
  `STARK_OPERATOR_ALLOWED_HOSTS`.
- `llama-server` listens on `0.0.0.0` in its container. The operator connects
  to `http://llama-server:8090` on the compose network. A native
  `start_server.sh` run keeps the `127.0.0.1` default.

---

## NVIDIA Container Toolkit setup

The `docker-compose.yml` declares CDI mode (`nvidia.com/gpu=all`), which is
the default since toolkit v1.18.0 (mid-2025).

```bash
# One-time host setup
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml

# Verify
docker run --rm --device nvidia.com/gpu=all \
    nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi
```

For older toolkits (≤1.17), replace the `devices:` block in `docker-compose.yml`
with:

```yaml
runtime: nvidia
environment:
  NVIDIA_VISIBLE_DEVICES: all
```

---

## Audio I/O — host mic capture

Two paths, in order of preference:

1. **PulseAudio socket bind-mount** (works on most Linux desktops). The compose
   file already mounts `/run/user/1000/pulse` and the cookie. If your UID is
   not 1000, edit both lines.
2. **`audio-bridge` profile** (host has no Pulse, e.g. Wayland-only or remote
   head). `docker compose --profile audio-bridge up` runs a sidecar that taps
   `/dev/snd` directly and forwards over the operator's `/audio` WebSocket.

If neither works, install via the PyPI/uv path on the same host instead — the
operator runs natively without the container indirection.

---

## Observability

`/metrics` on port `:9000` exposes Prometheus exposition format:

```text
# HELP stark_uptime_seconds Operator process uptime in seconds.
# TYPE stark_uptime_seconds gauge
stark_uptime_seconds 142.3
# HELP stark_vram_mib Current GPU 0 VRAM usage in MiB (nvidia-smi).
# TYPE stark_vram_mib gauge
stark_vram_mib 4912
…
```

Wire it into Prometheus by scraping `http://operator:9000/metrics` (add
`operator` to `STARK_OPERATOR_ALLOWED_HOSTS`). The same
data is also available as JSON at `/api/metrics` and pushed at ~1 Hz over
`/ws/control`.

---

## Linux/WSL install from the lock

`uv.lock` is one universal lock. It covers Linux x86_64 (the `cuda` and `cpu`
extras) and macOS arm64 (the `mlx` extra) on CPython 3.11 to 3.13. The extras
`cuda`, `cpu`, `mlx` and `lite-build` cannot be installed together. They are
declared in `[tool.uv] conflicts`.

```bash
# Python 3.12 runtime from the lock (WSL2 Ubuntu or native Ubuntu, x86_64)
UV_PROJECT_ENVIRONMENT=/mnt/e/venvs/stark-cuda312 \
  uv sync --frozen --python 3.12 --extra cuda --extra eval
/mnt/e/venvs/stark-cuda312/bin/stark-translate doctor --backend cuda --lang en
```

- Put the venv and the uv cache on a large disk. The CUDA wheels need about
  8 GB.
- torch comes from the PyTorch `cu128` index. These wheels run on any NVIDIA
  driver that supports CUDA 12.8 or newer. Use the `cpu` extra for a CPU-only
  install (PyTorch `cpu` index).
- torch is 2.10.0 on Linux, because the `diarization` extra pins
  `torchaudio` below 2.11. The Mac half uses torch 2.13.0 (the existing pin).
- `dry_run_ab.py` imports `sounddevice`. It needs the system library PortAudio
  (`sudo apt install libportaudio2`). The CLI commands work without it.
- To change a dependency, edit `pyproject.toml`, run `uv lock`, and commit
  `uv.lock` with it. Never edit `uv.lock` by hand.

Status of the lock:

- Linux half: resolved, installed and import-checked on WSL2 (RTX A2000 Ada).
  No model was loaded and no CUDA kernel ran. The replay gate is pending
  (`scripts/cuda/freeze_baseline.sh` freezes the baseline on the old stack).
- Mac half: resolved only. It is pending the Mac gate in
  [`macos.md`](./macos.md) (pip-audit, EN/ES replay, paired replays). Mac
  installs keep using `constraints/macos-arm64-py311-runtime.txt` until then.

---

## Building locally

For dev-loop changes that don't go through CI:

```bash
docker buildx build \
    --platform linux/amd64 \
    --build-arg CUDA_ARCHS=89 \
    -t stark-translate:dev .
```

`CUDA_ARCHS` defaults to `89` (Ada — RTX 40 series, A2000 Ada). Use
`"75;80;86;89;90"` for a portable image at the cost of a ~30% longer compile.

---

## CI / GHCR

`.github/workflows/docker.yml` builds on pushes to `main` without registry login
or image upload. Publishing remains a separate release action: a pushed `v*` tag
must match the package version, or a manual run must explicitly select `push: true`.
The manual default is build-only, including when the selected ref is a tag.

| Trigger | Registry behavior |
|---|---|
| Push to `main` | Build validation only; computed `:main` / `:latest` tags are not uploaded. |
| Push a matching version tag (`v*`) | Log in and upload the version's computed image tags. |
| Manual run, `push: false` (default) | Build only on either a branch or tag. |
| Manual run, `push: true` | Upload the computed tags, with an optional `tag` input override. |

The final workflow message distinguishes a completed build from an actual registry
upload. Merging this source does not publish a new container release.

The workflow uses `pypa`-style `id-token: write` permissions so future cosign
keyless signing can attach without a per-tag KMS key.

---

## Troubleshooting

**`/healthz` returns 503 with `llama-server` red.** Check
`docker compose logs llama-server`. The most common cause is GGUFs missing
from `$STARK_MODELS_DIR` — the entrypoint will exit code 2 with a message
listing the expected filenames.

**`pulseaudio: connection refused`.** Either your UID isn't 1000 or the host
isn't running Pulse. Switch to the `audio-bridge` profile or set
`STARK_NO_PULSE=1` and use the bridge.

**Cold-start health check times out.** First load of E4B is ~90 s on a
3060/A2000 Ada. The compose `start_period: 120s` already accounts for this
but if you're on a slower disk, bump it.

**`nvidia-smi` works on host but `docker run --device nvidia.com/gpu=all` fails.**
Regenerate CDI: `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`.
The CDI file is regenerated per kernel/driver bump, not automatically.

---

## See also

- [`pypi.md`](./pypi.md) — `uv tool install` path for developers and Mac users
- [`models.md`](./models.md) — `models.lock.json` format and bootstrap flow
- [`windows.md`](./windows.md) — Windows MSI path (planned for v2026.7.2)
- [`../operator_runbook.md`](../operator_runbook.md) — operator UI walkthrough
