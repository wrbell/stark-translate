# E — Docker, or an installable package for volunteers

Board: [STATUS.md](STATUS.md). Web sources are leads unless marked "checked".

## Docker: verdict

| OS | Verdict | Reason |
| --- | --- | --- |
| macOS | Not viable for inference | Containers get no Metal ([Docker blog, 2026-02-26](https://www.docker.com/blog/docker-model-runner-vllm-metal-macos/)); Apple `container` has no GPU ([discussion #62](https://github.com/apple/container/discussions/62)); MLX on Linux has CPU and CUDA backends only ([MLX install](https://ml-explore.github.io/mlx/build/html/install.html)); no microphone in the Docker VM ([desktop-feedback #739](https://github.com/docker/desktop-feedback/issues/739)). |
| Windows | Viable with limits | Docker Desktop WSL2 `--gpus` works on NVIDIA ([Docker GPU docs](https://docs.docker.com/desktop/features/gpu/)). Microphone only through WSLg PulseAudio (fragile). Firewall rules for LAN ports. |
| Linux + NVIDIA | Viable | The intended target of the current image. |

Repository state: the build works since #203/#204 and the browser/llama-server
networking since #227
(`ghcr.io/wrbell/stark-translate:v2026.14.0.0` exists). Open defects:

- `CUDA_ARCHS=89` only, so no RTX 2070 (sm_75) and no other GPU generations.
- `pip install '.[cuda]'` without a lock.
- Never run on a GPU host.

Recommendation: keep Docker as a Linux/WSL **server** option
(`docker-scope-cuda`: add sm_75 and sm_86, use the CUDA lock from
[C](C-libraries.md), run once on the A2000 under WSL). Do not make Docker the
volunteer path on either OS.

## Volunteer path

What exists: `stark-translate setup` / `doctor` with `models.lock.json`, a
launchd login service (`stark-translate launchd install`),
`bootstrap.sh` (Linux), a PyApp + Briefcase MSI workflow (`release-win.yml`,
never installed, unsigned), and since #226 a bare
`stark-translate` that starts the operator. GitHub Releases carry mac, windows
and nvidia zip bundles, not a wheel (the wheel build lives in the gated
`pypi.yml`). Missing: a Mac app, signing, a wheel source for PyApp (PyPI is
off), an updater.

Comparison (leads):

| Option | Fit | Why |
| --- | --- | --- |
| PyInstaller / Nuitka freeze | Fallback only | 3–5 GB bundles with torch; MLX `mlx.metallib` must be copied by hand; each update re-ships the runtime. |
| conda constructor / pixi | No gain | Heavier than `uv`; no signing story found. |
| Pinokio | No | A hobbyist launcher, not our own app. |
| Existing PyApp + MSI | Finish for Windows | Needs a wheel index and signing. |
| **Tray shell + first-run `uv sync --locked`** | **Recommended (not yet decided)** | Small signed shell (Tauri), the platform's own wheels at install time (MLX on Mac, CUDA torch on Windows), Tauri updater from GitHub Releases. Same pattern as ESPHome Desktop ([repo](https://github.com/esphome/esphome-desktop)) and AMD GAIA's installer plan ([plan](https://amd-gaia.ai/docs/plans/desktop-installer)). |

```mermaid
flowchart TD
  r["GitHub Release<br/>wheel + uv.lock + models.lock.json"] --> s["Signed tray app<br/>Mac DMG / Windows installer"]
  s --> f["First run: uv sync --locked<br/>stark-translate setup with progress, disk check, resume"]
  f --> d["stark-translate doctor"]
  d --> o["Operator page opens<br/>login item / tray Start"]
  s --> u["Tauri updater checks Releases"]
  u --> f
```

Open decision for Willem: a new tray shell needs Rust/Tauri skills and one more
codebase; finishing PyApp + MSI (Windows) and launchd plus a signed launcher
(Mac) reuses what exists but has no updater on the Mac. Both need the wheel on
GitHub Releases first, so step 1 below is the same either way.

## Signing (Willem approved paid signing, 2026-12-08)

| Platform | Route | Cost (lead unless marked) | Open question |
| --- | --- | --- | --- |
| macOS | Apple Developer Program, Developer ID + notarization; hardened runtime with `com.apple.security.device.audio-input` and `NSMicrophoneUsageDescription` on the process that opens the microphone | $99 per year, or $0 with the nonprofit fee waiver (eligibility checked; Developer ID coverage not stated on the page) | Ask Apple whether the waiver covers Developer ID; D-U-N-S number for the organization. |
| Windows | Azure Artifact Signing (about $10 per month, [Microsoft Learn](https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/code-signing-options)) or an OV certificate ($150–300 per year) | see left | Organization validation rules for a church. |
| Not available | SignPath Foundation (requires an OSI license; this repository is proprietary) | — | — |

Homebrew casks must pass Gatekeeper since 2026-09-01 (lead), so a cask also
needs notarization.

## Staged plan

1. Wheels and `uv.lock` on GitHub Releases (private index; PyPI stays off) —
   unblocks PyApp too.
2. Mac tray app, Developer ID signed and notarized, first-run bootstrap and
   login item.
3. Windows installer from the same shell, signed; CUDA torch wheels at first
   run.
4. Docker re-scope (server option only).

Backlog: `volunteer-installer`, `code-signing`, `docker-scope-cuda`; existing
`windows-msi-bootstrap`, `pypi-publication`.

## Not verified

- Apple waiver coverage of Developer ID; Azure eligibility for the organization.
- Microphone permission when a Tauri shell starts a Python child (which process
  macOS asks for).
- NVIDIA CUDA DLL redistribution terms if an installer bundles them.
- Real install size of the locked Mac and Windows environments.
