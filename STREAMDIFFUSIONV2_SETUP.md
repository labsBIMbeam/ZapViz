# StreamDiffusionV2 Setup

This setup keeps the heavy model files outside the Docker image. The same image runs
locally, on Vast.ai, and on Cast.ai if `/models` contains this layout:

```text
/models/
  wan_models/
    Wan2.1-T2V-1.3B/
    Wan2.1-T2V-14B/              # optional remote quality profile
  ckpts/
    wan_causal_dmd_v2v/
      model.pt
    wan_causal_dmd_v2v_14b/       # optional remote quality profile
      model.pt
    taew2_1.pth
```

## Runtime Profiles

| Profile | Model files | Env | Target |
| --- | --- | --- | --- |
| `fast` | `1.3B` + `v2v` | `STEP=1 USE_TAEHV=1` | Lowest latency local test |
| `balanced` | `1.3B` + `v2v` | `STEP=2 USE_TAEHV=1` | Default party visuals |
| `quality14b` | `14B` + `v2v_14b` | `STEP=2 USE_TAEHV=1` | Remote GPU only |

The local laptop should start with `balanced`. The `quality14b` profile is for a
larger remote GPU after the core V2 path is proven.

Observed local result on the RTX 4080 Laptop GPU with 12 GiB VRAM: the V2 worker
loads from WSL ext4 storage, then fails while moving the pipeline to CUDA with
`CUDA driver error: out of memory`. Treat 12 GiB VRAM as insufficient for the
upstream StreamDiffusionV2 web demo. Use a remote GPU with at least 16 GiB VRAM;
24 GiB is the safer target for the live setup.

## Local Build And Run

The first download can stay on Windows, but V2 should run from WSL ext4 storage.
Mounting the large Wan/T5 files from `/mnt/g` can block in WSL `p9_client_rpc`
and prevent the demo worker from becoming ready.

The recommended local runtime model root is:

```text
/home/flx/StreamDiffusionV2
```

Copy from the Windows cache once:

```powershell
wsl -d Ubuntu -- bash -lc "mkdir -p /home/flx/StreamDiffusionV2 && \
  cp -a /mnt/g/Tools/StreamDiffusionV2/wan_models /home/flx/StreamDiffusionV2/ && \
  cp -a /mnt/g/Tools/StreamDiffusionV2/ckpts /home/flx/StreamDiffusionV2/"
```

The Windows cache path is:

```powershell
G:\Tools\StreamDiffusionV2
```

Build and start the default profile:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_streamdiffusionv2_local.ps1 `
  -Build `
  -Profile balanced `
  -ModelsRoot /home/flx/StreamDiffusionV2 `
  -Port 7863 `
  -Attached
```

Start without rebuilding:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_streamdiffusionv2_local.ps1 `
  -Profile fast `
  -ModelsRoot /home/flx/StreamDiffusionV2 `
  -Port 7863 `
  -Attached
```

Follow logs:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_streamdiffusionv2_local.ps1 `
  -Profile balanced `
  -ModelsRoot /home/flx/StreamDiffusionV2 `
  -Port 7863 `
  -Attached
```

The V2 demo is then available at:

```text
http://localhost:7863
```

On WSL, use `-Attached`. It runs the Docker container in a hidden attached WSL
process and writes logs to `logs\streamdiffusionv2.log`. Detached Docker
containers can die when the WSL distro shuts down after the command returns.

The local script also sets Docker `--shm-size 16g`; keep this for PyTorch worker
processes. On Kubernetes the Cast.ai template mounts a 16 GiB memory-backed
`/dev/shm` volume for the same reason.

The script limits Torch Inductor compile workers to avoid blowing up laptop RAM:
`TORCHINDUCTOR_COMPILE_THREADS=2`, `OMP_NUM_THREADS=4`, and `MKL_NUM_THREADS=4`.
It also raises the upstream demo worker startup timeout to 900 seconds because
the first laptop compile can exceed the upstream 180 second default.

If the container exits with `OOMKilled=true`, the issue is host/WSL RAM, not the
model mount. On this laptop WSL exposed only about 15 GiB RAM during the first
V2 startup test. Set a larger WSL limit before testing locally:

```powershell
@"
[wsl2]
memory=24GB
swap=32GB
"@ | Set-Content $env:USERPROFILE\.wslconfig

wsl --shutdown
```

After Docker Desktop/WSL restarts, rerun the local start command.

ZapViz should keep using the visual server on port `5001`. Once V2 is stable,
point `STREAM_URL` at the V2 server or add a V2 adapter for its WebSocket API.

## Model Download

The core local set is already enough for `fast` and `balanced`:

```powershell
.\.venv\Scripts\python.exe .\scripts\download_streamdiffusionv2_models.py `
  --models-root G:\Tools\StreamDiffusionV2 `
  --profile core
```

The remote-quality set is much larger:

```powershell
.\.venv\Scripts\python.exe .\scripts\download_streamdiffusionv2_models.py `
  --models-root G:\Tools\StreamDiffusionV2 `
  --profile quality14b
```

Use `--profile all` only on a machine with enough disk and network time.

## Cast.ai Deployment Shape

Cast.ai is Kubernetes. The portable contract is:

- same Docker image
- same `/models` layout on a PVC
- one NVIDIA GPU requested with `nvidia.com/gpu: "1"`
- service exposes port `7860` inside the cluster

Apply the template after replacing the image name:

```bash
kubectl apply -f deploy/castai/streamdiffusionv2.yaml
kubectl logs -f job/streamdiffusionv2-model-download
kubectl rollout status deployment/streamdiffusionv2
```

The deployment template defaults to the `balanced` profile. For `quality14b`,
change `MODEL_PROFILE` in the download job to `quality14b`, set
`MODEL_TYPE=T2V-14B`, increase the PVC size, and use a GPU node with enough VRAM.

## Remote/Vast.ai Shape

Use `deploy/vastai/README.md` for the Vast.ai flow. The important details are:

- publish the immutable image to a registry first
- use a 24 GiB VRAM GPU for the web demo
- mount/download models under `/workspace/StreamDiffusionV2`
- expose internal port `7860`

For any single Docker GPU host:

```bash
docker run --rm -d \
  --name streamdiffusionv2 \
  --gpus all \
  --shm-size 16g \
  -p 7860:7860 \
  -v /path/to/StreamDiffusionV2-models:/models:ro \
  -e MODEL_TYPE=T2V-1.3B \
  -e STEP=1 \
  -e USE_TAEHV=1 \
  -e STARTUP_TIMEOUT_SECONDS=900 \
  -e TORCHINDUCTOR_COMPILE_THREADS=2 \
  ghcr.io/your-org/zapviz-streamdiffusionv2:latest \
  demo
```

Keep the image immutable and move only `/models` between machines. That is the
part that makes local, Vast.ai, and Cast.ai use the same runtime contract.
