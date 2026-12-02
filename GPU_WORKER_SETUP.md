# CineForge self-hosted GPU worker

## What this adds

The CineForge web app contains a **GPU Worker** panel. It can authenticate to the API, show worker heartbeat status, and enable or pause job claiming. The GPU process runs `gpu_worker.py` on a separate CUDA-capable host; the panel is the in-app control surface, not a way to turn Render's CPU instance into a GPU.

## Configure the API (Render)

Add `CINEFORGE_FREE_GPU_BRIDGE_TOKEN` as a secret environment variable on the CineForge Render service. Use a long random token and keep it private. Redeploy the API after setting it. Do not put this token in frontend source code.

## Prepare a compatible GPU host

Use a Linux host with an NVIDIA GPU, working CUDA drivers, and enough GPU memory for the selected model. Install Python 3.10 or 3.11, clone this repository, then install the worker requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-worker.txt
```

Set the same bridge token on the GPU host, plus the public CineForge API URL:

```bash
export CINEFORGE_API_URL=https://cineforge-semj.onrender.com
export CINEFORGE_FREE_GPU_BRIDGE_TOKEN='same-secret-configured-on-render'
export CINEFORGE_MODEL_ID=THUDM/CogVideoX-2b
python gpu_worker.py
```

Keep that process running. Open CineForge, go to **GPU Worker**, enter the bridge token, connect, and choose **Start processing**. New jobs will then be claimed by the GPU process. Choose **Pause processing** to stop it claiming new jobs; a render already in progress may finish.

## Verification

`/bridge/status` reports the worker heartbeat and processing toggle. A queued job is not proof of generation. Verification requires a job to reach `completed`, a non-empty MP4 to be returned from `/jobs/{job_id}/video`, and the file to play successfully.

## Important limitations

- A compatible GPU host and model download are required. Availability and cost depend on the host; check with a parent or guardian before creating any paid account or enabling billing.
- The first model load can take time and requires substantial disk space, RAM, and GPU memory.
- This worker currently uses the CogVideoX Diffusers pipeline. It is not a guaranteed fit for every GPU or driver combination.
- Render's current free CPU instance remains the API/UI host only; it does not perform video inference.