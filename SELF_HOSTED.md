# CineForge self-hosted GPU runtime

This is the native self-hosted deployment path. It does not use a hosted inference provider router.

## Requirements
- Linux host with an NVIDIA GPU and compatible driver.
- Docker and NVIDIA Container Toolkit configured so Docker can access the GPU.
- Enough GPU memory and disk space for the selected model and its dependencies.

## Start
1. From the repository root, build and launch: `docker compose -f docker-compose.cuda.yml up --build`.
2. Visit `http://localhost:8000/health` and `/runtime/diagnostics`.
3. Submit a generation job through the existing CineForge API after the runtime reports CUDA available.
4. A job is not considered verified until a real generated video is checked and played.

The first run downloads model files into the persistent model-cache volume. The Render free CPU instance is not suitable for this deployment. Do not expose this API publicly without adding authentication, request limits and appropriate network controls.
