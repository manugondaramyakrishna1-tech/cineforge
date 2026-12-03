# CineForge — Cloud GPU Model Pipeline

Python text-to-video generation with PyTorch, Hugging Face Diffusers and CogVideoX-2B.

## Free GPU mode
See [FREE_GPU_MODE.md](FREE_GPU_MODE.md) and [free_gpu_notebook.py](free_gpu_notebook.py) for manual notebook-based generation on free GPU sessions where available. These sessions are temporary and do not provide a persistent public API.

## GPU verification
`python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU not detected')"`

Default model: `THUDM/CogVideoX-2b`. Review the model card and license before use. No Actions workflow is added or triggered.


## Managed generation (no user-operated worker)

CineForge can submit video jobs to a compatible managed inference endpoint from its server. The mobile app does not require a separate worker screen or notebook.

Configure these server-side environment variables on the hosting service:

- `HF_ENDPOINT_URL`: endpoint URL that accepts the configured video-generation request and returns MP4 bytes (or JSON with `video_base64` / `video`).
- `HF_TOKEN`: optional bearer token for endpoint authentication; keep it as a secret and never put it in the mobile app.

The endpoint must support video generation and the request parameters used by CineForge. A generic Hugging Face serverless endpoint is not guaranteed to support this video model; a compatible managed endpoint may have usage costs. CineForge does not automatically create or pay for compute. Without a configured endpoint or compatible local GPU, generation remains unavailable.


## Local AI video generation (CogVideoX-2B)

CineForge now has a local video-job adapter that uses the existing `model_pipeline.py` implementation. It loads `THUDM/CogVideoX-2b` in the same Python process as the CineForge API; it does not call Agnes or another hosted video API.

**Hardware requirement:** run the CineForge API on a compatible NVIDIA CUDA GPU host with enough GPU memory for CogVideoX-2B and its inference/offload configuration. A CPU-only Render Free instance cannot run this model. The local adapter deliberately returns an unavailable error when CUDA is not detected; it does not silently substitute illustrated scenes.

On the CUDA host:

1. Install the normal API dependencies: `pip install -r requirements-api.txt`.
2. Install the optional video dependencies: `pip install -r requirements-video-gpu.txt`. Make sure the installed PyTorch build matches the host's NVIDIA driver/CUDA runtime.
3. Set these server environment variables:
   - `CINEFORGE_VIDEO_PROVIDER=local_cogvideox`
   - `CINEFORGE_RUNTIME=self_hosted`
   - `CINEFORGE_MODEL_ID=THUDM/CogVideoX-2b`
4. Start the normal CineForge API process: `uvicorn api:app --host 0.0.0.0 --port 8000`.
5. Check `/runtime/diagnostics` for CUDA detection, then submit a short test job. The first request downloads model weights and may take time. A successful MP4 job is required before generation can be called verified.

This is local inference on the machine running the CineForge API, not inference on the Android handset. The app remains the UI and sends jobs to that API. No separate worker process is required. Review the model card and license before deploying or distributing model weights. Availability of a compatible GPU and its operating cost are separate from CineForge software.
