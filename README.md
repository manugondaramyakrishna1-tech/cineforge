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
