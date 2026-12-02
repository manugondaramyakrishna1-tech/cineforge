"""Client for the public Lightricks LTX Video ZeroGPU Space.

This uses the Space's public Gradio queue API, not Hugging Face Inference
Providers. Availability and anonymous shared quota are best-effort.
"""
import json
import random
from urllib.parse import quote, urljoin, urlparse

import requests

SPACE_URL = "https://lightricks-ltx-video-distilled.hf.space"
API_NAME = "text_to_video"
MAX_VIDEO_BYTES = 100 * 1024 * 1024


def _progress(callback, value, stage):
    if callback:
        callback(value, stage)


def _video_dimensions(aspect_ratio):
    if aspect_ratio == "16:9":
        return 512, 896
    if aspect_ratio == "1:1":
        return 704, 704
    return 896, 512


def _read_completed_event(response, progress_callback=None):
    event_name = None
    for raw_line in response.iter_lines():
        if not raw_line:
            continue
        if isinstance(raw_line, bytes):
            line = raw_line.decode("utf-8", errors="replace").strip()
        else:
            line = str(raw_line).strip()
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            payload_text = line.split(":", 1)[1].strip()
            if event_name == "error":
                raise RuntimeError(f"LTX ZeroGPU generation failed: {payload_text[:900]}")
            if event_name == "complete":
                try:
                    return json.loads(payload_text)
                except json.JSONDecodeError as exc:
                    raise RuntimeError("LTX Space returned invalid completion data.") from exc
            if event_name in ("generating", "heartbeat"):
                _progress(progress_callback, 55, "LTX Video is generating your sample")
    raise RuntimeError("LTX Space closed the queue stream before returning a completed video.")


def _resolve_video_url(file_info):
    if isinstance(file_info, str):
        raw = file_info
        if raw.startswith("http://") or raw.startswith("https://"):
            url = raw
        else:
            url = urljoin(SPACE_URL + "/", "gradio_api/file=" + quote(raw, safe="/"))
    elif isinstance(file_info, dict):
        raw_url = file_info.get("url")
        raw_path = file_info.get("path")
        if raw_url:
            url = urljoin(SPACE_URL + "/", raw_url)
        elif raw_path:
            url = urljoin(SPACE_URL + "/", "gradio_api/file=" + quote(str(raw_path), safe="/"))
        else:
            raise RuntimeError("LTX Space completed but returned no downloadable video URL.")
    else:
        raise RuntimeError("LTX Space returned an unsupported video result.")
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not (
        host == "hf.space"
        or host.endswith(".hf.space")
        or host == "huggingface.co"
        or host.endswith(".huggingface.co")
    ):
        raise RuntimeError("LTX Space returned an unexpected video download host.")
    return url


def generate_ltx_video(prompt, duration=3, aspect_ratio="9:16", progress_callback=None):
    prompt = (prompt or "").strip()
    if not prompt:
        raise RuntimeError("Prompt is required.")

    # The public Space accepts 0.3–8.5 seconds. CineForge uses short test
    # durations to fit the shared free GPU quota.
    duration = max(0.3, min(float(duration or 3), 8.0))
    height, width = _video_dimensions(aspect_ratio)
    seed = random.randint(0, 2**32 - 1)

    # Positional values follow the current official Space handler signature:
    # prompt, negative_prompt, image_path, video_path, height, width, mode,
    # duration, frames_to_use, seed, randomize_seed, guidance_scale,
    # improve_texture.
    data = [
        prompt,
        "worst quality, blurry, distorted, watermark, inconsistent motion",
        None,
        None,
        height,
        width,
        "text-to-video",
        duration,
        9,
        seed,
        True,
        1.0,
        False,
    ]
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    submit_url = f"{SPACE_URL}/gradio_api/call/{API_NAME}"
    _progress(progress_callback, 8, "Submitting to the public LTX ZeroGPU queue")
    try:
        submitted = requests.post(
            submit_url, json={"data": data}, headers=headers, timeout=(15, 60)
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not reach the LTX public Space: {exc}") from exc
    if submitted.status_code >= 400:
        raise RuntimeError(
            f"LTX public Space rejected the request (HTTP {submitted.status_code}): "
            f"{submitted.text[:700]}"
        )
    try:
        event_id = submitted.json().get("event_id")
    except ValueError as exc:
        raise RuntimeError("LTX Space returned an invalid queue response.") from exc
    if not event_id:
        raise RuntimeError("LTX Space did not return a queue event ID.")

    _progress(progress_callback, 18, "Waiting for shared GPU capacity")
    result_url = f"{submit_url}/{event_id}"
    try:
        with requests.get(
            result_url,
            headers={"Accept": "text/event-stream"},
            stream=True,
            timeout=(20, 600),
        ) as result_response:
            if result_response.status_code >= 400:
                raise RuntimeError(
                    f"LTX queue polling failed (HTTP {result_response.status_code}): "
                    f"{result_response.text[:700]}"
                )
            payload = _read_completed_event(result_response, progress_callback)
    except requests.RequestException as exc:
        raise RuntimeError(f"Lost connection while waiting for LTX video: {exc}") from exc

    if not isinstance(payload, list) or not payload:
        raise RuntimeError("LTX Space returned an empty video result.")
    video_url = _resolve_video_url(payload[0])
    _progress(progress_callback, 88, "Downloading and validating the generated MP4")
    try:
        with requests.get(video_url, stream=True, timeout=(20, 180)) as video_response:
            video_response.raise_for_status()
            content_length = video_response.headers.get("Content-Length")
            if content_length and int(content_length) > MAX_VIDEO_BYTES:
                raise RuntimeError("Generated video exceeds CineForge's 100 MB limit.")
            chunks = []
            total = 0
            for chunk in video_response.iter_content(chunk_size=1024 * 256):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_VIDEO_BYTES:
                    raise RuntimeError("Generated video exceeds CineForge's 100 MB limit.")
                chunks.append(chunk)
            video_bytes = b"".join(chunks)
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not download the generated LTX video: {exc}") from exc

    if len(video_bytes) < 100 or b"ftyp" not in video_bytes[:64]:
        raise RuntimeError("LTX Space output did not pass MP4 container validation.")
    _progress(progress_callback, 96, "MP4 validation passed")
    return video_bytes
