"""Client for the public Wan 2.2 Remix SFW Hugging Face Space.

Uses the documented Gradio queue API. This is a shared community ZeroGPU
demo; availability, queue time and free quota are not guaranteed.
"""
import json
import random
from urllib.parse import quote, urljoin, urlparse

import requests

SPACE_URL = "https://mastap-wan22-remix-sfw-t2v.hf.space"
API_NAME = "generate_video"
MAX_VIDEO_BYTES = 100 * 1024 * 1024


def _progress(callback, value, stage):
    if callback:
        callback(value, stage)


def _resolve_video_url(file_info):
    if isinstance(file_info, dict):
        nested = file_info.get("video")
        if isinstance(nested, (dict, str)):
            file_info = nested
    if isinstance(file_info, str):
        if file_info.startswith(("http://", "https://")):
            url = file_info
        else:
            url = urljoin(SPACE_URL + "/", "gradio_api/file=" + quote(file_info, safe="/"))
    elif isinstance(file_info, dict):
        raw_url = file_info.get("url")
        raw_path = file_info.get("path")
        if raw_url:
            url = urljoin(SPACE_URL + "/", raw_url)
        elif raw_path:
            url = urljoin(SPACE_URL + "/", "gradio_api/file=" + quote(str(raw_path), safe="/"))
        else:
            raise RuntimeError("Wan 2.2 completed without a downloadable video file.")
    else:
        raise RuntimeError("Wan 2.2 did not return a video file.")
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not (host == "hf.space" or host.endswith(".hf.space") or host.endswith(".huggingface.co")):
        raise RuntimeError("Wan 2.2 returned an unexpected video download host.")
    return url


def _parse_completion(response, progress_callback):
    event_name = None
    for raw_line in response.iter_lines():
        if not raw_line:
            continue
        line = raw_line.decode("utf-8", errors="replace").strip() if isinstance(raw_line, bytes) else str(raw_line).strip()
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            body = line.split(":", 1)[1].strip()
            if event_name == "error":
                try:
                    detail = json.loads(body)
                except json.JSONDecodeError:
                    detail = body
                raise RuntimeError(f"Wan 2.2 Space queue error: {str(detail)[:800]}")
            if event_name == "complete":
                try:
                    return json.loads(body)
                except json.JSONDecodeError as exc:
                    raise RuntimeError("Wan 2.2 returned invalid completion data.") from exc
            if event_name in ("generating", "heartbeat"):
                _progress(progress_callback, 55, "Wan 2.2 is generating your video")
            event_name = None
    raise RuntimeError("Wan 2.2 Space closed the queue stream without a completion event.")


def generate_wan22_video(prompt, duration=3, progress_callback=None):
    prompt = (prompt or "").strip()
    if not prompt:
        raise RuntimeError("Prompt is required.")
    # The Space supports 1–5 seconds. It renders at 832x480 and 16 fps.
    seconds = max(1.0, min(float(duration), 5.0))
    seed = random.randint(0, 2**31 - 1)
    # Published Gradio signature:
    # generate_video(prompt, negative_prompt, seconds, steps,
    #                guidance_scale, seed, randomize_seed)
    data = [prompt, "", seconds, 8, 1.0, seed, True]
    submit_url = f"{SPACE_URL}/gradio_api/call/{API_NAME}"
    _progress(progress_callback, 8, "Submitting prompt to the Wan 2.2 Hugging Face Space")
    try:
        submitted = requests.post(
            submit_url, json={"data": data},
            headers={"Accept": "application/json"}, timeout=(20, 90)
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not reach the Wan 2.2 Space: {exc}") from exc
    if submitted.status_code >= 400:
        raise RuntimeError(f"Wan 2.2 rejected the request (HTTP {submitted.status_code}): {submitted.text[:700]}")
    try:
        submit_data = submitted.json()
    except ValueError as exc:
        raise RuntimeError("Wan 2.2 returned a non-JSON queue response.") from exc
    event_id = submit_data.get("event_id") if isinstance(submit_data, dict) else None
    if not event_id:
        raise RuntimeError(f"Wan 2.2 did not return a queue event ID: {str(submit_data)[:400]}")
    _progress(progress_callback, 18, "Waiting for shared Hugging Face GPU capacity")
    try:
        with requests.get(
            f"{submit_url}/{event_id}",
            headers={"Accept": "text/event-stream"},
            stream=True, timeout=(20, 900)
        ) as response:
            if response.status_code >= 400:
                raise RuntimeError(f"Wan 2.2 queue polling failed (HTTP {response.status_code}): {response.text[:500]}")
            result = _parse_completion(response, progress_callback)
    except requests.RequestException as exc:
        raise RuntimeError(f"Connection lost while waiting for Wan 2.2: {exc}") from exc
    if not isinstance(result, list) or not result or result[0] is None:
        raise RuntimeError(f"Wan 2.2 returned no video: {str(result)[:500]}")
    video_url = _resolve_video_url(result[0])
    _progress(progress_callback, 88, "Downloading generated MP4")
    try:
        with requests.get(video_url, stream=True, timeout=(20, 180)) as response:
            response.raise_for_status()
            chunks, total = [], 0
            for chunk in response.iter_content(chunk_size=256 * 1024):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_VIDEO_BYTES:
                    raise RuntimeError("Generated video exceeds CineForge's 100 MB limit.")
                chunks.append(chunk)
            video_bytes = b"".join(chunks)
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not download the Wan 2.2 video: {exc}") from exc
    if len(video_bytes) < 100 or b"ftyp" not in video_bytes[:64]:
        raise RuntimeError("Wan 2.2 output failed MP4 container validation.")
    _progress(progress_callback, 96, "MP4 validation passed")
    return video_bytes
