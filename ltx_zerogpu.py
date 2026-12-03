"""Client for the official Lightricks LTX-2.5 ZeroGPU Space.

Uses the Space's public Gradio queue API. Shared GPU availability and quota
are best-effort; successful submission is not proof of successful generation.
"""
import json
import random
import time
from urllib.parse import quote, urljoin, urlparse

import requests

SPACE_URL = "https://lightricks-ltx-2-5.hf.space"
API_NAME = "run"
MAX_VIDEO_BYTES = 100 * 1024 * 1024


class _TransientQueueError(RuntimeError):
    """The Space queue returned an empty error event; a fresh submission may work."""



def _progress(callback, value, stage):
    if callback:
        callback(value, stage)


def _video_dimensions(aspect_ratio):
    # LTX-2.5 requires dimensions divisible by 64.
    # Use the smallest supported /64-grid dimensions to reduce ZeroGPU
    # reservation. These are 512px short-side test presets.
    if aspect_ratio == "16:9":
        return 512, 768  # height, width
    if aspect_ratio == "1:1":
        return 512, 512
    return 768, 512  # height, width


def _read_completed_event(response, progress_callback=None):
    event_name = None
    for raw_line in response.iter_lines():
        if not raw_line:
            continue
        line = raw_line.decode("utf-8", errors="replace").strip() if isinstance(raw_line, bytes) else str(raw_line).strip()
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            payload_text = line.split(":", 1)[1].strip()
            if event_name == "error":
                detail = payload_text or "(empty error payload)"
                try:
                    decoded = json.loads(detail)
                except (TypeError, json.JSONDecodeError):
                    decoded = detail
                if decoded is None or decoded == "null":
                    raise _TransientQueueError(
                        "The public LTX-2.5 ZeroGPU queue failed before returning an error "
                        "message. This is an upstream Space/queue failure, not a prompt "
                        "validation error. No video was generated; check the public Space "
                        "status and retry only after it is available."
                    )
                if isinstance(decoded, dict):
                    detail = decoded.get("message") or decoded.get("error") or str(decoded)
                else:
                    detail = str(decoded)
                detail_text = str(detail)
                quota_match = re.search(r"exceeded your zerogpu quota\\s*\\((\\d+)s requested vs\\.\\s*(\\d+)s left\\)\\.\\s*try again in\\s*([0-9:]+)", detail_text, re.IGNORECASE)
                if quota_match:
                    requested_s, remaining_s, retry_after = quota_match.groups()
                    raise RuntimeError(
                        f"ZeroGPU daily quota is insufficient: LTX-2.5 requested {requested_s}s, "
                        f"but only {remaining_s}s remain. Hugging Face says to retry in {retry_after}. "
                        "The official Space reserves at least 120 seconds per request on its current "
                        "xlarge configuration. CineForge already requests a 1-second clip; the "
                        "reservation is controlled by the hosted Space and cannot be reduced here. "
                        "No video was generated. Wait for the provider's retry window."
                    )
                if "requested gpu duration" in detail_text.lower() and "maximum allowed" in detail_text.lower():
                    raise RuntimeError(
                        "Hugging Face ZeroGPU rejected this request because the Space estimates "
                        "that it needs more GPU time than the maximum allowed for this visitor "
                        "in a single request. This is a per-request duration cap, not the daily "
                        "quota, so waiting for the daily quota reset will not fix it. CineForge "
                        "already sends the shortest supported 1-second clip at its minimum "
                        "configured dimensions. The public Space does not expose a client-side "
                        "setting to lower its internal GPU reservation. No video was generated. "
                        "CineForge will not substitute an illustrated video for a realistic one."
                    )
                raise RuntimeError(f"LTX-2.5 Space queue error: {detail_text[:900]}")
            if event_name == "complete":
                try:
                    return json.loads(payload_text)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"LTX-2.5 returned invalid completion data: {payload_text[:300]}") from exc
            if event_name in ("generating", "heartbeat"):
                _progress(progress_callback, 55, "LTX-2.5 is generating your sample")
            event_name = None
    raise RuntimeError("LTX-2.5 Space closed the queue stream without a completion event.")


def _resolve_video_url(file_info):
    if isinstance(file_info, dict):
        nested = file_info.get("video")
        if isinstance(nested, (dict, str)):
            file_info = nested
    if isinstance(file_info, str):
        raw = file_info
        url = raw if raw.startswith(("http://", "https://")) else urljoin(SPACE_URL + "/", "gradio_api/file=" + quote(raw, safe="/"))
    elif isinstance(file_info, dict):
        raw_url = file_info.get("url")
        raw_path = file_info.get("path")
        if raw_url:
            url = urljoin(SPACE_URL + "/", raw_url)
        elif raw_path:
            url = urljoin(SPACE_URL + "/", "gradio_api/file=" + quote(str(raw_path), safe="/"))
        else:
            raise RuntimeError(f"LTX-2.5 completed without a downloadable video file: {str(file_info)[:300]}")
    else:
        raise RuntimeError("LTX-2.5 did not return a video file. The Space may have failed during GPU inference or returned an empty output.")
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not (host == "hf.space" or host.endswith(".hf.space") or host == "huggingface.co" or host.endswith(".huggingface.co")):
        raise RuntimeError("LTX-2.5 returned an unexpected video download host.")
    return url


def generate_ltx_video(prompt, duration=3, aspect_ratio="9:16", progress_callback=None):
    prompt = (prompt or "").strip()
    if not prompt:
        raise RuntimeError("Prompt is required.")

    # Free ZeroGPU rejected the former 5s / 832px request at 272s.
    # Use the minimum supported clip and dimensions for a low-quota smoke test.
    # This is a real model-generated clip, but intentionally only 1 second.
    duration = 1.0
    duration = round(duration * 2) / 2
    height, width = _video_dimensions(aspect_ratio)
    seed = random.randint(0, 2**31 - 1)

    # Verified against Lightricks/LTX-2.5/app.py:
    # run(prompt, image_path, height, width, duration_s, seed, decoder,
    #     auto_len, randomize_seed, do_enhance)
    # Disable remote prompt enhancement to avoid a second external queue.
    data = [prompt, None, height, width, duration, seed, "conv", False, True, False]
    submit_url = f"{SPACE_URL}/gradio_api/call/{API_NAME}"

    # A null Gradio error event means the upstream queue died before it could
    # report a model error. Retry once with a NEW event ID; never reuse a dead
    # queue event or loop indefinitely.
    payload = None
    for attempt in range(2):
        _progress(progress_callback, 8, "Submitting to the official LTX-2.5 ZeroGPU queue")
        try:
            try:
                submitted = requests.post(
                    submit_url,
                    json={"data": data},
                    headers={"Accept": "application/json"},
                    timeout=(15, 60),
                )
            except requests.RequestException as exc:
                raise RuntimeError(f"Could not reach the official LTX-2.5 Space: {exc}") from exc
            if submitted.status_code >= 400:
                raise RuntimeError(f"LTX-2.5 rejected the request (HTTP {submitted.status_code}): {submitted.text[:700]}")
            try:
                submit_data = submitted.json()
            except ValueError as exc:
                raise RuntimeError(f"LTX-2.5 returned a non-JSON queue response (HTTP {submitted.status_code}): {submitted.text[:300]}") from exc
            event_id = submit_data.get("event_id") if isinstance(submit_data, dict) else None
            if not event_id:
                raise RuntimeError(f"LTX-2.5 did not return a queue event ID: {str(submit_data)[:500]}")

            _progress(progress_callback, 18, "Waiting for shared ZeroGPU capacity")
            try:
                with requests.get(
                    f"{submit_url}/{event_id}",
                    headers={"Accept": "text/event-stream"},
                    stream=True,
                    timeout=(20, 600),
                ) as response:
                    if response.status_code >= 400:
                        body = response.text[:700]
                        raise RuntimeError(f"LTX-2.5 queue polling failed (HTTP {response.status_code}): {body}")
                    payload = _read_completed_event(response, progress_callback)
                break
            except requests.RequestException as exc:
                raise RuntimeError(f"Connection lost while waiting for LTX-2.5: {exc}") from exc
        except _TransientQueueError as exc:
            if attempt == 1:
                raise RuntimeError(
                    "The LTX-2.5 public queue failed twice, including one automatic retry. "
                    "No MP4 was generated. The upstream Space must recover before CineForge can retry."
                ) from exc
            _progress(progress_callback, 12, "Queue returned an empty error; retrying once with a fresh request")
            time.sleep(3)

    # Gradio returns [video_output, enhanced_prompt, seed, length].
    # Detect an empty video result before attempting to download it.
    if not isinstance(payload, list) or not payload:
        raise RuntimeError(f"LTX-2.5 returned an unexpected result structure: {str(payload)[:500]}")
    if payload[0] is None:
        raise RuntimeError("LTX-2.5 accepted the job but returned no video file. Its GPU inference likely failed or timed out; check the public Space status and try again later.")
    video_url = _resolve_video_url(payload[0])

    _progress(progress_callback, 88, "Downloading and validating the generated MP4")
    try:
        with requests.get(video_url, stream=True, timeout=(20, 180)) as response:
            response.raise_for_status()
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > MAX_VIDEO_BYTES:
                raise RuntimeError("Generated video exceeds CineForge's 100 MB limit.")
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
        raise RuntimeError(f"Could not download the LTX-2.5 video: {exc}") from exc

    if len(video_bytes) < 100 or b"ftyp" not in video_bytes[:64]:
        raise RuntimeError("LTX-2.5 output failed MP4 container validation.")
    _progress(progress_callback, 96, "MP4 validation passed")
    return video_bytes
