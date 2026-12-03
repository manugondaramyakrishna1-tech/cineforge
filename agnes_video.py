"""Agnes AI Video 2.5 Flash asynchronous text-to-video provider."""
import logging
import os
import time
from urllib.parse import urlencode

import requests

logger = logging.getLogger("cineforge.agnes")

MODEL = os.getenv("AGNES_VIDEO_MODEL", "agnes-video-2.5-flash").strip() or "agnes-video-2.5-flash"
BASE_URL = os.getenv("AGNES_BASE_URL", "https://apihub.agnes-ai.com").rstrip("/")


def _api_root():
    return BASE_URL if BASE_URL.endswith("/v1") else BASE_URL + "/v1"


def _host_root():
    return BASE_URL[:-3] if BASE_URL.endswith("/v1") else BASE_URL


def configuration_status():
    return {
        "configured": bool(os.getenv("AGNES_API_KEY", "").strip()),
        "model": MODEL,
        "base_url": BASE_URL,
    }


def generate_agnes_video(prompt, duration=5, aspect_ratio="16:9", resolution="720p", progress_callback=None):
    """Create an Agnes task, poll by video_id, download and validate the MP4."""
    api_key = os.getenv("AGNES_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Agnes is selected but AGNES_API_KEY is not configured in the server environment.")

    try:
        seconds = int(float(duration))
    except (TypeError, ValueError):
        raise RuntimeError("Agnes video duration must be a whole number from 4 to 12 seconds.")
    if seconds < 4 or seconds > 12:
        raise RuntimeError("Agnes Video 2.5 Flash supports clips from 4 to 12 seconds.")
    if str(resolution).lower() not in ("720p", "720"):
        raise RuntimeError("Agnes Video 2.5 Flash currently supports 720P only. Select 720p.")
    ratio = str(aspect_ratio or "16:9").strip()
    if ratio not in ("21:9", "16:9", "4:3", "1:1", "3:4", "9:16"):
        raise RuntimeError("Agnes does not support the requested aspect ratio.")

    prompt = str(prompt or "").strip()
    if not prompt:
        raise RuntimeError("A non-empty prompt is required for Agnes video generation.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "mode": "text",
        "seconds": str(seconds),
        "size": "720P",
        "aspect_ratio": ratio,
        "n": 1,
    }

    response = None
    submitted = None
    # Agnes may reject admission with a video_queue_full JSON envelope. This is
    # a transient capacity response and no video task is created, so retry it
    # serially with a bounded wait rather than failing after the first response.
    max_submit_attempts = 15
    retry_delay_seconds = 20
    for attempt in range(max_submit_attempts):
        try:
            response = requests.post(
                f"{_api_root()}/videos",
                headers=headers,
                json=payload,
                timeout=(15, 90),
            )
        except requests.RequestException as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            # A timeout with no HTTP response is ambiguous: the provider may
            # have accepted the task. Do not resubmit and risk duplicate videos.
            if status_code is None:
                raise RuntimeError(
                    "Agnes submission outcome is unknown because the connection ended before an HTTP response. "
                    "Check provider task history before retrying to avoid duplicate generation."
                ) from exc
            if status_code not in (429, 500, 502, 503, 504) or attempt == max_submit_attempts - 1:
                detail = getattr(getattr(exc, "response", None), "text", "") or str(exc)
                raise RuntimeError(f"Agnes video task submission failed: {detail[:500]}") from exc
            logger.warning(
                "Agnes temporary HTTP %s on submit (attempt %s/%s); retrying in %ss",
                status_code, attempt + 1, max_submit_attempts, retry_delay_seconds,
            )
            if progress_callback:
                progress_callback(8, f"Agnes is busy; retrying queue admission ({attempt + 1}/{max_submit_attempts})")
            time.sleep(retry_delay_seconds)
            continue

        try:
            submitted = response.json()
        except (ValueError, AttributeError):
            submitted = None

        error_code = str((submitted or {}).get("code") or "").lower()
        if error_code == "video_queue_full":
            detail = (submitted or {}).get("message") or response.text[:300]
            if attempt == max_submit_attempts - 1:
                raise RuntimeError(
                    f"Agnes video queue remained full after {max_submit_attempts} attempts "
                    f"({max_submit_attempts * retry_delay_seconds // 60} minutes): {detail}"
                )
            logger.warning(
                "Agnes queue full (attempt %s/%s): %s",
                attempt + 1, max_submit_attempts, str(detail)[:300],
            )
            if progress_callback:
                progress_callback(8, f"Agnes video queue is full; retrying ({attempt + 1}/{max_submit_attempts})")
            time.sleep(retry_delay_seconds)
            continue

        if response.status_code in (429, 500, 502, 503, 504):
            if attempt == max_submit_attempts - 1:
                raise RuntimeError(f"Agnes video task submission failed after retries: {response.text[:500]}")
            logger.warning(
                "Agnes transient HTTP %s on submit (attempt %s/%s): %s",
                response.status_code, attempt + 1, max_submit_attempts, response.text[:300],
            )
            if progress_callback:
                progress_callback(8, f"Agnes is temporarily unavailable; retrying ({attempt + 1}/{max_submit_attempts})")
            time.sleep(retry_delay_seconds)
            continue

        try:
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"Agnes video task submission failed: {response.text[:500]}") from exc

        if submitted is None:
            raise RuntimeError("Agnes returned an unreadable task-submission response.")
        break

    if not isinstance(submitted, dict):
        raise RuntimeError("Agnes did not return a valid task-submission object.")

    video_id = submitted.get("video_id") or submitted.get("id") or submitted.get("task_id")
    if not video_id:
        raise RuntimeError(f"Agnes did not return a video_id: {str(submitted)[:500]}")

    if progress_callback:
        progress_callback(12, "Agnes accepted the video task")

    deadline = time.monotonic() + 900
    last_status = ""
    while time.monotonic() < deadline:
        query = urlencode({"video_id": video_id, "model_name": MODEL})
        try:
            result_response = requests.get(
                f"{_host_root()}/agnesapi?{query}",
                headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
                timeout=(15, 60),
            )
            result_response.raise_for_status()
            result = result_response.json()
        except requests.RequestException as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code in (429, 500, 502, 503, 504):
                time.sleep(15)
                continue
            detail = getattr(getattr(exc, "response", None), "text", "") or str(exc)
            raise RuntimeError(f"Agnes task-status request failed: {detail[:500]}") from exc
        except ValueError as exc:
            raise RuntimeError("Agnes returned an unreadable task-status response.") from exc

        status = str(result.get("status") or result.get("task_status") or "").lower()
        if status != last_status:
            logger.info("Agnes task status changed: video_id=%s status=%s", video_id, status or "unknown")
            last_status = status

        if status in ("completed", "success", "succeeded"):
            metadata = result.get("metadata") or {}
            video_url = result.get("url") or result.get("video_url") or metadata.get("url")
            if not video_url:
                raise RuntimeError(f"Agnes completed the task but returned no video URL: {str(result)[:500]}")
            if progress_callback:
                progress_callback(92, "Agnes video ready · downloading MP4")
            try:
                download = requests.get(video_url, timeout=(15, 180))
                download.raise_for_status()
                video_bytes = download.content
            except requests.RequestException as exc:
                raise RuntimeError(f"Could not download the MP4 returned by Agnes: {exc}") from exc
            if len(video_bytes) < 100 or b"ftyp" not in video_bytes[:64]:
                raise RuntimeError("Agnes result did not pass MP4 container validation.")
            return video_bytes

        if status in ("failed", "error"):
            detail = result.get("error") or result.get("message") or result.get("fail_reason") or "Provider reported generation failure."
            raise RuntimeError(f"Agnes video generation failed: {str(detail)[:500]}")

        if progress_callback:
            progress = min(88, 15 + int((900 - (deadline - time.monotonic())) / 900 * 70))
            progress_callback(progress, "Agnes is generating the video")
        time.sleep(10)

    raise RuntimeError("Agnes video generation timed out after 15 minutes. Check the provider task status before submitting another request.")
