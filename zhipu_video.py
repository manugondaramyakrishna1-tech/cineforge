"""Zhipu CogVideoX-Flash asynchronous video generation provider."""
import os
import time
import logging
import requests

logger = logging.getLogger("cineforge.zhipu")

BASE_URL = os.getenv("ZHIPU_API_BASE_URL", "https://open.bigmodel.cn/api/paas/v4").rstrip("/")
MODEL = os.getenv("ZHIPU_VIDEO_MODEL", "cogvideox-flash").strip() or "cogvideox-flash"


def configuration_status():
    return {
        "configured": bool(os.getenv("ZHIPU_API_KEY", "").strip()),
        "model": MODEL,
        "base_url_configured": bool(BASE_URL),
    }


def _size_for(aspect_ratio, resolution):
    if resolution == "4k":
        raise RuntimeError("Zhipu CogVideoX-Flash does not have a verified 4K output setting. Choose 720p or 1080p.")
    if resolution == "1080p":
        return {"9:16": "1080x1920", "16:9": "1920x1080", "1:1": "1024x1024"}.get(aspect_ratio, "1920x1080")
    return {"9:16": "720x1280", "16:9": "1280x720", "1:1": "1024x1024"}.get(aspect_ratio, "1280x720")


def generate_zhipu_video(prompt, duration=5, aspect_ratio="9:16", resolution="720p", progress_callback=None):
    """Submit a CogVideoX-Flash task, poll it, then download and validate the MP4."""
    api_key = os.getenv("ZHIPU_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Zhipu is selected but ZHIPU_API_KEY is not configured in the server environment.")
    prompt = str(prompt or "").strip()
    if not prompt:
        raise RuntimeError("A non-empty prompt is required for Zhipu video generation.")
    if len(prompt) > 512:
        raise RuntimeError(
            f"Zhipu CogVideoX-Flash accepts prompts up to 512 characters in this integration; "
            f"the submitted prompt has {len(prompt)} characters. Shorten the prompt and retry."
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    body = {
        "model": MODEL,
        "prompt": prompt,
        "size": _size_for(aspect_ratio, resolution),
    }
    timeout = (15, 60)
    try:
        response = requests.post(
            f"{BASE_URL}/videos/generations",
            headers=headers,
            json=body,
            timeout=timeout,
        )
        response.raise_for_status()
        submitted = response.json()
    except requests.RequestException as exc:
        detail = getattr(getattr(exc, "response", None), "text", "") or str(exc)
        raise RuntimeError(f"Zhipu video task submission failed: {detail[:500]}") from exc
    except ValueError as exc:
        raise RuntimeError("Zhipu returned an unreadable task-submission response.") from exc

    task_id = submitted.get("id") or submitted.get("task_id")
    if not task_id:
        raise RuntimeError(f"Zhipu did not return a task ID: {str(submitted)[:500]}")

    if progress_callback:
        progress_callback(12, "Zhipu accepted the video task")

    deadline = time.monotonic() + 600
    last_status = ""
    while time.monotonic() < deadline:
        try:
            status_response = requests.get(
                f"{BASE_URL}/async-result/{task_id}",
                headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
                timeout=timeout,
            )
            status_response.raise_for_status()
            result = status_response.json()
        except requests.RequestException as exc:
            detail = getattr(getattr(exc, "response", None), "text", "") or str(exc)
            raise RuntimeError(f"Zhipu task-status request failed: {detail[:500]}") from exc
        except ValueError as exc:
            raise RuntimeError("Zhipu returned an unreadable task-status response.") from exc

        status = str(result.get("task_status") or result.get("status") or "").upper()
        if status != last_status:
            logger.info("Zhipu task status changed: task_id=%s status=%s", task_id, status or "unknown")
            last_status = status
        if status in ("SUCCESS", "SUCCEEDED", "COMPLETED"):
            video_result = result.get("video_result") or []
            video_url = video_result[0].get("url") if video_result and isinstance(video_result[0], dict) else None
            if not video_url:
                raise RuntimeError("Zhipu marked the task successful but returned no video URL.")
            if progress_callback:
                progress_callback(92, "Zhipu video ready · downloading MP4")
            try:
                video_response = requests.get(video_url, timeout=(15, 120))
                video_response.raise_for_status()
                video_bytes = video_response.content
            except requests.RequestException as exc:
                raise RuntimeError(f"Could not download the MP4 returned by Zhipu: {exc}") from exc
            if len(video_bytes) < 100 or b"ftyp" not in video_bytes[:64]:
                raise RuntimeError("Zhipu's result did not pass MP4 container validation.")
            return video_bytes
        if status in ("FAIL", "FAILED", "ERROR"):
            detail = result.get("error") or result.get("message") or result.get("task_result") or "Provider reported generation failure."
            raise RuntimeError(f"Zhipu video generation failed: {str(detail)[:500]}")
        if progress_callback:
            progress = min(88, 15 + int((600 - (deadline - time.monotonic())) / 600 * 70))
            progress_callback(progress, "Zhipu is generating the video")
        time.sleep(10)

    raise RuntimeError("Zhipu video generation timed out after 10 minutes. Check the provider task status before submitting another request.")
