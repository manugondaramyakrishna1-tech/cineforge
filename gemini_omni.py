"""Managed Google Gemini Omni 1.2 Flash video generation for CineForge."""
import base64
import json
import os
import time
from pathlib import Path

import google.auth
from google.auth.transport.requests import Request
from google.oauth2 import service_account
import requests

MODEL_ID = "gemini-omni-1.2-flash"
BASE_URL = "https://aiplatform.googleapis.com/v1beta1"


def _credentials():
    raw = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
    if raw:
        creds = service_account.Credentials.from_service_account_info(
            json.loads(raw), scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
    else:
        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    if not creds.valid:
        creds.refresh(Request())
    return creds


def configuration_status():
    project = (os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("CINEFORGE_GCP_PROJECT_ID") or "").strip()
    raw = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
    credentials_file = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    credentials_configured = bool(raw or (credentials_file and Path(credentials_file).is_file()))
    configured = bool(project and credentials_configured)
    if not project:
        hint = "Set GOOGLE_CLOUD_PROJECT in Render. A Google Cloud project and Agent Platform API are required."
    elif not credentials_configured:
        hint = "Add a Google Cloud service account JSON as the Render secret GOOGLE_SERVICE_ACCOUNT_JSON. Keep it server-side."
    else:
        hint = "Gemini Omni credentials are configured. A real generation request is still required to verify MP4 output."
    return {"configured": configured, "project_configured": bool(project),
            "credentials_configured": credentials_configured, "hint": hint}


def generate_video(prompt, duration=10, aspect_ratio="9:16", resolution="720p", progress_callback=None):
    cfg = configuration_status()
    if not cfg["configured"]:
        raise RuntimeError(cfg["hint"])
    project = (os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("CINEFORGE_GCP_PROJECT_ID")).strip()
    creds = _credentials()
    url = f"{BASE_URL}/projects/{project}/locations/global/interactions"
    body = {
        "model": MODEL_ID,
        "background": True,
        "input": [{"type": "text", "text": prompt}],
        "response_format": [{
            "type": "video", "delivery": "inline", "aspect_ratio": aspect_ratio,
            "resolution": resolution, "duration": f"{int(duration)}s"
        }],
        "generation_config": {"video_config": {"task": "text_to_video"}}
    }
    headers = {"Authorization": f"Bearer {creds.token}", "Content-Type": "application/json"}
    response = requests.post(url, headers=headers, json=body, timeout=120)
    if response.status_code >= 400:
        raise RuntimeError(f"Google Gemini Omni request failed ({response.status_code}): {response.text[:900]}")
    interaction = response.json()
    interaction_id = interaction.get("id")
    if not interaction_id:
        raise RuntimeError("Gemini Omni did not return an interaction ID")
    poll_url = f"{url}/{interaction_id}"
    deadline = time.time() + 30 * 60
    while interaction.get("status") not in ("completed", "failed", "cancelled") and time.time() < deadline:
        time.sleep(5)
        if not creds.valid:
            creds.refresh(Request())
        headers["Authorization"] = f"Bearer {creds.token}"
        response = requests.get(poll_url, headers=headers, timeout=90)
        if response.status_code >= 400:
            raise RuntimeError(f"Gemini Omni status request failed ({response.status_code}): {response.text[:900]}")
        interaction = response.json()
        if progress_callback:
            progress_callback(45, "Gemini Omni is generating the video")
    if interaction.get("status") != "completed":
        raise RuntimeError(f"Gemini Omni generation ended with status: {interaction.get('status', 'timeout')}")
    for step in interaction.get("steps", []):
        if step.get("type") == "model_output":
            for item in step.get("content", []):
                if item.get("type") == "video" and item.get("mime_type") == "video/mp4" and item.get("data"):
                    if progress_callback:
                        progress_callback(90, "Validating generated MP4")
                    return base64.b64decode(item["data"], validate=True)
    raise RuntimeError("Gemini Omni completed but returned no inline MP4 video.")
