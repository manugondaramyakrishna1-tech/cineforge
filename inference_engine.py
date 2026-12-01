"""CineForge inference abstraction.

This module defines a provider-neutral contract and runtime diagnostics. It does
not provision compute or generate videos itself; a concrete adapter must be
implemented and tested against an actual inference runtime.
"""
from dataclasses import dataclass
from typing import Protocol


@dataclass
class VideoRequest:
    prompt: str
    model_id: str
    frames: int = 25
    steps: int = 25
    guidance: float = 6.0
    seed: int = 42


class VideoProvider(Protocol):
    name: str

    def generate(self, request: VideoRequest, output_path: str) -> str:
        """Generate a real video file and return its path; raise on failure."""
        ...


class ProviderUnavailable(RuntimeError):
    pass


def configured_provider_name() -> str:
    """Return the configured adapter name without claiming it is operational."""
    import os
    return os.getenv("CINEFORGE_VIDEO_PROVIDER", "huggingface").strip() or "unset"


def inference_engine_status() -> dict:
    """Diagnostic metadata only; no inference request or resource provisioning."""
    name = configured_provider_name()
    endpoint = bool(__import__("os").getenv("CINEFORGE_VIDEO_ENDPOINT", "").strip())
    return {
        "engine": "CineForge Inference API",
        "provider": name,
        "endpoint_configured": endpoint,
        "adapter_implemented": False,
        "generation_verified": False,
        "status": "adapter_required",
        "message": "This abstraction is ready for an adapter, but no native video runtime is implemented or verified.",
    }


def get_provider() -> VideoProvider:
    raise ProviderUnavailable(
        "No native CineForge provider adapter is installed. Configure a supported runtime adapter."
    )
