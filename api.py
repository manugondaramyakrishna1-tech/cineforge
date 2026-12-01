"""FastAPI video API with persistent SQLite job history."""
import uuid, threading, subprocess, sqlite3, json, time, os, secrets
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File, Header
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from cineforge_agent import plan_prompt, create_storyboard, enhance_prompt, enhance_scene_prompts, status as agent_status
from inference_engine import inference_engine_status
MODEL_ID = os.getenv("CINEFORGE_MODEL_ID", "THUDM/CogVideoX-2b")

def backend_status():
    from model_pipeline import backend_status as pipeline_backend_status
    runtime=pipeline_backend_status()
    endpoint=os.getenv("HF_ENDPOINT_URL","").strip()
    hf_token=os.getenv("HF_TOKEN","").strip()
    cuda=bool(runtime.get("cuda_available"))
    torch_version=None; cuda_build=None; device_name=None
    try:
        import torch
        torch_version=str(torch.__version__); cuda_build=torch.version.cuda
        if cuda: device_name=torch.cuda.get_device_name(0)
    except Exception: pass
    return {"backend":runtime.get("backend"),"endpoint_configured":bool(endpoint),
        "huggingface_token_configured":bool(hf_token),"endpoint_auth_configured":bool(hf_token),
        "cuda_available":cuda,"device_name":device_name,"torch_version":torch_version,
        "cuda_build":cuda_build,"hint":runtime.get("hint"),
        "runtime_mode":"self_hosted_cuda" if runtime.get("self_hosted") and cuda else ("self_hosted_unavailable" if runtime.get("self_hosted") else "router_or_endpoint"),
        "self_hosted":bool(runtime.get("self_hosted")),"generation_ready":bool(runtime.get("generation_ready"))}

