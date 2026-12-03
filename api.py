"""FastAPI video API with persistent SQLite job history and optional GPU bridge."""
import uuid, threading, sqlite3, json, time, os, secrets, logging, re, hashlib
from datetime import datetime, timezone, timedelta
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File, Header, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field
from cineforge_agent import plan_prompt, create_storyboard, enhance_prompt, enhance_scene_prompts, analyze_prompt, status as agent_status
from inference_engine import inference_engine_status
from gemini_omni import generate_video, configuration_status
from ltx_zerogpu import generate_ltx_video
from wan22_zerogpu import generate_wan22_video
from zhipu_video import generate_zhipu_video, configuration_status as zhipu_configuration_status
from agnes_video import generate_agnes_video, configuration_status as agnes_configuration_status
from model_pipeline import generate_video as generate_local_cogvideox_video, backend_status as local_video_backend_status
from scene_video import generate_scene_video

MODEL_ID = "Lightricks/LTX-2.5 (22B Distilled)"
ROOT=Path(os.getenv("CINEFORGE_DATA_DIR","data"))
DB_PATH=ROOT/"jobs.sqlite3"
OUTPUT_DIR=ROOT/"outputs"
logger = logging.getLogger("cineforge.video")

jobs={}
submitted=[]
lock=threading.RLock()
bridge_last_seen=None
processing_enabled=False
gpu_studio_jobs={}

def backend_status():
    from model_pipeline import backend_status as fn
    return fn()

def gpu_report():
    try:
        import torch
        return {"cuda_available":bool(torch.cuda.is_available()),"device_name":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"runtime_hint":"CUDA runtime detected" if torch.cuda.is_available() else "GPU unavailable"}
    except Exception as e:
        return {"cuda_available":False,"runtime_hint":str(e)}

def init_db():
    ROOT.mkdir(parents=True,exist_ok=True); OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(DB_PATH) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS jobs(job_id TEXT PRIMARY KEY,prompt TEXT,status TEXT,progress INTEGER,created_at TEXT,updated_at TEXT,error TEXT,video_path TEXT,settings TEXT)""")
        db.execute("CREATE TABLE IF NOT EXISTS colab_oauth_states(state TEXT PRIMARY KEY, session_hash TEXT NOT NULL, expires_at REAL NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS colab_credentials(session_hash TEXT PRIMARY KEY, email TEXT NOT NULL, encrypted_credentials TEXT NOT NULL, updated_at TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS colab_runtime(session_hash TEXT PRIMARY KEY, operation_name TEXT, runtime_name TEXT, encrypted_runtime TEXT, runtime_spec TEXT, status TEXT NOT NULL, updated_at TEXT NOT NULL)")
        db.commit()

def ensure_columns():
    init_db()

def reload_jobs():
    init_db()
    with sqlite3.connect(DB_PATH) as db:
        db.row_factory=sqlite3.Row
        for row in db.execute("SELECT * FROM jobs"):
            item=dict(row); item["settings"]=json.loads(item.get("settings") or "{}"); jobs[item["job_id"]]=item

def save_job(j):
    with sqlite3.connect(DB_PATH) as db:
        db.execute("INSERT OR REPLACE INTO jobs VALUES(?,?,?,?,?,?,?,?,?)",(j["job_id"],j["prompt"],j["status"],j["progress"],j["created_at"],j["updated_at"],j.get("error"),j.get("video_path"),json.dumps(j.get("settings",{}))))
        db.commit()

def stamp():
    return datetime.now(timezone.utc).isoformat()

def public_job(j):
    d={k:v for k,v in j.items() if k!="video_path"}
    d["provider"]=j.get("provider") or j.get("settings",{}).get("provider") or "unknown"
    d["generation_mode"]=j.get("settings",{}).get("generation_mode","pending")
    d["fallback_reason"]=j.get("settings",{}).get("fallback_reason")
    retry_at=j.get("settings",{}).get("retry_at")
    retry_seconds=j.get("settings",{}).get("retry_after_seconds")
    if retry_at:
        d["retry_at"]=retry_at
        try:
            remaining=(datetime.fromisoformat(retry_at)-datetime.now(timezone.utc)).total_seconds()
            d["retry_in_seconds"]=max(0,int(remaining))
        except (TypeError,ValueError):
            d["retry_in_seconds"]=None
    if j.get("status")=="completed": d["download_url"]=f"/jobs/{j['job_id']}/video"
    return d

class PromptAnalysisRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    style: str = "cinematic"
    duration: int = Field(default=5, ge=1, le=6)
    aspect_ratio: str = Field(default="9:16", pattern="^(9:16|16:9|1:1)$")
    narration_language: str = "en"


class JobRequest(BaseModel):
    prompt:str=Field(min_length=1,max_length=4000)
    duration:int=Field(default=5,ge=1,le=15)
    aspect_ratio:str=Field(default="9:16",pattern="^(9:16|16:9|1:1)$")
    resolution:str=Field(default="720p",pattern="^(360p|720p|1080p|4k)$")
    settings:dict={}

class FailRequest(BaseModel):
    error:str="Generation failed"

class GpuScriptRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    duration: int = Field(default=5, ge=1, le=6)
    aspect_ratio: str = Field(default="9:16", pattern="^(9:16|16:9|1:1)$")



app=FastAPI(title="CineForge Video API",version="1.0")
init_db(); ensure_columns(); reload_jobs()

@app.get("/", response_class=HTMLResponse)
def home():
    """Serve the CineForge browser UI instead of FastAPI 404 JSON."""
    page = Path(__file__).resolve().parent / "mobile.html"
    if not page.is_file():
        raise HTTPException(500, "CineForge UI file mobile.html is missing")
    return HTMLResponse(page.read_text(encoding="utf-8"))

@app.get("/worker_panel.js")
def worker_panel_script():
    script=Path(__file__).resolve().parent / "worker_panel.js"
    if not script.is_file(): raise HTTPException(404,"Worker panel script is missing")
    return FileResponse(script,media_type="application/javascript")

@app.get("/health")
def health(): return {"status":"ok","service":"CineForge Video API"}



COLAB_SCOPE = "https://www.googleapis.com/auth/colaboratory"
COLAB_SCOPES = ["openid", "email", "profile", COLAB_SCOPE]
COLAB_API = "https://colaboratory.googleapis.com"

def _colab_configured():
    required = ("GOOGLE_OAUTH_CLIENT_ID", "GOOGLE_OAUTH_CLIENT_SECRET", "GOOGLE_OAUTH_REDIRECT_URI", "COLAB_TOKEN_ENCRYPTION_KEY")
    if not all(os.getenv(name) for name in required):
        return False
    try:
        from cryptography.fernet import Fernet
        Fernet(os.environ["COLAB_TOKEN_ENCRYPTION_KEY"].encode())
        return True
    except Exception:
        return False

def _colab_fernet():
    from cryptography.fernet import Fernet
    key = os.getenv("COLAB_TOKEN_ENCRYPTION_KEY", "")
    if not key:
        raise HTTPException(503, "Google Colab connection is not configured on the server.")
    try:
        return Fernet(key.encode())
    except Exception:
        raise HTTPException(503, "Colab token encryption is not configured correctly.")

def _colab_client_config():
    client_id = os.getenv("GOOGLE_OAUTH_CLIENT_ID", "")
    client_secret = os.getenv("GOOGLE_OAUTH_CLIENT_SECRET", "")
    redirect_uri = os.getenv("GOOGLE_OAUTH_REDIRECT_URI", "")
    if not client_id or not client_secret or not redirect_uri or not _colab_configured():
        raise HTTPException(503, "Google OAuth setup is incomplete. A project administrator must configure the server environment.")
    return {"web": {
        "client_id": client_id,
        "client_secret": client_secret,
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
        "redirect_uris": [redirect_uri]
    }}

def _colab_session_hash(request: Request):
    sid = request.cookies.get("cf_colab_sid")
    if not sid or len(sid) < 40:
        raise HTTPException(401, "Connect your Google account first.")
    return hashlib.sha256(sid.encode()).hexdigest()

def _save_colab_credentials(session_hash, email, credentials):
    encrypted = _colab_fernet().encrypt(credentials.to_json().encode()).decode()
    with sqlite3.connect(DB_PATH) as db:
        db.execute("INSERT OR REPLACE INTO colab_credentials(session_hash,email,encrypted_credentials,updated_at) VALUES(?,?,?,?)",
                   (session_hash, email, encrypted, stamp()))
        db.commit()

def _get_colab_credentials(session_hash):
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request as GoogleRequest
    with sqlite3.connect(DB_PATH) as db:
        row = db.execute("SELECT encrypted_credentials FROM colab_credentials WHERE session_hash=?", (session_hash,)).fetchone()
    if not row:
        raise HTTPException(401, "Google account is not connected.")
    try:
        raw = _colab_fernet().decrypt(row[0].encode()).decode()
        credentials = Credentials.from_authorized_user_info(json.loads(raw), scopes=COLAB_SCOPES)
        if credentials.expired and credentials.refresh_token:
            credentials.refresh(GoogleRequest())
            _save_colab_credentials(session_hash, _colab_email(session_hash), credentials)
        if not credentials.valid:
            raise HTTPException(401, "Google authorization expired. Connect Google again.")
        return credentials
    except HTTPException:
        raise
    except Exception:
        logger.exception("Unable to load encrypted Colab credentials")
        raise HTTPException(401, "Google authorization could not be restored. Connect Google again.")

def _colab_email(session_hash):
    with sqlite3.connect(DB_PATH) as db:
        row = db.execute("SELECT email FROM colab_credentials WHERE session_hash=?", (session_hash,)).fetchone()
    return row[0] if row else ""

@app.get("/colab/oauth/status")
def colab_oauth_status(request: Request):
    sid = request.cookies.get("cf_colab_sid")
    session_hash = hashlib.sha256(sid.encode()).hexdigest() if sid and len(sid) >= 40 else None
    email = _colab_email(session_hash) if session_hash else ""
    return {"oauth_configured": _colab_configured(), "connected": bool(email), "email": email or None}

@app.get("/colab/oauth/start")
def colab_oauth_start(request: Request):
    if not _colab_configured():
        raise HTTPException(503, "Google OAuth is not configured yet. A parent/guardian or project administrator must complete the developer setup.")
    from google_auth_oauthlib.flow import Flow
    sid = request.cookies.get("cf_colab_sid") or secrets.token_urlsafe(32)
    session_hash = hashlib.sha256(sid.encode()).hexdigest()
    state = secrets.token_urlsafe(32)
    flow = Flow.from_client_config(_colab_client_config(), scopes=COLAB_SCOPES, state=state)
    flow.redirect_uri = os.environ["GOOGLE_OAUTH_REDIRECT_URI"]
    auth_url, _ = flow.authorization_url(access_type="offline", include_granted_scopes="true", prompt="consent")
    with sqlite3.connect(DB_PATH) as db:
        db.execute("DELETE FROM colab_oauth_states WHERE expires_at < ?", (time.time(),))
        db.execute("INSERT INTO colab_oauth_states(state,session_hash,expires_at) VALUES(?,?,?)", (state,session_hash,time.time()+600))
        db.commit()
    response = RedirectResponse(auth_url, status_code=302)
    response.set_cookie("cf_colab_sid", sid, max_age=60*60*24*30, httponly=True, secure=True, samesite="lax", path="/")
    return response

@app.get("/colab/oauth/callback")
def colab_oauth_callback(request: Request, code: str = "", state: str = "", error: str = ""):
    sid = request.cookies.get("cf_colab_sid")
    if error:
        return RedirectResponse("/?colab=denied", status_code=303)
    if not sid or not state or not code:
        raise HTTPException(400, "Google authorization response is incomplete.")
    session_hash = hashlib.sha256(sid.encode()).hexdigest()
    with sqlite3.connect(DB_PATH) as db:
        row = db.execute("SELECT session_hash FROM colab_oauth_states WHERE state=? AND expires_at>=?", (state,time.time())).fetchone()
        db.execute("DELETE FROM colab_oauth_states WHERE state=?", (state,))
        db.commit()
    if not row or not secrets.compare_digest(row[0], session_hash):
        raise HTTPException(400, "Google authorization state is invalid or expired. Start again.")
    from google_auth_oauthlib.flow import Flow
    flow = Flow.from_client_config(_colab_client_config(), scopes=COLAB_SCOPES, state=state)
    flow.redirect_uri = os.environ["GOOGLE_OAUTH_REDIRECT_URI"]
    try:
        flow.fetch_token(code=code)
        credentials = flow.credentials
        granted = set(credentials.granted_scopes or [])
        if COLAB_SCOPE not in granted:
            raise HTTPException(403, "Colab permission was not granted. Reconnect and approve the Colab access request.")
        import requests
        profile = requests.get("https://openidconnect.googleapis.com/v1/userinfo",
                               headers={"Authorization": f"Bearer {credentials.token}"}, timeout=20)
        profile.raise_for_status()
        email = profile.json().get("email")
        if not email:
            raise HTTPException(400, "Google did not return an account email.")
        _save_colab_credentials(session_hash, email, credentials)
    except HTTPException:
        raise
    except Exception:
        logger.exception("Google Colab OAuth callback failed")
        raise HTTPException(502, "Google authorization could not be completed. Check the OAuth configuration and try again.")
    return RedirectResponse("/?colab=connected", status_code=303)

@app.get("/colab/runtime-specs")
def colab_runtime_specs(request: Request):
    import requests
    session_hash = _colab_session_hash(request)
    credentials = _get_colab_credentials(session_hash)
    response = requests.get(f"{COLAB_API}/v1beta/runtimespecs",
                            headers={"Authorization": f"Bearer {credentials.token}"}, timeout=30)
    if not response.ok:
        logger.warning("Colab runtime-specs request failed: %s %s", response.status_code, response.text[:500])
        raise HTTPException(response.status_code, "Colab could not list eligible runtimes for this account.")
    specs = response.json().get("runtimeSpecs", [])
    return {"runtime_specs": [{"key": x.get("key", {}), "eligible": bool(x.get("eligible"))}
                              for x in specs if x.get("key", {}).get("variant") == "VARIANT_GPU"]}

class ColabRuntimeRequest(BaseModel):
    runtime_spec: dict

@app.post("/colab/runtime")
def create_colab_runtime(req: ColabRuntimeRequest, request: Request):
    import requests
    session_hash = _colab_session_hash(request)
    credentials = _get_colab_credentials(session_hash)
    # Re-check eligibility with Google immediately before creating a runtime.
    specs_response = requests.get(f"{COLAB_API}/v1beta/runtimespecs",
                                  headers={"Authorization": f"Bearer {credentials.token}"}, timeout=30)
    if not specs_response.ok:
        raise HTTPException(specs_response.status_code, "Could not verify Colab GPU eligibility.")
    allowed = [x.get("key", {}) for x in specs_response.json().get("runtimeSpecs", [])
               if x.get("eligible") and x.get("key", {}).get("variant") == "VARIANT_GPU"]
    if req.runtime_spec not in allowed:
        raise HTTPException(400, "That GPU runtime is not currently eligible for this Google account.")
    request_id = str(uuid.uuid4())
    response = requests.post(f"{COLAB_API}/v1beta/runtimes",
        params={"requestId": request_id},
        headers={"Authorization": f"Bearer {credentials.token}", "Content-Type": "application/json"},
        json={"runtimeSpec": req.runtime_spec}, timeout=45)
    if not response.ok:
        logger.warning("Colab runtime create failed: %s %s", response.status_code, response.text[:800])
        raise HTTPException(response.status_code, "Google could not create this GPU runtime. It may be unavailable, quota-limited, or not allowed for this account.")
    operation = response.json()
    operation_name = operation.get("name")
    if not operation_name:
        raise HTTPException(502, "Colab did not return a runtime creation operation.")
    with sqlite3.connect(DB_PATH) as db:
        db.execute("INSERT OR REPLACE INTO colab_runtime(session_hash,operation_name,runtime_name,encrypted_runtime,runtime_spec,status,updated_at) VALUES(?,?,?,?,?,?,?)",
                   (session_hash,operation_name,None,None,json.dumps(req.runtime_spec),"creating",stamp()))
        db.commit()
    return {"status":"creating","message":"Google accepted the GPU runtime request. Waiting for Colab to provision it."}

@app.get("/colab/runtime/status")
def colab_runtime_status(request: Request):
    import requests
    session_hash = _colab_session_hash(request)
    credentials = _get_colab_credentials(session_hash)
    with sqlite3.connect(DB_PATH) as db:
        row = db.execute("SELECT operation_name,runtime_name,encrypted_runtime,runtime_spec,status FROM colab_runtime WHERE session_hash=?", (session_hash,)).fetchone()
    if not row:
        return {"status":"not_started"}
    operation_name,runtime_name,encrypted_runtime,runtime_spec,status = row
    if status == "creating" and operation_name:
        operation_url = f"{COLAB_API}/v1/{operation_name}"
        response = requests.get(operation_url, headers={"Authorization": f"Bearer {credentials.token}"}, timeout=30)
        if not response.ok:
            raise HTTPException(response.status_code, "Could not check Colab runtime creation status.")
        operation = response.json()
        if operation.get("done"):
            if operation.get("error"):
                status = "failed"
            else:
                runtime = operation.get("response", {})
                if runtime.get("name"):
                    encrypted = _colab_fernet().encrypt(json.dumps(runtime).encode()).decode()
                    runtime_name = runtime["name"]
                    encrypted_runtime = encrypted
                    status = "ready"
            with sqlite3.connect(DB_PATH) as db:
                db.execute("UPDATE colab_runtime SET runtime_name=?,encrypted_runtime=?,status=?,updated_at=? WHERE session_hash=?",
                           (runtime_name,encrypted_runtime,status,stamp(),session_hash))
                db.commit()
    spec = json.loads(runtime_spec or "{}")
    return {"status":status,"runtime":runtime_name,"accelerator":spec.get("accelerator") if status=="ready" else None,
            "message":"Colab GPU runtime is ready. Video execution handoff is the next integration step." if status=="ready" else None}


@app.post("/gpu-studio/prepare")
def prepare_gpu_script(req: GpuScriptRequest):
    """Prepare a private, short-lived Colab job; source is never sent to the app UI."""
    token = secrets.token_urlsafe(24)
    script_id = uuid.uuid4().hex
    script_dir = OUTPUT_DIR / "gpu_studio"
    try:
        script_dir.mkdir(parents=True, exist_ok=True)
        prompt_literal = json.dumps(req.prompt.strip(), ensure_ascii=True)
        api_base = os.getenv("CINEFORGE_PUBLIC_URL", "https://cineforge-semj.onrender.com").rstrip("/")
        script = (
            '"""Private CineForge CogVideoX execution script."""\n'
            'import requests, threading\n'
            'from free_gpu_notebook import initialize, generate\n'
            f'API_BASE = {json.dumps(api_base)}\n'
            f'JOB_CODE = {json.dumps(token)}\n'
            f'PROMPT = {prompt_literal}\n'
            f'FRAMES = {8 * req.duration + 1}\n'
            f'OUTPUT_FILE = "cineforge-{script_id}.mp4"\n'
            '_stop = threading.Event()\n'
            'def _heartbeat():\n'
            '    while not _stop.wait(45):\n'
            '        try: requests.post(f"{API_BASE}/gpu-studio/heartbeat/{JOB_CODE}", timeout=20)\n'
            '        except requests.RequestException: pass\n'
            '_thread = threading.Thread(target=_heartbeat, daemon=True); _thread.start()\n'
            'try:\n'
            '    pipeline = initialize()\n'
            '    video_path = generate(pipeline, PROMPT, filename=OUTPUT_FILE, frames=FRAMES, steps=25, seed=42)\n'
            '    with open(video_path, "rb") as video_file:\n'
            '        upload = requests.post(f"{API_BASE}/gpu-studio/result/{JOB_CODE}", files={"video": (OUTPUT_FILE, video_file, "video/mp4")}, timeout=900)\n'
            '    upload.raise_for_status()\n'
            '    print("CineForge video delivered to the app.")\n'
            'except Exception as exc:\n'
            '    try: requests.post(f"{API_BASE}/gpu-studio/fail/{JOB_CODE}", json={"error": str(exc)[:300]}, timeout=20)\n'
            '    except requests.RequestException: pass\n'
            '    raise\n'
            'finally:\n'
            '    _stop.set()\n'
        )
        script_path = script_dir / f"{script_id}.py"
        script_path.write_text(script, encoding="utf-8")
        gpu_studio_jobs[token] = {
            "script_path": str(script_path),
            "status": "prepared",
            "created_at": stamp(),
            "expires_at": time.time() + 6 * 60 * 60,
            "video_path": None,
            "error": None,
        }
        return {
            "generated": True,
            "script_id": script_id,
            "job_code": token,
            "status": "prepared",
            "colab_url": "https://colab.research.google.com/github/manugondaramyakrishna1-tech/cineforge/blob/main/notebooks/cineforge_free_gpu.ipynb",
            "message": "Private GPU script generated. Paste the job code into the Colab notebook to execute it.",
        }
    except OSError as exc:
        logger.exception("GPU script preparation failed")
        raise HTTPException(500, f"Could not prepare GPU script: {str(exc)[:200]}")


@app.get("/gpu-studio/claim/{job_code}")
def claim_gpu_script(job_code: str):
    """Colab-only handoff: return the private script to the GPU notebook, not the app."""
    item = gpu_studio_jobs.get(job_code)
    if not item or item.get("expires_at", 0) < time.time():
        raise HTTPException(404, "GPU job code is invalid or expired. Create a new job in CineForge.")
    if item["status"] != "prepared":
        raise HTTPException(409, f"GPU job is {item['status']}; create a new job if needed.")
    try:
        source = Path(item["script_path"]).read_text(encoding="utf-8")
    except OSError:
        item["status"] = "failed"
        item["error"] = "Private GPU script is missing on the API host."
        raise HTTPException(500, item["error"])
    item["status"] = "running"
    item["started_at"] = stamp()
    return {"script": source, "status": "running"}


@app.post("/gpu-studio/heartbeat/{job_code}")
def gpu_script_heartbeat(job_code: str):
    item = gpu_studio_jobs.get(job_code)
    if not item or item.get("expires_at", 0) < time.time():
        raise HTTPException(404, "GPU job code is invalid or expired.")
    if item["status"] != "running":
        raise HTTPException(409, "GPU job is not running.")
    item["last_seen"] = stamp()
    return {"ok": True}


@app.post("/gpu-studio/fail/{job_code}")
def fail_gpu_script(job_code: str, req: FailRequest):
    item = gpu_studio_jobs.get(job_code)
    if not item:
        raise HTTPException(404, "GPU job code is invalid or expired.")
    if item["status"] not in ("prepared", "running"):
        raise HTTPException(409, "GPU job is already finished.")
    item["status"] = "failed"
    item["error"] = req.error[:500]
    return {"ok": True, "status": "failed"}


@app.get("/gpu-studio/status/{job_code}")
def gpu_script_status(job_code: str):
    item = gpu_studio_jobs.get(job_code)
    if not item or item.get("expires_at", 0) < time.time():
        raise HTTPException(404, "GPU job code is invalid or expired.")
    return {
        "status": item["status"],
        "error": item.get("error"),
        "video_url": f"/gpu-studio/video/{job_code}" if item["status"] == "completed" else None,
    }


@app.post("/gpu-studio/result/{job_code}")
async def receive_gpu_video(job_code: str, video: UploadFile = File(...)):
    item = gpu_studio_jobs.get(job_code)
    if not item or item.get("expires_at", 0) < time.time():
        raise HTTPException(404, "GPU job code is invalid or expired.")
    if item["status"] != "running":
        raise HTTPException(409, "GPU job is not running.")
    data = await video.read(500 * 1024 * 1024 + 1)
    if len(data) > 500 * 1024 * 1024 or len(data) < 100 or b"ftyp" not in data[:64]:
        item["status"] = "failed"
        item["error"] = "Colab did not upload a valid MP4 file."
        raise HTTPException(400, item["error"])
    script_id = Path(item["script_path"]).stem
    output_path = OUTPUT_DIR / f"gpu-studio-{script_id}.mp4"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(data)
    item["video_path"] = str(output_path)
    item["status"] = "completed"
    item["completed_at"] = stamp()
    return {"ok": True, "status": "completed"}


@app.get("/gpu-studio/video/{job_code}")
def get_gpu_studio_video(job_code: str):
    item = gpu_studio_jobs.get(job_code)
    if not item or item["status"] != "completed":
        raise HTTPException(404, "GPU video is not ready.")
    path = Path(item["video_path"])
    if not path.is_file():
        raise HTTPException(404, "GPU video file is missing.")
    return FileResponse(path, media_type="video/mp4", filename="cineforge-gpu-video.mp4")


@app.get("/runtime/diagnostics")
def diagnostics():
    cfg=configuration_status()
    provider=os.getenv("CINEFORGE_VIDEO_PROVIDER","local_cogvideox").strip().lower()
    verified_jobs=[]
    for job in jobs.values():
        if job.get("status") != "completed":
            continue
        video_path=job.get("video_path")
        try:
            p=Path(video_path) if video_path else None
            if p and p.is_file():
                with p.open("rb") as video:
                    header=video.read(64)
                if len(header) >= 12 and b"ftyp" in header:
                    verified_jobs.append(job)
        except OSError:
            continue
    generation_verified=bool(verified_jobs)
    if provider == "local_cogvideox":
        runtime = local_video_backend_status()
        return {
            "backend": "cineforge_local_cogvideox",
            "provider": "CineForge local CogVideoX-2B",
            "model_id": os.getenv("CINEFORGE_MODEL_ID", "THUDM/CogVideoX-2b"),
            "endpoint_configured": False,
            "configuration_complete": bool(runtime.get("cuda_available")),
            "generation_ready": bool(runtime.get("cuda_available")),
            "generation_verified": generation_verified,
            "cuda_available": bool(runtime.get("cuda_available")),
            "gpu_name": runtime.get("gpu_name"),
            "total_vram_gb": runtime.get("total_vram_gb"),
            "runtime_mode": "self_hosted_cuda",
            "scene_fallback_available": False,
            "bridge_is_optional": True,
            "bridge_worker_required": False,
            "checks": {
                "api": "online",
                "cuda": "available" if runtime.get("cuda_available") else "not_available",
                "model_runtime": "load_on_first_request",
                "real_video_generation": "verified" if generation_verified else "not_yet_verified",
            },
            "hint": runtime.get("hint") or "Local CogVideoX requires a compatible CUDA GPU on the same CineForge server.",
        }
    if provider == "scene_fallback":
        return {
            "backend":"cineforge_local_narrated_scene_renderer",
            "provider":"CineForge illustrated presenter + offline text-to-speech",
            "model_id":"Pillow + FFmpeg + eSpeak NG",
            "endpoint_configured":True,
            "configuration_complete":True,
            "generation_ready":generation_verified,
            "generation_verified":generation_verified,
            "scene_fallback_available":True,
            "avatar_available":True,
            "voice_narration_available":True,
            "scene_fallback":"Animated scenes with an illustrated presenter, spoken narration and timed subtitles; not photorealistic AI footage.",
            "cuda_available":False,
            "runtime_mode":"local_cpu_scene_composition",
            "bridge_is_optional":True,
            "bridge_worker_required":False,
            "checks":{
                "api":"online",
                "presenter_renderer":"available",
                "voice_narration":"available",
                "real_video_generation":"verified" if generation_verified else "not yet verified"
            },
            "hint":"CineForge will render an illustrated presenter, voice narration, subtitles and animated scenes directly on this service."
        }
    if provider == "wan22_zerogpu":
        return {
            "backend":"huggingface_spaces_wan22_zerogpu",
            "provider":"Wan 2.2 Remix SFW via public Hugging Face Space",
            "model_id":"FX-FeiHou/wan2.2-Remix",
            "endpoint_configured":True,
            "configuration_complete":True,
            "generation_ready":generation_verified,
            "generation_verified":generation_verified,
            "scene_fallback_available":True,
            "scene_fallback":"Python + Pillow + FFmpeg CPU renderer; stylized motion graphics, not photorealistic AI footage",
            "cuda_available":False,
            "runtime_mode":"shared_public_zero_gpu",
            "bridge_is_optional":True,
            "bridge_worker_required":False,
            "checks":{"api":"online","model_runtime":"public_space_endpoint_configured","real_video_generation":"verified" if generation_verified else "not yet verified"},
            "quota_note":"Shared public ZeroGPU capacity is limited. The Space is a personal non-commercial demo; output rights for its Remix weights are unresolved.",
            "hint":"CineForge submits text-to-video prompts to the Wan 2.2 public Space. A completed MP4 is required to verify generation."
        }
    if provider == "agnes_video_25_flash":
        acfg=agnes_configuration_status()
        configured=bool(acfg.get("configured"))
        return {
            "backend":"agnes_ai_async_video_api" if configured else "agnes_ai_not_configured",
            "provider":"Agnes Video 2.5 Flash",
            "model_id":acfg.get("model","agnes-video-2.5-flash"),
            "endpoint_configured":configured,
            "configuration_complete":configured,
            "generation_ready":generation_verified,
            "generation_verified":generation_verified,
            "scene_fallback_available":True,
            "scene_fallback":"Python + Pillow + FFmpeg CPU renderer; stylized motion graphics, not photorealistic AI footage",
            "cuda_available":False,
            "runtime_mode":"managed_async_video_inference",
            "bridge_is_optional":True,
            "bridge_worker_required":False,
            "checks":{"api":"online","provider_credentials":"configured" if configured else "missing AGNES_API_KEY","real_video_generation":"verified" if generation_verified else "not yet verified"},
            "quota_note":"Agnes Video 2.5 Flash is listed under a limited-time free promotion at 720P. Queue congestion and account rate limits may apply; promotion terms can change.",
            "hint":"Configure AGNES_API_KEY as a private server environment variable. Agnes supports 4–12 second 720P clips. A real MP4 must complete and pass validation before generation is marked verified."
        }
    if provider == "zhipu_cogvideox_flash":
        zcfg=zhipu_configuration_status()
        configured=bool(zcfg.get("configured"))
        return {
            "backend":"zhipu_bigmodel_async_video_api" if configured else "zhipu_bigmodel_not_configured",
            "provider":"Zhipu CogVideoX-Flash",
            "model_id":zcfg.get("model","cogvideox-flash"),
            "endpoint_configured":configured,
            "configuration_complete":configured,
            "generation_ready":generation_verified,
            "generation_verified":generation_verified,
            "scene_fallback_available":True,
            "scene_fallback":"Python + Pillow + FFmpeg CPU renderer; stylized motion graphics, not photorealistic AI footage",
            "cuda_available":False,
            "runtime_mode":"managed_async_video_inference",
            "bridge_is_optional":True,
            "bridge_worker_required":False,
            "checks":{
                "api":"online",
                "provider_credentials":"configured" if configured else "missing ZHIPU_API_KEY",
                "real_video_generation":"verified" if generation_verified else "not yet verified"
            },
            "quota_note":"CogVideoX-Flash is listed as free in Zhipu's published pricing. Account-specific concurrency and rate limits still apply.",
            "hint":"Configure ZHIPU_API_KEY as a private server environment variable. A real MP4 must complete and pass validation before generation is marked verified."
        }
    if provider == "ltx_zerogpu":
        return {
            "backend":"huggingface_spaces_ltx_zerogpu",
            "provider":"Lightricks LTX Video via public Hugging Face Space",
            "model_id":MODEL_ID,
            "endpoint_configured":True,
            "configuration_complete":True,
            "generation_ready":generation_verified,
            "generation_verified":generation_verified,
            "scene_fallback_available":True,
            "scene_fallback":"Python + Pillow + FFmpeg CPU renderer; stylized motion graphics, not photorealistic AI footage",
            "cuda_available":False,
            "runtime_mode":"shared_public_zero_gpu",
            "bridge_is_optional":True,
            "bridge_worker_required":False,
            "checks":{
                "api":"online",
                "model_runtime":"public_space_endpoint_configured",
                "real_video_generation":"verified" if generation_verified else "not yet verified"
            },
            "quota_note":"Shared public ZeroGPU capacity is limited and availability is not guaranteed. No paid Inference Provider is used.",
            "hint":"CineForge is configured to submit text-to-video jobs to the public LTX Space. A real completed MP4 is still required to verify generation."
        }
    configured=bool(cfg.get("configured"))
    if generation_verified:
        hint="A generated MP4 passed CineForge's file validation and is available."
    elif configured:
        hint="Google Cloud project and credentials are configured, but provider access, billing status, and real video generation are not verified."
    else:
        hint=cfg.get("hint","Google Cloud project or credentials are not configured.")
    return {
        "backend":"google_vertex_ai_gemini_omni_configured" if configured else "unavailable",
        "provider":"Google Gemini Omni",
        "model_id":"gemini-omni-1.2-flash",
        "endpoint_configured":configured,
        "google_cloud_project_configured":bool(cfg.get("project_configured")),
        "google_credentials_configured":bool(cfg.get("credentials_configured")),
        "configuration_complete":configured,
        "generation_ready":generation_verified,
        "generation_verified":generation_verified,
        "scene_fallback_available":True,
        "scene_fallback":"Python + Pillow + FFmpeg CPU renderer; stylized motion graphics, not photorealistic AI footage",
        "cuda_available":False,
        "runtime_mode":"managed_cloud_inference",
        "bridge_is_optional":True,
        "bridge_worker_required":False,
        "checks":{
            "api":"online",
            "model_runtime":"credentials_configured_access_unverified" if configured and not generation_verified else ("verified_mp4_available" if generation_verified else "not configured"),
            "real_video_generation":"verified" if generation_verified else "not yet verified"
        },
        "hint":hint
    }

def _ltx_retry_state():
    """Return the newest persisted LTX ZeroGPU quota cooldown, if still active."""
    candidates=[]
    for item in jobs.values():
        settings=item.get("settings",{})
        retry_at=settings.get("retry_at") if (item.get("provider") or settings.get("provider"))=="ltx_zerogpu" else None
        if retry_at:
            try:
                when=datetime.fromisoformat(retry_at)
                if when.tzinfo is None: when=when.replace(tzinfo=timezone.utc)
                if when > datetime.now(timezone.utc): candidates.append((when,item.get("job_id")))
            except (TypeError,ValueError):
                continue
    return max(candidates,key=lambda x:x[0]) if candidates else (None,None)


def _quota_retry_seconds(error_text):
    match=re.search(r"try again in\s*([0-9]+):([0-9]{2}):([0-9]{2})",str(error_text),re.IGNORECASE)
    if not match: return None
    hours,minutes,seconds=(int(part) for part in match.groups())
    return hours*3600+minutes*60+seconds


def run_video_job(job_id, prompt, duration, aspect_ratio, resolution):
    j=jobs[job_id]
    provider=j.get("provider") or os.getenv("CINEFORGE_VIDEO_PROVIDER","local_cogvideox").strip().lower()
    def report(progress, stage):
        j.update(progress=progress,stage=stage,updated_at=stamp()); save_job(j)
    try:
        video_bytes=None
        primary_error=None
        if provider == "wan22_zerogpu":
            try:
                j.update(status="running",progress=5,updated_at=stamp(),stage="Trying Wan 2.2 realistic AI video generation"); save_job(j)
                video_bytes=generate_wan22_video(prompt=prompt,duration=duration,progress_callback=report)
                j["settings"]["generation_mode"]="ai_video"
            except Exception as exc:
                logger.exception("Wan 2.2 generation failed; job_id=%s provider=%s", job_id, provider)
                primary_error=str(exc)[:800]
        elif provider == "ltx_zerogpu":
            try:
                j.update(status="running",progress=5,updated_at=stamp(),stage="Trying LTX-2.5 low-quota AI video generation"); save_job(j)
                video_bytes=generate_ltx_video(prompt=prompt,duration=duration,aspect_ratio=aspect_ratio,progress_callback=report)
                j["settings"]["generation_mode"]="ai_video"
            except Exception as exc:
                logger.exception("LTX-2.5 generation failed; job_id=%s provider=%s", job_id, provider)
                primary_error=str(exc)[:800]
        elif provider == "google_gemini":
            try:
                j.update(status="running",progress=5,updated_at=stamp(),stage="Trying Google Gemini video generation"); save_job(j)
                video_bytes=generate_video(prompt=prompt,duration=duration,aspect_ratio=aspect_ratio,resolution=resolution,progress_callback=report)
                j["settings"]["generation_mode"]="ai_video"
            except Exception as exc:
                logger.exception("Google video generation failed; job_id=%s provider=%s", job_id, provider)
                primary_error=str(exc)[:800]
        elif provider == "local_cogvideox":
            try:
                runtime = local_video_backend_status()
                if not runtime.get("cuda_available"):
                    raise RuntimeError("Local CogVideoX requires a compatible CUDA GPU. This Render instance has no visible GPU; run CineForge on a GPU host before selecting this provider.")
                j.update(status="running",progress=5,updated_at=stamp(),stage="Loading local CogVideoX-2B model"); save_job(j)
                local_path = OUTPUT_DIR / (job_id + ".mp4")
                def local_progress(step, total):
                    total = max(1, int(total))
                    percent = 5 + int(85 * max(0, min(int(step), total)) / total)
                    report(percent, f"Local CogVideoX inference · step {step}/{total}")
                if duration > 6:
                    raise RuntimeError("CogVideoX-2B supports clips up to approximately 6 seconds in this pipeline. Choose 1–6 seconds.")
                requested_frames = int(j.get("settings", {}).get("num_frames", 8 * duration + 1))
                if requested_frames < 9 or (requested_frames - 1) % 8 != 0:
                    raise RuntimeError("CogVideoX frame count must be 8N+1 (for example 25 or 49).")
                generated_path = generate_local_cogvideox_video(
                    prompt=prompt,
                    output_path=str(local_path),
                    model_id=os.getenv("CINEFORGE_MODEL_ID", "THUDM/CogVideoX-2b"),
                    num_frames=requested_frames,
                    steps=int(j.get("settings", {}).get("inference_steps", 25)),
                    guidance=float(j.get("settings", {}).get("guidance_scale", 6.0)),
                    seed=int(j.get("settings", {}).get("seed", 42)),
                    progress_callback=local_progress,
                )
                video_bytes=Path(generated_path).read_bytes()
                j["settings"]["generation_mode"]="local_ai_video"
            except Exception as exc:
                logger.exception("Local CogVideoX generation failed; job_id=%s", job_id)
                primary_error=str(exc)[:800]
        elif provider == "agnes_video_25_flash":
            try:
                j.update(status="running",progress=5,updated_at=stamp(),stage="Submitting Agnes Video 2.5 Flash task"); save_job(j)
                video_bytes=generate_agnes_video(prompt=prompt,duration=duration,aspect_ratio=aspect_ratio,resolution=resolution,progress_callback=report)
                j["settings"]["generation_mode"]="ai_video"
            except Exception as exc:
                logger.exception("Agnes Video 2.5 Flash generation failed; job_id=%s provider=%s", job_id, provider)
                primary_error=str(exc)[:800]
        elif provider == "zhipu_cogvideox_flash":
            try:
                j.update(status="running",progress=5,updated_at=stamp(),stage="Submitting Zhipu CogVideoX-Flash video task"); save_job(j)
                video_bytes=generate_zhipu_video(
                    prompt=prompt,
                    duration=duration,
                    aspect_ratio=aspect_ratio,
                    resolution=resolution,
                    progress_callback=report
                )
                j["settings"]["generation_mode"]="ai_video"
            except Exception as exc:
                logger.exception("Zhipu CogVideoX-Flash generation failed; job_id=%s provider=%s", job_id, provider)
                primary_error=str(exc)[:800]
        elif provider != "scene_fallback":
            raise RuntimeError("Unknown CineForge video provider.")
        # Do not disguise a failed AI text-to-video request as narrated scene output.
        if video_bytes is None and provider in ("wan22_zerogpu", "ltx_zerogpu", "zhipu_cogvideox_flash", "agnes_video_25_flash", "local_cogvideox"):
            raise RuntimeError(primary_error or "The selected AI video provider did not return an MP4. No scene-renderer substitution was made.")
        if video_bytes is None and j.get("settings",{}).get("realistic_humans"):
            raise RuntimeError(primary_error or "Photorealistic human video requires a working AI video provider. The local scene renderer cannot create real human footage.")
        if video_bytes is None:
            if os.getenv("CINEFORGE_SCENE_FALLBACK","true").strip().lower() not in ("1","true","yes","on"):
                raise RuntimeError(primary_error or "AI video provider is unavailable and scene fallback is disabled.")
            report(12,"AI video unavailable; switching to built-in Python scene renderer")
            path=OUTPUT_DIR/(job_id+".mp4")
            video_bytes=generate_scene_video(prompt=prompt,output_path=str(path),duration=j.get("settings",{}).get("requested_duration",duration),aspect_ratio=aspect_ratio,progress_callback=report,voice_language=j.get("settings",{}).get("voice_language","en"),avatar_enabled=j.get("settings",{}).get("avatar_enabled",True))
            j["settings"]["generation_mode"]="scene_based"
            j["settings"]["fallback_reason"]=primary_error or "Scene-based mode selected."
        if len(video_bytes)<100 or b"ftyp" not in video_bytes[:64]:
            raise RuntimeError("Video output did not pass MP4 container validation.")
        OUTPUT_DIR.mkdir(parents=True,exist_ok=True); path=OUTPUT_DIR/(job_id+".mp4")
        path.write_bytes(video_bytes)
        mode=j["settings"].get("generation_mode","ai_video")
        j.update(status="completed",progress=100,updated_at=stamp(),stage="Ready · "+("Scene-based MP4" if mode=="scene_based" else "AI-generated MP4"),error=None,video_path=str(path))
        save_job(j)
    except Exception as exc:
        logger.exception("Video job failed; job_id=%s provider=%s", job_id, provider)
        error_text=str(exc)
        if provider=="ltx_zerogpu":
            retry_seconds=_quota_retry_seconds(error_text)
            if retry_seconds:
                retry_at=(datetime.now(timezone.utc)+timedelta(seconds=retry_seconds)).isoformat()
                j.setdefault("settings",{}).update({
                    "retry_at":retry_at,
                    "retry_after_seconds":retry_seconds,
                    "quota_blocked":True
                })
                j.update(stage="Quota unavailable · waiting for Hugging Face reset")
        j.update(status="failed",progress=0,updated_at=stamp(),stage=j.get("stage") or ("Failed · "+provider),error=f"{provider}: {error_text}"[:1200]); save_job(j)
@app.post("/prompt/analyze")
def prompt_analysis(req: PromptAnalysisRequest):
    try:
        result = analyze_prompt(
            raw_prompt=req.prompt,
            style=req.style,
            duration=req.duration,
            aspect_ratio=req.aspect_ratio,
            narration_language=req.narration_language
        )

        # Add the local labelled-example model as an advisory classifier.
        # Creator brief remains the source of scene content; retrieval examples
        # are never copied into the user's production plan.
        model_result = None
        try:
            from cineforge_model import analyze_prompt as classify_prompt
            model_result = classify_prompt(req.prompt)
            result["model_analysis"] = {
                "engine": model_result["engine"],
                "predicted_category": model_result["predicted_category"],
                "similarity_score": model_result["similarity_score"],
                "confidence_band": model_result["confidence_band"],
                "needs_review": model_result["needs_review"],
                "is_neural_model": False,
                "human_subject_detected": bool((model_result.get("human_realism") or {}).get("human_subject_detected"))
            }
            result["human_realism"] = model_result.get("human_realism") or {}
        except Exception as model_exc:
            logger.warning("Local prompt classifier unavailable: %s", model_exc)
            result["model_analysis"] = {
                "engine": "unavailable",
                "needs_review": True,
                "note": "Creator brief is available; local example classifier could not run."
            }

        # Only use retrieved label defaults when the match is sufficiently
        # similar. The user's explicit prompt and UI settings remain primary.
        label_brief = {}
        if model_result and not model_result.get("needs_review"):
            candidate = model_result.get("structured_brief_draft") or {}
            label_brief = {
                key: value for key, value in candidate.items()
                if value not in (None, "", "not specified", "unknown", [], {})
            }
        label_guidance = []
        if label_brief.get("realism"):
            label_guidance.append("Visual realism: " + str(label_brief["realism"]))
        if label_brief.get("visual_style"):
            label_guidance.append("Visual style: " + str(label_brief["visual_style"]))
        if label_brief.get("camera"):
            label_guidance.append("Suggested camera: " + str(label_brief["camera"]))
        if label_brief.get("lighting"):
            label_guidance.append("Suggested lighting: " + str(label_brief["lighting"]))
        if label_brief.get("continuity_constraints"):
            label_guidance.append("Continuity constraints: " + str(label_brief["continuity_constraints"]))
        human_realism = (model_result or {}).get("human_realism") or {}
        if human_realism.get("prompt_guidance"):
            label_guidance.append(human_realism["prompt_guidance"])
        label_guidance_text = " ".join(label_guidance)

        # Convert the creator brief's own sequence into a production-ready
        # scene outline. Keep scene timing within the requested total duration.
        sequence = result.get("sequence") or []
        total_seconds = int(result.get("duration_seconds") or req.duration)
        if sequence:
            base = total_seconds // len(sequence)
            remainder = total_seconds % len(sequence)
            scenes = []
            for index, beat in enumerate(sequence):
                camera = (
                    "wide establishing shot with a gentle push-in" if index == 0
                    else "medium tracking shot with stable framing" if index < len(sequence) - 1
                    else "clean closing composition with a gradual pull-back"
                )
                scene_prompt = (
                    f"{req.prompt.strip()}. {beat.get('direction', '')} "
                    f"Visual treatment: {result.get('style', req.style)}. "
                    f"Camera: {camera}. Lighting: {next((d['value'] for d in result.get('details', []) if d.get('label') == 'Lighting'), 'consistent natural lighting')}. "
                    f"Continuity: {result.get('continuity', 'Keep the subject and environment consistent.')} "
                    f"{label_guidance_text}"
                )
                scenes.append({
                    "scene_number": index + 1,
                    "time": beat.get("time", f"Scene {index + 1}"),
                    "beat": beat.get("beat", "Main action"),
                    "duration_seconds": base + (1 if index < remainder else 0),
                    "camera": camera,
                    "prompt": scene_prompt.strip()
                })
            result["production_plan"] = {
                "title": req.prompt.strip()[:80],
                "total_seconds": total_seconds,
                "aspect_ratio": req.aspect_ratio,
                "scene_count": len(scenes),
                "scenes": scenes,
                "continuity": result.get("continuity"),
                "audio": result.get("audio_plan"),
                "label_guidance": label_brief,
                "human_realism": human_realism,
                "human_realism_applied": bool(human_realism.get("human_subject_detected") and human_realism.get("prompt_guidance")),
                "label_guidance_applied": bool(label_guidance),
                "source": "CineForge creator brief + confidence-gated labelled-data guidance"
            }
        else:
            result["production_plan"] = {
                "title": req.prompt.strip()[:80],
                "total_seconds": total_seconds,
                "aspect_ratio": req.aspect_ratio,
                "scene_count": 0,
                "scenes": [],
                "source": "No scene sequence returned"
            }
        return result
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/model/evaluate")
def evaluate_prompt_model():
    """Run the local prompt-retrieval evaluation and return an in-app report."""
    try:
        from training_data.evaluate_model import evaluate
        dataset_path = Path(__file__).resolve().parent / "training_data" / "cineforge_prompt_labels.json"
        report = evaluate(dataset_path)
        report["model"] = "CineForge local retrieval baseline"
        report["model_type"] = "small-data example retrieval; not a neural model"
        report["dataset_examples"] = len(report.get("predictions", []))
        return report
    except Exception as exc:
        logger.exception("CineForge model evaluation failed")
        raise HTTPException(500, f"Model evaluation failed: {str(exc)[:300]}")


@app.post("/model/evaluate-human-realism")
def evaluate_human_realism_model():
    """Run text-only human-subject detection and guidance contract checks."""
    try:
        from training_data.evaluate_human_realism import evaluate
        report = evaluate()
        report["model"] = "CineForge human-realism prompt guidance"
        report["evaluation_scope"] = "text detection and guidance structure only"
        return report
    except Exception as exc:
        logger.exception("CineForge human-realism evaluation failed")
        raise HTTPException(500, f"Human-realism evaluation failed: {str(exc)[:300]}")


@app.post("/jobs",status_code=202)
def create_job(req:JobRequest):
    prompt=req.prompt.strip()
    if not prompt: raise HTTPException(400,"Prompt is required")
    provider=os.getenv("CINEFORGE_VIDEO_PROVIDER","local_cogvideox").strip().lower()
    if provider=="ltx_zerogpu":
        retry_at,blocked_job_id=_ltx_retry_state()
        if retry_at:
            seconds=max(0,int((retry_at-datetime.now(timezone.utc)).total_seconds()))
            hours,rem=divmod(seconds,3600); minutes,secs=divmod(rem,60)
            raise HTTPException(429,f"LTX-2.5 ZeroGPU quota cooldown is active. Retry in {hours:02d}:{minutes:02d}:{secs:02d} (UTC reset time {retry_at.isoformat()}). CineForge is holding repeat requests to avoid wasting quota.")
    if provider == "agnes_video_25_flash":
        if req.duration < 4 or req.duration > 12:
            raise HTTPException(400,"Agnes Video 2.5 Flash supports durations from 4 to 12 seconds.")
        if req.resolution != "720p":
            raise HTTPException(400,"Agnes Video 2.5 Flash currently supports 720p only.")
    if provider == "local_cogvideox":
        runtime = local_video_backend_status()
        if not runtime.get("cuda_available"):
            raise HTTPException(503, "Local CogVideoX is not available: this server has no compatible CUDA GPU. Deploy CineForge on a supported GPU host first.")
    if provider not in ("wan22_zerogpu","ltx_zerogpu","google_gemini","zhipu_cogvideox_flash","agnes_video_25_flash","local_cogvideox","scene_fallback"):
        raise HTTPException(503,"Unsupported CineForge video provider.")
    duration=int(req.duration) if provider == "agnes_video_25_flash" else (min(float(req.duration),5.0) if provider in ("wan22_zerogpu","zhipu_cogvideox_flash") else (min(float(req.duration),1.0) if provider == "ltx_zerogpu" else int(req.duration)))
    now=stamp(); jid=str(uuid.uuid4())
    provider_label={"wan22_zerogpu":"Wan 2.2 Remix · Hugging Face ZeroGPU (1–5 sec)","ltx_zerogpu":"Lightricks LTX-2.5 ZeroGPU · free-tier short test clip","google_gemini":"Google Gemini Omni with automatic scene fallback","zhipu_cogvideox_flash":"Zhipu CogVideoX-Flash · free-listed asynchronous video API","agnes_video_25_flash":"Agnes Video 2.5 Flash · 720P limited-time free promotion","local_cogvideox":"CineForge Local AI · CogVideoX-2B (CUDA required)","scene_fallback":"CineForge Python scene renderer"}[provider]
    j={"job_id":jid,"prompt":prompt,"provider":provider,"status":"queued","progress":0,"stage":"Queued for "+provider_label,"created_at":now,"updated_at":now,"error":None,"video_path":None,"settings":{"duration":duration,"requested_duration":req.duration,"aspect_ratio":req.aspect_ratio,"resolution":req.resolution,"provider":provider,"generation_mode":"pending",**req.settings}}
    with lock: jobs[jid]=j; save_job(j)
    threading.Thread(target=run_video_job,args=(jid,prompt,duration,req.aspect_ratio,req.resolution),daemon=True).start()
    return {"job_id":jid,"status":"queued","created_at":now,"provider":provider_label,"model":"FX-FeiHou/wan2.2-Remix" if provider=="wan22_zerogpu" else (MODEL_ID if provider=="ltx_zerogpu" else ("gemini-omni-1.2-flash" if provider=="google_gemini" else ("cogvideox-flash" if provider=="zhipu_cogvideox_flash" else ("agnes-video-2.5-flash" if provider=="agnes_video_25_flash" else (os.getenv("CINEFORGE_MODEL_ID", "THUDM/CogVideoX-2b") if provider=="local_cogvideox" else "CineForge Python scene renderer"))))),"effective_duration_seconds":duration}

@app.get("/jobs/{job_id}")
def get_job(job_id:str):
    j=jobs.get(job_id)
    if not j: raise HTTPException(404,"Job not found")
    return public_job(j)

@app.get("/jobs/{job_id}/video")
def get_video(job_id:str):
    j=jobs.get(job_id)
    if not j or j.get("status")!="completed": raise HTTPException(404,"Video not available")
    p=j.get("video_path")
    if not p or not Path(p).is_file(): raise HTTPException(404,"Video file missing")
    return FileResponse(p,media_type="video/mp4",filename=f"cineforge-{job_id}.mp4")

def bridge_enabled(): return bool(os.getenv("CINEFORGE_FREE_GPU_BRIDGE_TOKEN","").strip())
def bridge_auth(authorization):
    token=os.getenv("CINEFORGE_FREE_GPU_BRIDGE_TOKEN","")
    if not token or not authorization or not secrets.compare_digest(authorization.replace("Bearer ","",1),token): raise HTTPException(401,"Invalid bridge token")

@app.post("/bridge/heartbeat")
def heartbeat(authorization:str|None=Header(default=None)):
    global bridge_last_seen
    bridge_auth(authorization); bridge_last_seen=time.time()
    return {"ok":True,"server_time":stamp()}

@app.get("/bridge/status")
def bridge_status():
    online=bridge_last_seen is not None and time.time()-bridge_last_seen<90
    return {"enabled":bridge_enabled(),"worker_online":online,"processing_enabled":processing_enabled,"last_seen":bridge_last_seen,"seconds_since_heartbeat":time.time()-bridge_last_seen if online else None}

class WorkerControlRequest(BaseModel):
    enabled:bool

@app.get("/bridge/control")
def get_worker_control(authorization:str|None=Header(default=None)):
    bridge_auth(authorization)
    return {"processing_enabled":processing_enabled,"worker_online":bridge_last_seen is not None and time.time()-bridge_last_seen<90}

@app.post("/bridge/control")
def set_worker_control(req:WorkerControlRequest,authorization:str|None=Header(default=None)):
    global processing_enabled
    bridge_auth(authorization)
    processing_enabled=req.enabled
    return {"ok":True,"processing_enabled":processing_enabled}

@app.post("/bridge/claim")
def claim(authorization:str|None=Header(default=None)):
    bridge_auth(authorization)
    if not processing_enabled: return {"job":None,"processing_enabled":False}
    with lock:
        for jid in list(submitted):
            j=jobs.get(jid)
            if j and j["status"]=="queued":
                j.update(status="running",progress=1,updated_at=stamp()); save_job(j)
                return {"job":{**public_job(j),"settings":j.get("settings",{})}}
    return {"job":None}

@app.post("/bridge/result/{job_id}")
async def bridge_result(job_id:str,video:UploadFile=File(...),authorization:str|None=Header(default=None)):
    bridge_auth(authorization); j=jobs.get(job_id)
    if not j: raise HTTPException(404,"Job not found")
    data=await video.read(500*1024*1024+1)
    if len(data)>500*1024*1024 or len(data)<100 or b"ftyp" not in data[:64]: raise HTTPException(400,"Invalid MP4 payload")
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True); path=OUTPUT_DIR/f"{job_id}.mp4"; path.write_bytes(data)
    j.update(status="completed",progress=100,updated_at=stamp(),error=None,video_path=str(path)); save_job(j)
    return {"ok":True,"job":public_job(j)}

@app.post("/bridge/fail/{job_id}")
def bridge_fail(job_id:str,req:FailRequest,authorization:str|None=Header(default=None)):
    bridge_auth(authorization); j=jobs.get(job_id)
    if not j: raise HTTPException(404,"Job not found")
    j.update(status="failed",updated_at=stamp(),error=req.error); save_job(j)
    return {"ok":True,"job":public_job(j)}
