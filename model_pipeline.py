"""Video generation: self-hosted CUDA runtime (preferred when enabled) or optional HF routing."""
import os, base64, requests, ipaddress, subprocess

MODEL_ID = os.getenv("CINEFORGE_MODEL_ID", "THUDM/CogVideoX-2b")
HF_ROUTER_URL = "https://router.huggingface.co/v1/video/generations"
_PIPELINE = None
_PIPELINE_MODEL = None

def self_hosted_enabled():
    return os.getenv("CINEFORGE_RUNTIME", "self_hosted").strip().lower() in ("self_hosted","local","cuda")

def backend_status():
    endpoint=os.getenv("HF_ENDPOINT_URL","").strip()
    cuda=False
    try:
        import torch
        cuda=torch.cuda.is_available()
    except Exception: pass
    token=bool(os.getenv("HF_TOKEN","").strip())
    if self_hosted_enabled():
        backend="self_hosted_cuda" if cuda else "self_hosted_unavailable"
        ready=cuda
        hint="Self-hosted CUDA runtime detected; model loading and generation still require a test." if cuda else "Self-hosted mode is selected, but this host has no visible CUDA GPU."
    else:
        backend="huggingface_router" if token else ("custom_endpoint" if endpoint else ("local_cuda" if cuda else "unavailable"))
        ready=bool(token or endpoint or cuda)
        hint="Provider access, model compatibility and quotas are not confirmed by token presence." if token else "Configure an endpoint or GPU."
    gpu_name=None
    total_vram_gb=None
    if cuda:
        try:
            gpu_name=torch.cuda.get_device_name(0)
            total_vram_gb=round(torch.cuda.get_device_properties(0).total_memory/(1024**3),2)
        except Exception:
            pass
    return {"backend":backend,"endpoint_configured":bool(endpoint),"huggingface_token_configured":token,"cuda_available":cuda,"gpu_name":gpu_name,"total_vram_gb":total_vram_gb,"generation_ready":ready,"self_hosted":self_hosted_enabled(),"hint":hint}

def _raise_provider_error(response):
    if response.ok:return
    detail=None
    try:
        payload=response.json();detail=payload.get("error") or payload.get("message") or payload.get("detail")
        if isinstance(detail,dict): detail=detail.get("message") or str(detail)
    except Exception:pass
    detail=detail or (response.text[:300] if response.text else response.reason)
    status=response.status_code
    label="Provider request rejected"
    if status==429:label="Provider rate limit or quota reached"
    elif status in (401,403):label="Provider authorization or access denied"
    elif status in (404,410):label="Model or endpoint not found"
    elif status>=500:label="Provider service error"
    raise RuntimeError(f"{label} (HTTP {status}): {str(detail)[:400]}")

def _extract_video(response):
    content_type=response.headers.get("content-type","").lower()
    if "json" not in content_type:return response.content
    data=response.json();encoded=data.get("video_base64") or data.get("video")
    if encoded:
        if encoded.startswith("data:"):encoded=encoded.split(",",1)[1]
        return base64.b64decode(encoded)
    video_url=data.get("video_url") or data.get("url")
    if video_url:
        from urllib.parse import urlparse
        parsed=urlparse(video_url);host=(parsed.hostname or "").lower().rstrip(".")
        if parsed.scheme!="https" or not host or parsed.username or parsed.password:raise RuntimeError("Invalid video download URL.")
        if host in ("localhost","localhost.localdomain") or host.endswith((".localhost",".local")):raise RuntimeError("Non-public video download host.")
        try:
            if not ipaddress.ip_address(host).is_global:raise RuntimeError("Non-public video download host.")
        except ValueError:pass
        token=os.getenv("HF_TOKEN","");downloaded=requests.get(video_url,headers={"Authorization":"Bearer "+token} if token else {},timeout=(20,180),allow_redirects=False,stream=True)
        if downloaded.is_redirect:raise RuntimeError("Redirected video download rejected.")
        downloaded.raise_for_status();chunks=[];size=0
        for chunk in downloaded.iter_content(chunk_size=1024*1024):
            if chunk:
                size+=len(chunk)
                if size>500*1024*1024:raise RuntimeError("Video download exceeded 500 MB.")
                chunks.append(chunk)
        return b"".join(chunks)
    raise RuntimeError("Provider response contained no video.")

def _verify_video_file(output_path):
    """Verify container signature and decode a frame before marking output usable."""
    if not os.path.isfile(output_path) or os.path.getsize(output_path)<128:
        raise RuntimeError("Video output is missing or too small.")
    with open(output_path,"rb") as source:
        header=source.read(64)
    if b"ftyp" not in header:
        raise RuntimeError("Output is not recognized as an MP4 container.")
    try:
        import imageio_ffmpeg
        ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
        result=subprocess.run([ffmpeg,"-v","error","-i",output_path,"-frames:v","1","-f","null","-"],
            capture_output=True,text=True,timeout=90)
        if result.returncode!=0:
            raise RuntimeError("MP4 decode validation failed: "+(result.stderr or "")[:300])
    except RuntimeError:raise
    except Exception as exc:raise RuntimeError("MP4 validation could not run: "+str(exc)[:250]) from None
    return output_path

def _save_video_bytes(content,output_path):
    if not content or len(content)<128:raise RuntimeError("Inference returned an empty or short video.")
    if b"ftyp" not in content[:64]:
        raise RuntimeError("Response does not appear to be an MP4 video container.")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)),exist_ok=True)
    with open(output_path,"wb") as out:out.write(content)
    return _verify_video_file(output_path)

def load_model(model_id=MODEL_ID):
    global _PIPELINE,_PIPELINE_MODEL
    import torch
    if not torch.cuda.is_available():raise RuntimeError("Self-hosted mode requires a compatible CUDA GPU; this host has none.")
    if _PIPELINE is not None and _PIPELINE_MODEL==model_id:return _PIPELINE
    from diffusers import CogVideoXPipeline
    pipe=CogVideoXPipeline.from_pretrained(model_id,torch_dtype=torch.float16)
    pipe.enable_model_cpu_offload()
    try:pipe.vae.enable_tiling()
    except Exception:pass
    try:pipe.vae.enable_slicing()
    except Exception:pass
    try:pipe.set_progress_bar_config(disable=True)
    except Exception:pass
    _PIPELINE=pipe;_PIPELINE_MODEL=model_id
    return pipe

def generate_remote(prompt,output_path,model_id,num_frames,steps,guidance,seed):
    endpoint=os.getenv("HF_ENDPOINT_URL","").strip();token=os.getenv("HF_TOKEN","").strip()
    if endpoint:
        headers={"Accept":"video/mp4"}
        if token:headers["Authorization"]="Bearer "+token
        payload={"inputs":prompt,"parameters":{"model_id":model_id,"num_frames":num_frames,"num_inference_steps":steps,"guidance_scale":guidance,"seed":seed}}
        try:response=requests.post(endpoint,json=payload,headers=headers,timeout=(20,900))
        except requests.RequestException as exc:raise RuntimeError("Endpoint request failed: "+str(exc)[:300]) from None
        _raise_provider_error(response);return _save_video_bytes(_extract_video(response),output_path)
    if not token:raise RuntimeError("HF_TOKEN is not configured.")
    from huggingface_hub import InferenceClient
    client=InferenceClient(provider=os.getenv("HF_VIDEO_PROVIDER","auto").strip() or "auto",api_key=token,timeout=900)
    try:content=client.text_to_video(prompt,model=model_id,guidance_scale=guidance,num_frames=num_frames,num_inference_steps=steps,seed=seed)
    except Exception as exc:
        message=str(exc).strip()
        if "402" in message or "Payment Required" in message or "pre-paid credits" in message.lower() or "purchase credits" in message.lower():raise RuntimeError("Provider requires credits or paid access (HTTP 402). No video generated.") from None
        raise RuntimeError("Provider request failed: "+message[:500]) from None
    return _save_video_bytes(content,output_path)

def generate_video(prompt,output_path="outputs/video.mp4",model_id=MODEL_ID,num_frames=25,steps=25,guidance=6.0,seed=42,progress_callback=None):
    if self_hosted_enabled():
        import torch
        from diffusers.utils import export_to_video
        pipe=load_model(model_id)
        generator=torch.Generator(device="cuda").manual_seed(seed)
        if progress_callback:progress_callback(0,steps)
        def _step_callback(_pipe, step_index, _timestep, callback_kwargs):
            if progress_callback:
                progress_callback(min(step_index+1,steps),steps)
            return callback_kwargs
        frames=pipe(
            prompt=prompt,
            num_frames=num_frames,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=generator,
            callback_on_step_end=_step_callback,
            callback_on_step_end_tensor_inputs=["latents"],
        ).frames[0]
        os.makedirs(os.path.dirname(os.path.abspath(output_path)),exist_ok=True)
        export_to_video(frames,output_path,fps=8)
        _verify_video_file(output_path)
        if progress_callback:progress_callback(steps,steps)
        return output_path
    if os.getenv("HF_ENDPOINT_URL","").strip() or os.getenv("HF_TOKEN","").strip():
        if progress_callback:progress_callback(0,steps)
        result=generate_remote(prompt,output_path,model_id,num_frames,steps,guidance,seed)
        if progress_callback:progress_callback(steps,steps)
        return result
    raise RuntimeError("No runtime configured. Set CINEFORGE_RUNTIME=self_hosted on a CUDA host.")

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("prompt");parser.add_argument("--output",default="outputs/video.mp4");parser.add_argument("--model",default=MODEL_ID);parser.add_argument("--frames",type=int,default=25);parser.add_argument("--steps",type=int,default=25);args=parser.parse_args()
    print(generate_video(args.prompt,args.output,args.model,args.frames,args.steps))
