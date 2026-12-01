"""Text-to-video generation via Hugging Face Inference Providers or local CUDA."""
import os, base64, requests, ipaddress

MODEL_ID = os.getenv("CINEFORGE_MODEL_ID", "Wan-AI/Wan2.2-TI2V-5B")
HF_ROUTER_URL = "https://router.huggingface.co/v1/video/generations"


def backend_status():
    endpoint=os.getenv("HF_ENDPOINT_URL","").strip()
    cuda=False
    try:
        import torch
        cuda=torch.cuda.is_available()
    except Exception:
        pass
    token=bool(os.getenv("HF_TOKEN","").strip())
    return {"backend":"huggingface_router" if token else ("custom_endpoint" if endpoint else ("local_cuda" if cuda else "unavailable")),
            "endpoint_configured":bool(endpoint),"huggingface_token_configured":token,
            "cuda_available":cuda,"generation_ready":bool(token or endpoint or cuda),
            "hint":"Token configured; provider access, model availability and billing/credits must be verified per request." if token else "Configure HF_TOKEN for routed inference or a compatible endpoint/local GPU."}


def _raise_provider_error(response):
    if response.ok:
        return
    detail=None
    try:
        payload=response.json()
        detail=payload.get("error") or payload.get("message") or payload.get("detail")
        if isinstance(detail,dict):
            detail=detail.get("message") or str(detail)
    except Exception:
        detail=None
    if not detail:
        detail=response.text[:300] if response.text else response.reason
    status=response.status_code
    if status==429:
        label="Provider rate limit or quota reached"
    elif status in (401,403):
        label="Provider authorization or access denied"
    elif status in (404,410):
        label="Model or endpoint not found"
    elif status>=500:
        label="Provider service error"
    else:
        label="Provider request rejected"
    raise RuntimeError(f"{label} (HTTP {status}): {str(detail)[:400]}")


def _extract_video(response):
    content_type=response.headers.get("content-type","").lower()
    if "json" not in content_type:
        return response.content
    data=response.json()
    encoded=data.get("video_base64") or data.get("video")
    if encoded:
        if isinstance(encoded,str) and encoded.startswith("data:"):
            encoded=encoded.split(",",1)[1]
        return base64.b64decode(encoded)
    video_url=data.get("video_url") or data.get("url")
    if video_url:
        from urllib.parse import urlparse
        parsed=urlparse(video_url)
        host=(parsed.hostname or "").lower().rstrip(".")
        if parsed.scheme != "https" or not host or parsed.username or parsed.password:
            raise RuntimeError("Provider returned an invalid video download URL (HTTPS required).")
        if host in ("localhost","localhost.localdomain") or host.endswith(".localhost") or host.endswith(".local"):
            raise RuntimeError("Provider returned a non-public video download host.")
        try:
            address=ipaddress.ip_address(host)
            if not address.is_global:
                raise RuntimeError("Provider returned a non-public video download host.")
        except ValueError:
            pass
        token=os.getenv("HF_TOKEN","").strip()
        headers={"Authorization":"Bearer "+token} if token else {}
        downloaded=requests.get(video_url,headers=headers,timeout=(20,180),allow_redirects=False,stream=True)
        if downloaded.is_redirect:
            raise RuntimeError("Provider returned a redirect for the video download. Please retry.")
        downloaded.raise_for_status()
        chunks=[]; size=0
        for chunk in downloaded.iter_content(chunk_size=1024*1024):
            if chunk:
                size+=len(chunk)
                if size>500*1024*1024:
                    raise RuntimeError("Provider video download exceeded the 500 MB limit.")
                chunks.append(chunk)
        return b"".join(chunks)
    raise RuntimeError("Provider response did not contain video bytes or a video URL.")


def _save_video_bytes(content,output_path):
    if not content or len(content)<128:
        raise RuntimeError("Inference returned an empty or very short video.")
    if b"ftyp" not in content[:64] and not content[:4]==bytes.fromhex("1a45dfa3"):
        if content[:4] in (b"<htm",b"<xml") or content[:5].lower()==b"<html":
            raise RuntimeError("Provider returned a webpage, not a video. Check token and provider/model access.")
        raise RuntimeError("Response does not appear to be a video container. Provider may return unsupported format or an error payload.")
    with open(output_path,"wb") as out: out.write(content)
    return output_path


def generate_remote(prompt, output_path, model_id, num_frames, steps, guidance, seed):
    endpoint=os.getenv("HF_ENDPOINT_URL","").strip()
    token=os.getenv("HF_TOKEN","").strip()
    if endpoint:
        headers={"Accept":"video/mp4"}
        if token: headers["Authorization"]="Bearer "+token
        payload={"inputs":prompt,"parameters":{"model_id":model_id,"num_frames":num_frames,
                 "num_inference_steps":steps,"guidance_scale":guidance,"seed":seed}}
        try:
            response=requests.post(endpoint,json=payload,headers=headers,timeout=(20,900))
        except requests.RequestException as exc:
            raise RuntimeError("Could not reach the configured inference endpoint: "+str(exc)[:300]) from None
    else:
        if not token:
            raise RuntimeError("Hugging Face token is not configured. Generation may also require provider credits or billing.")
        # Hugging Face routing uses its SDK to select a supported text-to-video provider.
        from huggingface_hub import InferenceClient
        provider=os.getenv("HF_VIDEO_PROVIDER","auto").strip() or "auto"
        client=InferenceClient(provider=provider,api_key=token,timeout=900)
        try:
            content=client.text_to_video(prompt,model=model_id,guidance_scale=guidance,
                num_frames=num_frames,num_inference_steps=steps,seed=seed)
        except Exception as exc:
            message=str(exc).strip()
            # Do not retry or obscure provider billing/credit refusals.
            if "402" in message or "Payment Required" in message or "pre-paid credits" in message.lower() or "purchase credits" in message.lower():
                raise RuntimeError("Video provider requires credits or paid access (HTTP 402). No video was generated; automatic retries are disabled for this request.") from None
            message=message[:500] if message else exc.__class__.__name__
            raise RuntimeError("Video provider request failed: "+message) from None
        return _save_video_bytes(content,output_path)
    _raise_provider_error(response)
    content=_extract_video(response)
    return _save_video_bytes(content,output_path)


def load_model(model_id=MODEL_ID):
    import torch
    from diffusers import CogVideoXPipeline
    if not torch.cuda.is_available():
        raise RuntimeError("No compatible local GPU. Configure Hugging Face routed inference or an endpoint.")
    pipeline=CogVideoXPipeline.from_pretrained(model_id,torch_dtype=torch.float16)
    pipeline.enable_model_cpu_offload(); pipeline.vae.enable_tiling(); pipeline.vae.enable_slicing()
    return pipeline


def generate_video(prompt, output_path="outputs/video.mp4", model_id=MODEL_ID,
                   num_frames=25, steps=25, guidance=6.0, seed=42, progress_callback=None):
    if os.getenv("HF_ENDPOINT_URL","").strip() or os.getenv("HF_TOKEN","").strip():
        if progress_callback: progress_callback(0,steps)
        result=generate_remote(prompt,output_path,model_id,num_frames,steps,guidance,seed)
        if progress_callback: progress_callback(steps,steps)
        return result
    import torch
    from diffusers.utils import export_to_video
    pipeline=load_model(model_id)
    generator=torch.Generator(device="cuda").manual_seed(seed)
    frames=pipeline(prompt=prompt,num_frames=num_frames,num_inference_steps=steps,
        guidance_scale=guidance,generator=generator,
        callback_on_step_end=(lambda pipe,step,timestep,kwargs:
          (progress_callback(step+1,steps) if progress_callback else None,kwargs)[1])).frames[0]
    export_to_video(frames,output_path,fps=8)
    return output_path

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("prompt");parser.add_argument("--output",default="outputs/video.mp4");parser.add_argument("--model",default=MODEL_ID);parser.add_argument("--frames",type=int,default=25);parser.add_argument("--steps",type=int,default=25);args=parser.parse_args()
    print(generate_video(args.prompt,args.output,args.model,args.frames,args.steps))
