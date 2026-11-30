"""Local CUDA or managed endpoint text-to-video pipeline."""
import os, base64, requests

MODEL_ID = "THUDM/CogVideoX-2b"

def backend_status():
    endpoint=os.getenv("HF_ENDPOINT_URL","").strip()
    cuda=False
    try:
        import torch
        cuda=torch.cuda.is_available()
    except Exception:
        pass
    return {"backend":"managed_endpoint" if endpoint else ("local_cuda" if cuda else "unavailable"),
            "endpoint_configured":bool(endpoint),"cuda_available":cuda,
            "generation_ready":bool(endpoint or cuda),
            "hint":("Managed endpoint configured; test generation verifies compatibility." if endpoint else
                    "No endpoint configured; local CUDA is required.")}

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
        token=os.getenv("HF_TOKEN","").strip()
        headers={"Authorization":"Bearer "+token} if token else {}
        downloaded=requests.get(video_url,headers=headers,timeout=(20,180))
        downloaded.raise_for_status()
        return downloaded.content
    raise RuntimeError("Endpoint JSON response did not contain video_base64, video, or video_url.")

def generate_remote(prompt, output_path, model_id, num_frames, steps, guidance, seed):
    endpoint=os.getenv("HF_ENDPOINT_URL","").strip()
    if not endpoint: raise RuntimeError("Managed endpoint is not configured.")
    token=os.getenv("HF_TOKEN","").strip()
    headers={"Accept":"video/mp4"}
    if token: headers["Authorization"]="Bearer "+token
    payload={"inputs":prompt,"parameters":{"model_id":model_id,"num_frames":num_frames,
             "num_inference_steps":steps,"guidance_scale":guidance,"seed":seed}}
    try:
        response=requests.post(endpoint,json=payload,headers=headers,timeout=(20,900))
        response.raise_for_status()
        content=_extract_video(response)
    except requests.RequestException as exc:
        raise RuntimeError(f"Managed inference request failed: {exc}") from exc
    except (ValueError,KeyError) as exc:
        raise RuntimeError(f"Managed inference response could not be decoded: {exc}") from exc
    if not content or len(content)<128:
        raise RuntimeError("Managed inference returned an empty or very short video.")
    if content[:4] != b"\\x00\\x00\\x00\\x00" and b"ftyp" not in content[:16]:
        if content[:4] in (b"<htm",b"<xml") or content[:5].lower()==b"<html":
            raise RuntimeError("Endpoint returned a webpage, not a video. Check endpoint URL and credentials.")
        raise RuntimeError("Endpoint response does not appear to be an MP4 file.")
    with open(output_path,"wb") as out: out.write(content)
    return output_path

def load_model(model_id=MODEL_ID):
    import torch
    from diffusers import CogVideoXPipeline
    from diffusers.utils import export_to_video
    if not torch.cuda.is_available():
        raise RuntimeError("No compatible local GPU. Configure managed inference on the server.")
    pipeline=CogVideoXPipeline.from_pretrained(model_id,torch_dtype=torch.float16)
    pipeline.enable_model_cpu_offload(); pipeline.vae.enable_tiling(); pipeline.vae.enable_slicing()
    return pipeline

def generate_video(prompt, output_path="outputs/video.mp4", model_id=MODEL_ID,
                   num_frames=25, steps=25, guidance=6.0, seed=42, progress_callback=None):
    if os.getenv("HF_ENDPOINT_URL","").strip():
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
