"""CineForge GPU worker. Run this process on a CUDA-capable GPU host."""
import os, time, tempfile, pathlib, threading, requests, torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video

API=os.environ['CINEFORGE_API_URL'].rstrip('/')
TOKEN=os.environ['CINEFORGE_FREE_GPU_BRIDGE_TOKEN']
MODEL=os.getenv('CINEFORGE_MODEL_ID','THUDM/CogVideoX-2b')
HEADERS={'Authorization':'Bearer '+TOKEN}
if not torch.cuda.is_available(): raise SystemExit('CUDA GPU not detected. Run this worker on a compatible NVIDIA GPU host.')
print('Loading',MODEL,'on',torch.cuda.get_device_name(0),flush=True)
pipe=CogVideoXPipeline.from_pretrained(MODEL,torch_dtype=torch.float16).to('cuda')
pipe.enable_attention_slicing()
print('CineForge GPU worker ready',flush=True)

def heartbeat_loop():
    while True:
        try: requests.post(API+'/bridge/heartbeat',headers=HEADERS,timeout=20).raise_for_status()
        except Exception as exc: print('Heartbeat error:',repr(exc),flush=True)
        time.sleep(20)

threading.Thread(target=heartbeat_loop,daemon=True).start()

while True:
    try:
        response=requests.post(API+'/bridge/claim',headers=HEADERS,timeout=30)
        response.raise_for_status(); job=response.json().get('job')
        if not job:
            time.sleep(5); continue
        job_id=job['job_id']; settings=job.get('settings') or {}
        print('Rendering',job_id,flush=True)
        try:
            generator=torch.Generator(device='cuda').manual_seed(int(settings.get('seed') or 42))
            result=pipe(prompt=job['prompt'],num_frames=int(settings.get('frames',16)),num_inference_steps=int(settings.get('steps',30)),guidance_scale=float(settings.get('guidance',6.0)),generator=generator)
            with tempfile.TemporaryDirectory() as tmp:
                path=pathlib.Path(tmp)/'result.mp4'
                export_to_video(result.frames[0],str(path),fps=8)
                with path.open('rb') as stream:
                    upload=requests.post(API+'/bridge/result/'+job_id,headers=HEADERS,files={'video':('cineforge.mp4',stream,'video/mp4')},timeout=900)
                upload.raise_for_status()
            print('Completed',job_id,flush=True)
        except Exception as exc:
            requests.post(API+'/bridge/fail/'+job_id,headers=HEADERS,json={'error':str(exc)[:1500]},timeout=30)
            print('Failed',job_id,repr(exc),flush=True)
    except Exception as exc:
        print('Worker connection error:',repr(exc),flush=True); time.sleep(10)