"""CPU-friendly procedural scene-to-MP4 fallback for CineForge.

This creates clearly labelled motion-graphics scenes, not photorealistic AI footage.
"""
import math
import os
import re
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

FPS = 20


def _font(size):
    for name in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _kind(prompt):
    p = prompt.lower()
    if re.search(r"ocean|sea|beach|wave|underwater|boat", p): return "ocean"
    if re.search(r"forest|tree|wood|jungle|garden", p): return "forest"
    if re.search(r"space|planet|galaxy|astronaut|star", p): return "space"
    if re.search(r"mountain|snow|alpine|hill", p): return "mountain"
    return "city"


def _gradient(draw, w, h, top, bottom):
    for y in range(h):
        q = y / max(1, h - 1)
        c = tuple(int(top[i] * (1-q) + bottom[i] * q) for i in range(3))
        draw.line((0, y, w, y), fill=c)


def _scene_frame(kind, prompt, w, h, t, shot):
    im = Image.new("RGB", (w, h), "#101827")
    d = ImageDraw.Draw(im)
    drift = (t * (8 + shot * 5)) % w
    if kind == "ocean":
        _gradient(d, w, h, (20, 49, 91), (238, 145, 105))
        sun = (int(w*.72 - drift*.08), int(h*.25))
        r = max(18, int(min(w,h)*.075))
        d.ellipse((sun[0]-r,sun[1]-r,sun[0]+r,sun[1]+r), fill=(255,220,157))
        horizon = int(h*.43)
        d.rectangle((0,horizon,w,h), fill=(22,91,132))
        for k in range(22):
            y = horizon + k*(h-horizon)//22
            pts=[]
            for x in range(0,w+8,8):
                yy=y+math.sin(x*.025+k*.5+t*1.8)*5+math.sin(x*.012-t)*3
                pts.append((x,int(yy)))
            d.line(pts, fill=(90,190,211), width=max(1,w//500))
        d.polygon([(0,int(h*.84)),(w,int(h*.78)),(w,h),(0,h)], fill=(35,65,82))
    elif kind == "forest":
        _gradient(d,w,h,(20,57,62),(120,153,103))
        d.rectangle((0,int(h*.7),w,h),fill=(34,79,57))
        for layer in range(4):
            base=int(h*(.68+layer*.07))
            step=max(34,w//12)
            for x0 in range(-step,w+step,step):
                x=x0-int(drift*(.25+layer*.16))%step
                hh=int(h*(.22+.05*((x0//step+layer)%3)))
                col=[(16,61,56),(23,83,67),(37,105,75),(48,119,79)][layer]
                d.polygon([(x,base-hh),(x-step//2,base),(x+step//2,base)],fill=col)
        for i in range(18):
            x=int((i*83+drift*1.7)%(w+1)); y=int((i*47+t*9)%(h*.7))
            d.ellipse((x,y,x+3,y+3),fill=(255,224,145))
    elif kind == "space":
        _gradient(d,w,h,(5,8,29),(28,20,62))
        for i in range(100):
            x=int((i*97+drift*.3)%(w+1)); y=(i*53)%h
            d.ellipse((x,y,x+2,y+2),fill=(210,220,255))
        cx,cy=int(w*.62),int(h*.38); r=int(min(w,h)*.17)
        d.ellipse((cx-r,cy-r,cx+r,cy+r),fill=(117,101,191))
        d.ellipse((cx-r//2,cy-r//2,cx+r//2,cy+r//2),fill=(78,67,146))
        d.ellipse((cx-r*2,cy-r//5,cx+r*2,cy+r//5),outline=(222,186,255),width=max(2,w//180))
    elif kind == "mountain":
        _gradient(d,w,h,(38,76,119),(195,166,145))
        d.ellipse((int(w*.72),int(h*.16),int(w*.84),int(h*.28)),fill=(255,231,185))
        for layer,col in enumerate(((83,111,137),(55,83,112),(34,62,87))):
            base=int(h*(.58+layer*.13))
            pts=[(0,base)]
            for x in range(0,w+1,max(12,w//24)):
                y=base-int(abs(math.sin(x*.008+layer*1.7))*h*(.22-layer*.035))
                pts.append((x,y))
            pts.extend([(w,h),(0,h)])
            d.polygon(pts,fill=col)
    else:
        _gradient(d,w,h,(15,31,64),(201,112,91))
        horizon=int(h*.64)
        d.ellipse((int(w*.69),int(h*.17),int(w*.85),int(h*.33)),fill=(255,211,151))
        d.rectangle((0,horizon,w,h),fill=(17,29,49))
        step=max(24,w//13)
        for i,x0 in enumerate(range(-step,w+step,step)):
            x=x0-int(drift*(.18+(i%3)*.1))%step
            bh=int(h*(.15+((i*17)%11)/40))
            d.rectangle((x,horizon-bh,x+step-3,horizon),fill=(25,48,75))
            for wy in range(horizon-bh+8,horizon-5,14):
                for wx in range(x+5,x+step-7,10):
                    if (wx+wy+i)%3: d.rectangle((wx,wy,wx+3,wy+5),fill=(255,207,135))
    # Subtle camera push-in simulated with a moving translucent vignette.
    shade=Image.new("RGBA",(w,h),(0,0,0,0))
    sd=ImageDraw.Draw(shade)
    sd.rectangle((0,0,w,h),fill=(0,0,0,22+shot*5))
    im=Image.alpha_composite(im.convert("RGBA"),shade).convert("RGB")
    d=ImageDraw.Draw(im)
    title=(prompt.strip().split(".")[0] or "CineForge scene").strip()
    title=re.sub(r"\\s+"," ",title)[:72]
    font_size=max(14,w//28)
    font=_font(font_size)
    # Keep a compact title panel clear of the main visual.
    panel_y=int(h*.78)
    d.rounded_rectangle((int(w*.06),panel_y,int(w*.94),int(h*.94)),radius=14,fill=(5,10,20))
    words=title.split(); lines=[]; line=""
    for word in words:
        candidate=(line+" "+word).strip()
        if d.textbbox((0,0),candidate,font=font)[2] > w*.78 and line:
            lines.append(line); line=word
        else: line=candidate
    if line: lines.append(line)
    y=panel_y+10
    for line in lines[:2]:
        d.text((int(w*.09),y),line,font=font,fill=(255,255,255))
        y+=font_size+4
    d.text((int(w*.09),int(h*.91)),"CINEFORGE  •  SCENE-BASED VIDEO",font=_font(max(9,w//75)),fill=(180,205,230))
    return im


def generate_scene_video(prompt, output_path, duration=5, aspect_ratio="9:16", progress_callback=None):
    prompt=(prompt or "").strip()
    if len(prompt)<3: raise ValueError("Enter a longer video prompt.")
    duration=max(3,min(int(duration),15))
    if aspect_ratio=="16:9": w,h=854,480
    elif aspect_ratio=="1:1": w,h=640,640
    else: w,h=480,854
    out=Path(output_path)
    out.parent.mkdir(parents=True,exist_ok=True)
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    command=[ffmpeg,"-y","-loglevel","error","-f","rawvideo","-vcodec","rawvideo",
             "-s",f"{w}x{h}","-pix_fmt","rgb24","-r",str(FPS),"-i","-",
             "-an","-c:v","libx264","-preset","ultrafast","-crf","27",
             "-pix_fmt","yuv420p","-movflags","+faststart",str(out)]
    proc=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    kind=_kind(prompt)
    total=duration*FPS
    try:
        for frame in range(total):
            t=frame/FPS
            shot=min(2,int(frame/max(1,total/3)))
            im=_scene_frame(kind,prompt,w,h,t,shot)
            proc.stdin.write(im.tobytes())
            if progress_callback and frame%max(1,FPS//2)==0:
                progress_callback(10+int(82*frame/total),"Rendering scene-based animation with Python and FFmpeg")
        proc.stdin.close()
        error=proc.stderr.read().decode("utf-8","replace")[-1200:]
        code=proc.wait(timeout=120)
        if code!=0: raise RuntimeError("FFmpeg could not encode the scene video: "+error)
    except Exception:
        if proc.poll() is None: proc.kill()
        raise
    if not out.is_file() or out.stat().st_size<1000:
        raise RuntimeError("Scene renderer did not produce a valid video file.")
    with out.open("rb") as f:
        if b"ftyp" not in f.read(64): raise RuntimeError("Scene renderer output is not an MP4.")
    if progress_callback: progress_callback(98,"Validating scene-based MP4")
    return out.read_bytes()
