"""Lightweight Python prompt-planning agent for CineForge (no JS, no external LLM API)."""
from dataclasses import dataclass

@dataclass
class Plan:
    prompt: str
    style: str
    tips: list[str]

def plan_prompt(prompt: str) -> Plan:
    raw=(prompt or "").strip()
    if len(raw)<3:
        raise ValueError("Prompt must be at least 3 characters.")
    lower=raw.lower()
    styles=[
        ("cinematic","cinematic composition, filmic lighting, natural camera movement, detailed environment"),
        ("anime","stylized animation, expressive composition, smooth motion, coherent scene"),
        ("documentary","documentary realism, observational camera, natural lighting, authentic details"),
        ("default","cinematic composition, coherent motion, detailed scene, natural lighting")
    ]
    style="default"
    suffix=styles[-1][1]
    for key,value in styles[:-1]:
        if key in lower:
            style=key
            suffix=value
            break
    # Avoid repetitive expansion if user already supplied these cues.
    expanded=raw if any(k in lower for k in ("camera movement","lighting","composition")) else raw+", "+suffix
    tips=["Keep the main subject consistent.","Describe one continuous scene for best results."]
    return Plan(prompt=expanded,style=style,tips=tips)

def status():
    return {"agent":"CineForge Python Prompt Agent","mode":"local heuristic planner","llm_api_required":False,"javascript_required":False}


def create_storyboard(raw_prompt: str, total_seconds: int = 15):
    """Create a lightweight, transparent storyboard plan without claiming LLM generation."""
    raw=(raw_prompt or "").strip()
    if len(raw)<3: raise ValueError("Enter a video prompt first.")
    total=max(10,min(30,int(total_seconds)))
    count=3 if total<=15 else 4
    duration=total//count
    remainder=total-duration*count
    shots=["wide establishing shot, slow cinematic push-in","medium shot, gentle tracking movement, reveal the main action","close detail shot, smooth camera drift, emphasize atmosphere","wide closing shot, slow pull-back, cinematic ending"]
    beats=["Establish the location, mood, and subject","Reveal the central action or visual change","Show a meaningful detail or reaction","Resolve with a memorable final composition"]
    scenes=[]
    for i in range(count):
        d=duration+(1 if i<remainder else 0)
        scene=f"{raw}. {beats[i]}. {shots[i]}. Maintain visual continuity, consistent subject appearance, coherent lighting, natural motion."
        scenes.append({"prompt":scene,"duration":d,"camera":shots[i],"beat":beats[i]})
    return {"title":raw[:80],"total_seconds":total,"scenes":scenes,"planner":"rule-based storyboard planner (no external AI model)"}


def enhance_prompt(raw_prompt: str, style: str = "cinematic"):
    """Deterministic prompt structuring; does not call an LLM."""
    raw=(raw_prompt or "").strip()
    if len(raw)<3: raise ValueError("Enter a prompt first.")
    style=(style or "cinematic").lower()
    presets={
      "cinematic":"cinematic film look, natural depth, deliberate composition, subtle camera movement",
      "anime":"anime visual language, expressive staging, fluid motion, coherent character design",
      "documentary":"observational documentary style, authentic environmental detail, restrained camera movement",
      "dream":"dreamlike atmosphere, soft transitions in light, poetic visual composition",
      "neon":"neon-lit atmosphere, vivid contrast, reflective surfaces, controlled camera motion",
      "minimal":"clean composition, restrained palette, uncluttered frame, subtle movement"
    }
    look=presets.get(style,presets["cinematic"])
    subject=raw.rstrip(".")
    return {"original":raw,"enhanced":f"{subject}. Visual direction: {look}. Camera: smooth, purposeful movement; avoid abrupt motion. Lighting: consistent and motivated by the scene. Composition: clear focal subject with readable foreground, midground, and background. Continuity: preserve subject identity, environment, and visual details across frames. Output: silent video, no narration, no soundtrack, no captions or text overlays.","style":style,"enhancer":"transparent rule-based prompt structuring; not an LLM"}
