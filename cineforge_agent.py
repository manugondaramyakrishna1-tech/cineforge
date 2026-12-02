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


def enhance_scene_prompts(scenes, style="cinematic"):
    """Expand scene prompts with differentiated shot cues and continuity guidance."""
    if not isinstance(scenes,list) or not scenes:
        raise ValueError("Storyboard has no scenes to enhance.")
    shots=["wide establishing view, gentle push-in","medium framing, smooth lateral tracking","close detail, subtle camera drift","wide closing composition, gradual pull-back"]
    out=[]
    for i,s in enumerate(scenes):
        if not isinstance(s,dict): continue
        raw=str(s.get("prompt","")).strip()
        if len(raw)<3: continue
        if "Visual direction:" not in raw:
            raw += f". Shot direction: {shots[i%len(shots)]}. Style: {style}. Keep lighting and subject appearance consistent with preceding scenes; natural motion, clear composition, no text, no audio."
        out.append({"prompt":raw,"duration":max(1,int(s.get("duration",5))),"camera":shots[i%len(shots)]})
    if not out: raise ValueError("No valid scene prompts found.")
    return {"scenes":out,"enhancer":"rule-based scene prompt structuring; no LLM"}



def analyze_prompt(raw_prompt: str, style: str = "cinematic", duration: int = 8, aspect_ratio: str = "9:16", narration_language: str = "en"):
    """Explain the user's prompt without changing its topic or inventing unsupported details.

    This is transparent local text analysis, not an external LLM call.
    """
    import re
    raw = (raw_prompt or "").strip()
    if len(raw) < 3:
        raise ValueError("Enter a prompt with at least 3 characters.")

    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", raw) if part.strip()]
    first_sentence = sentences[0] if sentences else raw
    lower = raw.lower()

    language_names = {
        "te": "Telugu", "hi": "Hindi", "en": "English", "ta": "Tamil",
        "kn": "Kannada", "ml": "Malayalam", "bn": "Bengali", "gu": "Gujarati",
        "mr": "Marathi", "pa": "Punjabi", "ur": "Urdu"
    }
    mentioned_language = next((name for code, name in language_names.items()
        if re.search(r"\b" + re.escape(name.lower()) + r"\b", lower)), None)
    speech_terms = ("speaks", "speaking", "explains", "says", "talks", "narrates", "interviews", "speaking to camera")
    has_speech = any(term in lower for term in speech_terms) or any(x in lower for x in ("dialogue", "voiceover", "voice over", "narration"))
    language = mentioned_language or (language_names.get(narration_language, "the selected narration language") if has_speech else "not specified in the prompt")

    setting_markers = (" in ", " at ", " near ", " inside ", " outside ", " on ")
    setting = "No specific location is stated; the video should use only the setting implied by the prompt."
    for marker in setting_markers:
        pos = lower.find(marker)
        if pos >= 0:
            tail = raw[pos + len(marker):].split(",")[0].split(".")[0].strip()
            if tail:
                setting = tail[:140]
                break

    action_words = ("explains", "walks", "runs", "cooks", "prepares", "explores", "visits", "shows", "teaches", "introduces", "discovers", "talks", "speaks", "presents", "dances", "sings", "builds", "demonstrates")
    action = next((word for word in action_words if re.search(r"\b" + word + r"\b", lower)), "the action described in the prompt")
    subject = "the main subject described in your prompt"
    subject_match = re.search(r"\b(a|an|the)\s+([\w-]+(?:\s+[\w-]+){0,2})\s+(?:explains|walks|runs|cooks|prepares|explores|visits|shows|teaches|introduces|discovers|talks|speaks|presents|dances|sings|builds|demonstrates)\b", raw, re.I)
    if subject_match:
        subject = subject_match.group(2).strip()

    style_text = {
        "cinematic": "cinematic framing and controlled camera movement",
        "dream": "a soft, dreamlike visual mood",
        "neon": "a neon-lit visual mood with strong contrast",
        "minimal": "a clean, minimal visual composition"
    }.get(style, "a visual style guided by the prompt")
    ratio_label = {"9:16": "vertical portrait", "16:9": "horizontal landscape", "1:1": "square"}.get(aspect_ratio, aspect_ratio)

    explanation = (
        f"I understand your idea as: {first_sentence} "
        f"The main subject is {subject}. The central action is {action}. "
        f"Setting: {setting} "
        f"Visual treatment: {style_text}. The output is planned as a {ratio_label} video of about {int(duration)} seconds. "
        f"{'Speech or narration is indicated; the selected language is ' + language + '.' if has_speech else 'The prompt does not explicitly request spoken dialogue; narration is not assumed.'}"
    )
    return {
        "explanation": explanation,
        "subject": subject,
        "action": action,
        "setting": setting,
        "language": language,
        "speech_requested": has_speech,
        "style": style,
        "format": ratio_label,
        "duration_seconds": int(duration),
        "source_prompt": raw,
        "analysis_mode": "local_prompt_analysis_no_external_llm",
        "note": "This explanation is derived from the words you entered. Details not stated in the prompt are left unspecified."
    }
