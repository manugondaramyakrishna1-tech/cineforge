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




def analyze_prompt(raw_prompt: str, style: str = "cinematic", duration: int = 5, aspect_ratio: str = "9:16", narration_language: str = "en"):
    """Build a detailed, transparent interpretation of a video prompt using local rules only."""
    import re
    raw = (raw_prompt or "").strip()
    if len(raw) < 3:
        raise ValueError("Enter a prompt with at least 3 characters.")

    lower = raw.lower()
    language_names = {
        "te": "Telugu", "hi": "Hindi", "en": "English", "ta": "Tamil",
        "kn": "Kannada", "ml": "Malayalam", "bn": "Bengali", "gu": "Gujarati",
        "mr": "Marathi", "pa": "Punjabi", "ur": "Urdu"
    }
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw) if s.strip()]
    subject = "the main subject described in your prompt"
    action = "the action described in your prompt"
    action_verbs = (
        "explains", "walks", "runs", "cooks", "prepares", "explores", "visits",
        "shows", "teaches", "introduces", "discovers", "talks", "speaks",
        "presents", "dances", "sings", "builds", "demonstrates", "drives",
        "rides", "opens", "creates", "examines", "looks", "smiles", "moves"
    )
    verb_pattern = "|".join(re.escape(v) for v in sorted(action_verbs, key=len, reverse=True))
    subject_match = re.search(
        rf"\b(?:a|an|the)\s+([\w'-]+(?:\s+[\w'-]+){{0,3}}?)\s+({verb_pattern})\b",
        raw, re.I
    )
    if subject_match:
        subject = subject_match.group(1).strip()
        action = subject_match.group(2).lower()
    else:
        # Preserve an explicit named subject or noun phrase when a verb match is absent.
        first = sentences[0] if sentences else raw
        subject = first[:100].rstrip(" ,.")

    def extract_after(markers, fallback):
        for marker in markers:
            match = re.search(r"\b" + re.escape(marker) + r"\b\s+([^,.!?;]+)", raw, re.I)
            if match:
                value = match.group(1).strip()
                if value:
                    return value[:160]
        return fallback

    setting = extract_after(
        ["inside", "outside", "near", "within", "around", "on", "in", "at"],
        "No exact location is named; keep the background faithful to the prompt."
    )
    if setting.lower() in {"sunrise", "morning", "noon", "afternoon", "sunset", "dusk", "night", "midnight"}:
        setting = "No exact location is named; keep the background faithful to the prompt."
    time_of_day = next((x for x in ("sunrise", "morning", "noon", "afternoon", "sunset", "dusk", "night", "midnight")
                        if re.search(r"\b" + x + r"\b", lower)), "not specified")
    weather = next((x for x in ("rainy", "raining", "foggy", "misty", "snowy", "windy", "sunny", "cloudy", "stormy")
                    if re.search(r"\b" + x + r"\b", lower)), "not specified")
    mood_terms = ("peaceful", "calm", "dramatic", "joyful", "tense", "mysterious", "romantic", "energetic", "inspiring", "emotional")
    mood = next((x for x in mood_terms if re.search(r"\b" + x + r"\b", lower)), "not specified")
    camera_terms = ("close-up", "close up", "wide shot", "aerial", "drone", "tracking shot", "pan", "tilt", "zoom", "handheld", "static camera", "over-the-shoulder")
    camera = next((x for x in camera_terms if x in lower), "not specified; use a stable, purposeful cinematic view")
    lighting_terms = ("golden hour", "soft light", "backlit", "low-key lighting", "bright lighting", "natural light", "neon lighting", "studio lighting")
    lighting = next((x for x in lighting_terms if x in lower), "not specified; use lighting that fits the stated environment")
    mentioned_language = next((name for code, name in language_names.items()
        if re.search(r"\b" + re.escape(name.lower()) + r"\b", lower)), None)
    speech_terms = ("speaks", "speaking", "explains", "says", "talks", "narrates", "interviews", "voiceover", "voice over", "narration", "dialogue")
    has_speech = any(term in lower for term in speech_terms)
    language = mentioned_language or (language_names.get(narration_language, "selected language") if has_speech else "not requested")
    style_text = {
        "cinematic": "cinematic framing, natural depth and controlled camera movement",
        "dream": "soft, dreamlike visual treatment",
        "neon": "neon-lit atmosphere and strong contrast",
        "minimal": "clean, minimal visual composition",
        "documentary": "observational documentary treatment",
        "anime": "stylized anime visual treatment"
    }.get((style or "cinematic").lower(), "a visual treatment guided by the prompt")
    ratio_label = {"9:16": "vertical portrait", "16:9": "horizontal landscape", "1:1": "square"}.get(aspect_ratio, aspect_ratio)
    seconds = max(1, min(15, int(duration)))

    # Only claim details the prompt contains; other choices are explicitly marked unspecified.
    details = [
        ("Subject", subject),
        ("Main action", action),
        ("Location", setting),
        ("Time of day", time_of_day),
        ("Weather", weather),
        ("Mood", mood),
        ("Camera direction", camera),
        ("Lighting", lighting),
        ("Speech", f"{language} speech/narration requested" if has_speech else "No speech explicitly requested"),
        ("Visual style", style_text),
        ("Format", ratio_label),
        ("Length", f"{seconds} seconds")
    ]
    explanation = (
        f"Here is the video brief I understood from your prompt.\n\n"
        f"STORY: The video should focus on {subject} and show {action}. "
        f"The setting is {setting}. The requested atmosphere is {mood}; "
        f"time of day: {time_of_day}; weather: {weather}.\n\n"
        f"VISUAL DIRECTION: Use {style_text}. Camera direction: {camera}. "
        f"Lighting: {lighting}. Keep the main subject recognisable and the environment consistent "
        f"throughout the clip. Use natural, physically believable movement and a clear focal point.\n\n"
        f"AUDIO: {'Include spoken delivery in ' + language + ' and match it to the requested speaking action.' if has_speech else 'The prompt does not request dialogue or narration, so do not assume spoken audio.'}\n\n"
        f"OUTPUT: Create one coherent {ratio_label} video, approximately {seconds} seconds long. "
        f"Do not add unrelated characters, locations, events, captions or objects that were not requested."
    )
    return {
        "explanation": explanation,
        "subject": subject,
        "action": action,
        "setting": setting,
        "language": language,
        "speech_requested": has_speech,
        "style": style_text,
        "format": ratio_label,
        "duration_seconds": seconds,
        "details": [{"label": label, "value": value} for label, value in details],
        "source_prompt": raw,
        "analysis_mode": "local_rule_based_prompt_interpretation",
        "note": "Detailed local prompt interpretation, not an LLM. Unspecified details are labelled rather than invented."
    }
