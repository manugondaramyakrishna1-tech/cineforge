"""CineForge prompt planner with optional Cloudflare Workers AI enhancement."""
from dataclasses import dataclass
import json
import os
import urllib.error
import urllib.request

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





def _cloudflare_explanation(raw_prompt: str, style: str, duration: int, aspect_ratio: str, narration_language: str):
    """Ask Cloudflare Workers AI for a creator-style explanation when server secrets exist."""
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if not account_id or not api_token:
        return None

    model = os.getenv("CLOUDFLARE_PROMPT_MODEL", "@cf/meta/llama-3.1-8b-instruct").strip()
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    instructions = (
        "You are CineForge's video-prompt director. Explain the user's idea in a detailed, "
        "creator-friendly production brief. Include: what the idea means; main subject and "
        "action; setting and atmosphere; shot and camera movement; lighting; an opening, "
        "middle and ending appropriate to the requested duration; narration/audio direction "
        "in the requested language; continuity; and things to avoid. Do not invent facts, "
        "dialogue, people, product claims, or events. If a detail is missing, say it is "
        "unspecified rather than guessing. Be clear and practical. Return plain text only."
    )
    user_details = (
        f"Video idea: {raw_prompt}\nStyle: {style}\nDuration: {duration} seconds\n"
        f"Aspect ratio: {aspect_ratio}\nNarration language: {narration_language}"
    )
    payload = json.dumps({
        "prompt": f"{instructions}\n\n{user_details}\n\nCreator's video brief:",
        "max_tokens": 1100,
        "temperature": 0.25
    }).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json"
        },
        method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=35) as response:
            body = json.loads(response.read().decode("utf-8"))
        if not body.get("success", False):
            raise RuntimeError("Cloudflare Workers AI returned an unsuccessful response.")
        result = body.get("result") or {}
        text = result.get("response") or result.get("output") or ""
        text = str(text).strip()
        return text[:12000] if len(text) >= 80 else None
    except (urllib.error.URLError, TimeoutError, ValueError, RuntimeError, KeyError) as exc:
        # Do not log the prompt or credentials. Local analysis remains available.
        return None


def analyze_prompt(raw_prompt: str, style: str = "cinematic", duration: int = 5, aspect_ratio: str = "9:16", narration_language: str = "en"):
    """Create a detailed creator-style video brief using transparent local rules, not an LLM."""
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
    action_verbs = (
        "explains", "walks", "runs", "cooks", "prepares", "explores", "visits",
        "shows", "teaches", "introduces", "discovers", "talks", "speaks",
        "presents", "dances", "sings", "builds", "demonstrates", "drives",
        "rides", "opens", "creates", "examines", "looks", "smiles", "moves",
        "interviews", "reviews", "unboxes", "mixes", "cuts", "serves",
        "travels", "enters", "leaves", "holds", "points", "reveals"
    )
    verb_pattern = "|".join(re.escape(v) for v in sorted(action_verbs, key=len, reverse=True))
    subject = "the main subject described in your prompt"
    action = "the action described in your prompt"
    subject_match = re.search(
        rf"\b(?:a|an|the)\s+([\w'-]+(?:\s+[\w'-]+){{0,4}}?)\s+({verb_pattern})\b",
        raw, re.I
    )
    if subject_match:
        subject = subject_match.group(1).strip()
        action = subject_match.group(2).lower()
    else:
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
        ["inside", "outside", "near", "within", "around", "at", "on", "in"],
        "not specified; preserve the environment described by the prompt"
    )
    if setting.lower() in {"sunrise", "morning", "noon", "afternoon", "sunset", "dusk", "night", "midnight"}:
        setting = "not specified; preserve the environment described by the prompt"

    time_terms = ("sunrise", "morning", "noon", "afternoon", "sunset", "dusk", "night", "midnight", "golden hour")
    time_of_day = next((x for x in time_terms if re.search(r"\b" + re.escape(x) + r"\b", lower)), "not specified")
    weather_terms = ("rainy", "raining", "foggy", "misty", "snowy", "windy", "sunny", "cloudy", "stormy")
    weather = next((x for x in weather_terms if re.search(r"\b" + x + r"\b", lower)), "not specified")
    mood_terms = ("peaceful", "calm", "dramatic", "joyful", "tense", "mysterious", "romantic", "energetic", "inspiring", "emotional", "playful", "serious")
    mood = next((x for x in mood_terms if re.search(r"\b" + x + r"\b", lower)), "not specified")

    # Infer a creator format only from explicit prompt cues; otherwise stay neutral.
    format_rules = [
        ("tutorial / how-to", ("how to", "step by step", "tutorial", "tips", "teach me", "demonstrate")),
        ("recipe / cooking", ("recipe", "cook", "cooking", "ingredients", "kitchen", "bake", "prepare food")),
        ("product explainer", ("product", "unboxing", "review", "features", "showcase", "demo")),
        ("travel / destination", ("travel", "tour", "destination", "visit", "landmark", "vacation")),
        ("educational explainer", ("explain", "educational", "lesson", "science", "history", "facts")),
        ("promotional video", ("advertisement", "promo", "promote", "brand", "campaign")),
        ("nature / atmosphere", ("ocean", "forest", "mountain", "waterfall", "sunrise", "sunset", "wildlife")),
        ("personal story", ("my story", "story about", "journey", "memories", "experience"))
    ]
    content_type = next(
        (label for label, cues in format_rules if any(cue in lower for cue in cues)),
        "general cinematic video"
    )
    pace = (
        "clear, measured pacing with each step or idea easy to follow"
        if content_type in ("tutorial / how-to", "recipe / cooking", "educational explainer")
        else "natural pacing with a clear visual progression"
    )
    visual_priority = {
        "tutorial / how-to": "make the key action and any relevant tools easy to see",
        "recipe / cooking": "make ingredients, preparation actions and the finished dish visually clear",
        "product explainer": "keep the product recognisable and show only features named in the prompt",
        "travel / destination": "establish the place and preserve recognisable environmental details",
        "educational explainer": "prioritise clear visual examples that support the stated topic",
        "promotional video": "keep the named subject or product prominent without inventing claims",
        "nature / atmosphere": "emphasise the environment, natural movement and atmosphere",
        "personal story": "keep the described person or subject and setting visually consistent",
        "general cinematic video": "keep the main subject and defining action immediately readable"
    }.get(content_type, "keep the main subject and defining action immediately readable")

    camera_terms = ("close-up", "close up", "wide shot", "aerial", "drone", "tracking shot", "pan", "tilt", "zoom", "handheld", "static camera", "over-the-shoulder", "point of view", "POV")
    camera = next((x for x in camera_terms if x in lower), "not specified; choose a steady shot that keeps the main action clear")
    lighting_terms = ("golden hour", "soft light", "backlit", "low-key lighting", "bright lighting", "natural light", "neon lighting", "studio lighting", "candlelight")
    lighting = next((x for x in lighting_terms if x in lower), "not specified; use lighting that fits the stated place and time")

    mentioned_language = next((name for code, name in language_names.items()
        if re.search(r"\b" + re.escape(name.lower()) + r"\b", lower)), None)
    speech_terms = ("speaks", "speaking", "explains", "says", "talks", "narrates", "interviews", "voiceover", "voice over", "narration", "dialogue", "presenter")
    has_speech = any(term in lower for term in speech_terms)
    language = mentioned_language or (language_names.get(narration_language, "selected language") if has_speech else "not requested")

    style_key = (style or "cinematic").lower()
    style_text = {
        "cinematic": "cinematic live-action framing, natural depth and purposeful camera movement",
        "dream": "soft, dreamlike visual treatment with gentle transitions in light",
        "neon": "neon-lit atmosphere, reflective surfaces and controlled contrast",
        "minimal": "clean composition, restrained visual detail and an uncluttered frame",
        "documentary": "observational documentary treatment with natural, believable details",
        "anime": "stylized anime visual treatment with consistent character design"
    }.get(style_key, "a visual treatment guided by the prompt")
    ratio_label = {"9:16": "vertical portrait (9:16)", "16:9": "horizontal landscape (16:9)", "1:1": "square (1:1)"}.get(aspect_ratio, aspect_ratio)
    seconds = max(1, min(15, int(duration)))

    # Build a time-aware sequence. Do not invent plot events or dialogue.
    if seconds == 1:
        sequence = [
            {"time": "0–1 sec", "beat": "Single visual moment", "direction": "Show the subject and the defining action clearly in one readable composition."}
        ]
    elif seconds <= 3:
        sequence = [
            {"time": "Opening", "beat": "Establish", "direction": "Introduce the subject and the visible setting immediately."},
            {"time": "Remainder", "beat": "Main action", "direction": f"Show {action} clearly and end on the most readable moment of that action."}
        ]
    else:
        sequence = [
            {"time": "Opening · first 20%", "beat": "Establish the scene", "direction": f"Introduce {subject} and establish the environment without adding a new event."},
            {"time": "Middle · next 60%", "beat": "Show the main action", "direction": f"Keep attention on {action}; make the movement easy to follow and keep the subject recognisable."},
            {"time": "Ending · final 20%", "beat": "Finish the moment", "direction": "Complete the described action and hold a clean final frame; do not invent an extra story twist."}
        ]

    audio_plan = (
        f"Spoken delivery in {language}; keep the voice aligned with the requested speaking or explaining action. "
        "No exact dialogue was supplied, so do not fabricate a word-for-word script."
        if has_speech else
        "No dialogue or narration is explicitly requested. Keep the clip silent unless audio is separately selected."
    )
    continuity = (
        "Maintain the same subject identity, clothing, props, location and lighting throughout. "
        "Use natural timing and physically plausible movement; avoid sudden identity or scene changes."
    )
    avoid = "Avoid unrelated characters, locations, objects, actions, on-screen text and unsupported story details."
    details = [
        ("Core idea", f"Show {subject} as the focal subject, with the action: {action}."),
        ("Subject", subject),
        ("Main action", action),
        ("Location", setting),
        ("Time and atmosphere", f"{time_of_day}; weather: {weather}; mood: {mood}"),
        ("Shot and camera", camera),
        ("Lighting", lighting),
        ("Creator format", content_type),
        ("Visual priority", visual_priority),
        ("Pacing", pace),
        ("Visual treatment", style_text),
        ("Story sequence", "Opening → main action → clear ending" if seconds > 3 else "Short, focused visual sequence"),
        ("Audio direction", audio_plan),
        ("Continuity", continuity),
        ("Avoid", avoid),
        ("Video format", ratio_label),
        ("Duration", f"{seconds} seconds")
    ]

    sequence_text = "\n".join(
        f"{item['time']} — {item['beat']}: {item['direction']}" for item in sequence
    )
    explanation = (
        f"CREATOR'S VIDEO BRIEF\n\n"
        f"WHAT YOUR IDEA MEANS\n"
        f"Create a video centred on {subject}. The key action is {action}. "
        f"The location is {setting}. The requested time is {time_of_day}, "
        f"with {weather} conditions and a {mood} mood where specified.\n\n"
        f"HOW THE VIDEO SHOULD PLAY\n{sequence_text}\n\n"
        f"CREATOR FORMAT AND PACING\n"
        f"Format: {content_type}. Pacing: {pace}. Visual priority: {visual_priority}. "
        f"Do not add steps, product claims, facts or story events that the prompt does not provide.\n\n"
        f"VISUAL AND CAMERA DIRECTION\n"
        f"Use {style_text}. Camera: {camera}. Lighting: {lighting}. "
        f"Keep the subject as the clear focal point, with a readable foreground and background. "
        f"Movement should feel smooth and physically believable.\n\n"
        f"VOICE AND SOUND\n{audio_plan}\n\n"
        f"CONTINUITY AND QUALITY\n{continuity} {avoid}\n\n"
        f"FINAL OUTPUT\n"
        f"One {ratio_label} video, {seconds} seconds long. Follow the prompt's actual idea; "
        f"where a detail is not specified, keep it neutral instead of making up a new detail."
    )
    result = {
        "explanation": explanation,
        "subject": subject,
        "action": action,
        "setting": setting,
        "language": language,
        "speech_requested": has_speech,
        "style": style_text,
        "content_type": content_type,
        "pacing": pace,
        "visual_priority": visual_priority,
        "format": ratio_label,
        "duration_seconds": seconds,
        "details": [{"label": label, "value": value} for label, value in details],
        "sequence": sequence,
        "audio_plan": audio_plan,
        "continuity": continuity,
        "avoid": avoid,
        "source_prompt": raw,
        "analysis_mode": "local_rule_based_creator_brief",
        "note": "Local creator-style brief; Cloudflare Workers AI is used when server credentials are configured."
    }
    ai_explanation = _cloudflare_explanation(
        raw_prompt=raw,
        style=style,
        duration=seconds,
        aspect_ratio=aspect_ratio,
        narration_language=narration_language
    )
    if ai_explanation:
        result["explanation"] = ai_explanation
        result["analysis_mode"] = "cloudflare_workers_ai"
        result["note"] = "Creator-style explanation generated with Cloudflare Workers AI. Video generation is a separate service."
    return result
