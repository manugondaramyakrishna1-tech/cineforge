"""Small-data, CPU-only prompt retrieval baseline for CineForge.

This is NOT a neural language model. It retrieves similar labelled examples and
returns a transparent draft brief. Use a hosted LLM or a larger validated model
for production-quality semantic understanding.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "training_data" / "cineforge_prompt_labels.json"
TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "i", "in", "into", "is", "it", "make", "of", "on", "or", "show", "the",
    "this", "to", "use", "with", "create", "video", "please",
}


class ModelDataError(ValueError):
    """Raised when the labelled dataset cannot be used."""


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP_WORDS]


def load_examples(path: Path = DEFAULT_DATASET) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelDataError(f"Cannot load prompt labels at {path}: {exc}") from exc
    examples = payload.get("examples") if isinstance(payload, dict) else None
    if not isinstance(examples, list) or not examples:
        raise ModelDataError("Dataset must contain a non-empty examples list.")
    valid = []
    for row in examples:
        if (isinstance(row, dict) and isinstance(row.get("prompt"), str)
                and isinstance(row.get("labels"), dict)
                and isinstance(row.get("labels", {}).get("category"), str)):
            valid.append(row)
    if not valid:
        raise ModelDataError("No examples with prompt and category labels were found.")
    return valid


def _term_weights(documents: list[list[str]]) -> dict[str, float]:
    count = len(documents)
    frequencies: dict[str, int] = {}
    for doc in documents:
        for term in set(doc):
            frequencies[term] = frequencies.get(term, 0) + 1
    return {term: math.log(1 + (count - freq + 0.5) / (freq + 0.5))
            for term, freq in frequencies.items()}


def _similarity(query: list[str], document: list[str], idf: dict[str, float]) -> float:
    if not query or not document:
        return 0.0
    q_counts: dict[str, int] = {}
    d_counts: dict[str, int] = {}
    for term in query:
        q_counts[term] = q_counts.get(term, 0) + 1
    for term in document:
        d_counts[term] = d_counts.get(term, 0) + 1
    numerator = sum(idf.get(term, 0.0) * min(q_count, d_counts.get(term, 0))
                    for term, q_count in q_counts.items())
    denominator = sum(idf.get(term, 0.0) * count for term, count in q_counts.items())
    return numerator / denominator if denominator else 0.0


def retrieve(prompt: str, examples: list[dict[str, Any]] | None = None,
             top_k: int = 3, exclude_ids: set[str] | None = None) -> list[dict[str, Any]]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    rows = examples if examples is not None else load_examples()
    excluded = exclude_ids or set()
    candidates = [row for row in rows if row.get("id") not in excluded]
    if not candidates:
        return []
    docs = [tokenize(row["prompt"]) for row in candidates]
    weights = _term_weights(docs)
    query = tokenize(prompt)
    ranked = []
    for row, doc in zip(candidates, docs):
        score = _similarity(query, doc, weights)
        ranked.append({
            "example_id": row.get("id", "unknown"),
            "category": row["labels"]["category"],
            "score": round(score, 4),
            "prompt": row["prompt"],
            "labels": row["labels"],
        })
    ranked.sort(key=lambda item: (item["score"], item["example_id"]), reverse=True)
    return ranked[:max(1, top_k)]


def _explicit_overrides(prompt: str, labels: dict[str, Any]) -> dict[str, Any]:
    result = dict(labels)
    duration = re.search(r"\b(\d{1,3})\s*(?:-|\s)?(?:second|seconds|sec|secs)\b", prompt, re.I)
    if duration:
        result["duration_seconds"] = int(duration.group(1))
    ratio = re.search(r"\b(21:9|16:9|9:16|4:3|1:1)\b", prompt)
    if ratio:
        result["aspect_ratio"] = ratio.group(1)
    language = re.search(r"\b(English|Telugu|Hindi|Tamil|Kannada|Malayalam)\s+(?:voiceover|narration|language|voice)\b", prompt, re.I)
    if language:
        result["narration_language"] = language.group(1).title()
    elif re.search(r"\bno narration\b|\bno voice\b|\bwithout narration\b", prompt, re.I):
        result["narration_language"] = "none"
    if re.search(r"\bno subtitles?\b|\bwithout subtitles?\b", prompt, re.I):
        result["subtitle_mode"] = "off"
    elif re.search(r"\bsubtitles?\b", prompt, re.I):
        result["subtitle_mode"] = "on"
    if re.search(r"\bphotorealistic\b|\brealistic\b", prompt, re.I):
        result["realism"] = "photorealistic"
    elif re.search(r"\banimated?\b|\banimation\b", prompt, re.I):
        result["realism"] = "animation"
    return result


HUMAN_CUES = ("person", "people", "human", "man", "woman", "presenter", "host", "teacher", "doctor", "chef", "farmer", "student", "child", "adult", "actor", "character", "face", "portrait", "talking", "speaking", "walking", "running", "dancing", "interview", "మనిషి", "వ్యక్తి", "మహిళ", "పురుషుడు", "ప్రెజెంటర్", "ఉపాధ్యాయుడు", "వైద్యుడు")


def build_human_realism_guidance(prompt: str) -> dict[str, Any]:
    """Build prompt-grounded live-action human constraints; this does not generate video."""
    lower = prompt.lower()
    explicitly_excludes_people = bool(re.search(
        r"\b(?:no|without)\s+(?:any\s+)?(?:people|persons?|humans?|men|women|characters?)\b",
        lower,
    ))
    detected = (not explicitly_excludes_people) and any(
        (re.search(r"\b" + re.escape(cue) + r"\b", lower) if cue.isascii()
         else cue in lower)
        for cue in HUMAN_CUES
    )
    if not detected:
        return {"human_subject_detected": False, "profile": "not_applicable", "prompt_guidance": ""}
    guidance = (
        "HUMAN PHOTOREALISM: depict the requested person as a real live-action human, "
        "not an illustration, 3D character, game asset or wax figure. Preserve the same "
        "recognizable facial identity, age appearance, hairstyle, skin tone, body proportions "
        "and clothing across all frames and scenes. Use anatomically plausible hands, fingers, "
        "limbs, joints and posture. Render natural skin texture, realistic eyes and facial "
        "proportions without exaggeration or plastic smoothing. Keep expressions subtle and "
        "consistent with the described action. Body movement must show natural weight, balance, "
        "timing and contact with objects. Clothing and hair should respond plausibly to movement "
        "and gravity. Match the person's perspective, shadows, reflections, ambient light and "
        "depth of field to the environment. Use live-action cinematography, realistic lens "
        "behavior, natural motion blur and stable exposure. Avoid face or identity drift, "
        "warped features, extra or missing fingers or limbs, floating or sliding motion, flicker, "
        "and unrequested people or events. Do not change the user's requested action or setting."
    )
    return {
        "human_subject_detected": True,
        "profile": "live_action_photoreal_human",
        "identity_consistency": "same recognizable person across all frames and scenes",
        "anatomy": "plausible proportions, hands, fingers, joints and posture",
        "skin_and_face": "natural skin texture and realistic facial proportions",
        "motion": "natural weight, balance, gestures and object interaction",
        "environment_integration": "matched perspective, lighting, shadows and reflections",
        "prompt_guidance": guidance
    }


def analyze_prompt(prompt: str, dataset_path: Path = DEFAULT_DATASET,
                   top_k: int = 3) -> dict[str, Any]:
    examples = load_examples(dataset_path)
    matches = retrieve(prompt, examples, top_k=top_k)
    best = matches[0]
    confidence = best["score"]
    labels = _explicit_overrides(prompt, best["labels"])
    human_realism = build_human_realism_guidance(prompt)
    return {
        "engine": "cineforge_local_retrieval_v2_human_realism",
        "model_type": "small_data_example_retrieval_baseline",
        "is_neural_model": False,
        "prompt": prompt.strip(),
        "predicted_category": best["category"],
        "similarity_score": confidence,
        "confidence_band": "low" if confidence < 0.18 else ("medium" if confidence < 0.38 else "higher"),
        "needs_review": confidence < 0.18,
        "human_realism": human_realism,
        "structured_brief_draft": {
            key: labels.get(key) for key in (
                "subject", "action", "setting", "mood", "visual_style", "realism",
                "camera", "lighting", "narration_language", "subtitle_mode",
                "duration_seconds", "aspect_ratio", "continuity_constraints",
            )
        },
        "scene_reference": {
            "source_example_id": best["example_id"],
            "note": "Retrieved reference only; scenes must be rewritten for the user's prompt.",
            "scenes": labels.get("scenes", []),
        },
        "alternatives": [
            {"example_id": row["example_id"], "category": row["category"], "score": row["score"]}
            for row in matches
        ],
        "limitations": [
            "This is retrieval, not a trained generative model.",
            "A high similarity score is not a calibrated probability.",
            "Scene references are examples and must not be copied as factual content.",
            "The starter dataset is small; review low-confidence results.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", help="Video prompt to analyze")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(analyze_prompt(args.prompt, args.dataset, args.top_k),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
