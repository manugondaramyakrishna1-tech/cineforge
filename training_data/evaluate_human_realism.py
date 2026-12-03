"""Deterministic checks for CineForge human-subject prompt guidance.

Run from the repository root:
    python training_data/evaluate_human_realism.py

This evaluates text-side detection and guidance structure only. It does not
measure generated-video realism, identity consistency, anatomy, or lip sync.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cineforge_model import build_human_realism_guidance  # noqa: E402


CASES = [
    ("presenter", "An adult presenter explains a topic to camera.", True),
    ("chef", "A chef demonstrates a recipe with natural hand movements.", True),
    ("interview", "A documentary interview with a craftsperson.", True),
    ("portrait", "A close-up portrait with subtle facial expressions.", True),
    ("walking", "A person walking through a city market.", True),
    ("teacher", "A teacher speaking to students in a classroom.", True),
    ("telugu_person", "ఒక వ్యక్తి కెమెరా ముందు మాట్లాడుతున్నాడు.", True),
    ("telugu_woman", "ఒక మహిళ సహజంగా నడుస్తోంది.", True),
    ("landscape", "Storm clouds move over a coastal cliff at blue hour.", False),
    ("spacecraft", "A spacecraft travels through a colorful nebula.", False),
    ("product", "A product rotates on a clean studio tabletop.", False),
    ("architecture", "A wide view of a modern glass building.", False),
    ("nature", "Waves roll onto an empty beach at sunrise.", False),
    ("explicit_no_people", "A mountain landscape with no people.", False),
    ("without_humans", "A futuristic city without humans.", False),
    ("no_characters", "An empty room with no characters.", False),
]


def evaluate() -> dict:
    rows = []
    for case_id, prompt, expected in CASES:
        result = build_human_realism_guidance(prompt)
        actual = result["human_subject_detected"]
        if expected:
            guidance_ok = (
                bool(result.get("prompt_guidance"))
                and result.get("profile") == "live_action_photoreal_human"
            )
        else:
            guidance_ok = (
                not result.get("prompt_guidance")
                and result.get("profile") == "not_applicable"
            )
        rows.append({
            "id": case_id,
            "expected_human": expected,
            "detected_human": actual,
            "guidance_contract_ok": guidance_ok,
            "pass": actual == expected and guidance_ok,
        })
    passed = sum(row["pass"] for row in rows)
    total = len(rows)
    return {
        "evaluation": "human_subject_detection_and_guidance_contract",
        "cases_evaluated": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "results": rows,
        "scope_warning": (
            "Text-only checks. These results do not measure generated-video "
            "photorealism, identity consistency, anatomy, motion, or lip sync."
        ),
    }


def main() -> int:
    report = evaluate()
    output = ROOT / "training_data" / "human_realism_evaluation_report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({
        key: report[key] for key in
        ("evaluation", "cases_evaluated", "passed", "failed", "pass_rate")
    }, ensure_ascii=False, indent=2))
    print(f"Full report: {output}")
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
