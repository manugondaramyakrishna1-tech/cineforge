"""Validate and prepare CineForge's labelled prompt dataset.

Run from the repository root:
    python training_data/prepare_dataset.py

This prepares supervised text examples; it does not train a model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "training_data" / "cineforge_prompt_labels.json"
DEFAULT_OUTPUT = ROOT / "training_data" / "prepared"
REQUIRED_LABELS = {
    "category", "subject", "action", "setting", "mood", "visual_style",
    "realism", "camera", "lighting", "narration_language",
    "subtitle_mode", "duration_seconds", "aspect_ratio", "scenes",
    "continuity_constraints", "uncertain_fields",
}


class DatasetError(ValueError):
    """Raised when labelled data does not match the expected schema."""


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"Cannot read valid JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DatasetError("Dataset root must be a JSON object.")
    return value


def validate_dataset(dataset: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    schema = dataset.get("label_schema")
    examples = dataset.get("examples")
    if not isinstance(schema, dict):
        raise DatasetError("Missing label_schema object.")
    if not isinstance(examples, list) or not examples:
        raise DatasetError("examples must be a non-empty list.")

    ids: set[str] = set()
    for index, example in enumerate(examples):
        prefix = f"examples[{index}]"
        if not isinstance(example, dict):
            errors.append(f"{prefix} must be an object")
            continue
        example_id = str(example.get("id", "")).strip()
        if not example_id:
            errors.append(f"{prefix} has no id")
        elif example_id in ids:
            errors.append(f"{prefix} duplicates id {example_id}")
        ids.add(example_id)

        prompt = example.get("prompt")
        labels = example.get("labels")
        if not isinstance(prompt, str) or len(prompt.strip()) < 3:
            errors.append(f"{prefix}.prompt must contain at least 3 characters")
        if not isinstance(labels, dict):
            errors.append(f"{prefix}.labels must be an object")
            continue

        missing = REQUIRED_LABELS - set(labels)
        if missing:
            errors.append(f"{prefix}.labels missing: {', '.join(sorted(missing))}")
            continue

        for field in ("category", "realism", "narration_language", "subtitle_mode", "aspect_ratio"):
            allowed = schema.get(field)
            if not isinstance(allowed, list) or labels[field] not in allowed:
                errors.append(f"{prefix}.labels.{field} has unsupported value {labels[field]!r}")
        for field in ("camera", "lighting"):
            allowed = schema.get(field)
            values = labels[field]
            if not isinstance(values, list) or not values:
                errors.append(f"{prefix}.labels.{field} must be a non-empty list")
            elif not isinstance(allowed, list) or any(value not in allowed for value in values):
                errors.append(f"{prefix}.labels.{field} contains an unsupported value")
        seconds = labels["duration_seconds"]
        if not isinstance(seconds, int) or isinstance(seconds, bool) or seconds <= 0:
            errors.append(f"{prefix}.labels.duration_seconds must be a positive integer")
        for field in ("scenes", "continuity_constraints", "uncertain_fields"):
            if not isinstance(labels[field], list):
                errors.append(f"{prefix}.labels.{field} must be a list")
        if isinstance(labels["scenes"], list):
            for scene_index, scene in enumerate(labels["scenes"]):
                if not isinstance(scene, dict) or not isinstance(scene.get("visual"), str):
                    errors.append(f"{prefix}.labels.scenes[{scene_index}] needs a visual string")
    return errors


def _split_key(example: dict[str, Any], seed: int) -> int:
    raw = f"{seed}:{example['id']}".encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)


def prepare_dataset(source: Path, output: Path, validation_fraction: float, seed: int) -> dict[str, int]:
    if not 0.05 <= validation_fraction <= 0.5:
        raise DatasetError("validation_fraction must be between 0.05 and 0.5")
    dataset = _load_json(source)
    errors = validate_dataset(dataset)
    if errors:
        raise DatasetError("Dataset validation failed:\n- " + "\n- ".join(errors))

    examples = sorted(dataset["examples"], key=lambda item: _split_key(item, seed))
    if len(examples) < 2:
        raise DatasetError("At least two labelled examples are required for a train/validation split.")

    validation_count = max(1, round(len(examples) * validation_fraction))
    validation = examples[:validation_count]
    training = examples[validation_count:]

    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("train.jsonl", training), ("validation.jsonl", validation)):
        with (output / filename).open("w", encoding="utf-8") as stream:
            for row in rows:
                record = {
                    "id": row["id"],
                    "input": row["prompt"].strip(),
                    "target": row["labels"],
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    manifest = {
        "source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else source.name,
        "dataset_version": dataset.get("dataset_version", "unspecified"),
        "seed": seed,
        "validation_fraction": validation_fraction,
        "training_examples": len(training),
        "validation_examples": len(validation),
        "note": "Starter dataset only. Review labels and add substantially more examples before fine-tuning.",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"total": len(examples), "training": len(training), "validation": len(validation)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    counts = prepare_dataset(args.source, args.output, args.validation_fraction, args.seed)
    print(
        f"Dataset validated: {counts['total']} examples "
        f"({counts['training']} train, {counts['validation']} validation)."
    )
    if counts["total"] < 100:
        print("WARNING: this is a small starter dataset, not enough for reliable fine-tuning.")
    print(f"Prepared files: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
