"""Leave-one-out evaluation for CineForge's retrieval baseline.

Run from repository root:
    python training_data/evaluate_model.py
Metrics are descriptive only; the starter dataset is too small for robust claims.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cineforge_model import load_examples, retrieve  # noqa: E402


def evaluate(dataset_path: Path) -> dict:
    examples = load_examples(dataset_path)
    correct = 0
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    rows = []
    for example in examples:
        result = retrieve(example["prompt"], examples, top_k=1,
                          exclude_ids={example["id"]})
        if not result:
            continue
        actual = example["labels"]["category"]
        predicted = result[0]["category"]
        correct += int(actual == predicted)
        confusion[actual][predicted] += 1
        rows.append({"id": example["id"], "actual": actual, "predicted": predicted,
                     "correct": actual == predicted, "score": result[0]["score"]})
    total = len(rows)
    labels = sorted({row["actual"] for row in rows})
    per_class = {}
    for label in labels:
        support = sum(row["actual"] == label for row in rows)
        hits = sum(row["actual"] == label and row["predicted"] == label for row in rows)
        per_class[label] = {"correct": hits, "support": support,
                            "recall": round(hits / support, 4) if support else 0.0}
    return {
        "evaluation": "leave_one_out_nearest_example_category",
        "examples_evaluated": total,
        "top1_accuracy": round(correct / total, 4) if total else 0.0,
        "per_class_recall": per_class,
        "confusion_counts": {key: dict(value) for key, value in confusion.items()},
        "predictions": rows,
        "warning": "Tiny starter dataset; leave-one-out results are not evidence of production generalization.",
    }


def main() -> int:
    report = evaluate(ROOT / "training_data" / "cineforge_prompt_labels.json")
    output = ROOT / "training_data" / "evaluation_report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "evaluation", "examples_evaluated", "top1_accuracy", "warning"
    )}, indent=2))
    print(f"Full report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
