"""Pure evaluation and comparison; errors remain in the denominator."""

from __future__ import annotations

from collections import Counter

NORMALIZATION_VERSION = "field-exact-v1"


def normalize(field: str, value: object) -> str:
    text = str(value or "").strip()
    if field in {"card_number", "id_number"}:
        return "".join(text.split()).upper()
    if field == "name":
        return text.upper()
    return text


def score(sample: dict, predicted: dict, texts: list[str]) -> dict:
    fields = {key: normalize(key, predicted.get(key)) == normalize(key, expected)
              for key, expected in sample["expected"].items()}
    return {
        "sample_id": sample["id"], "image_path": sample["image_path"],
        "status": "passed" if all(fields.values()) else "mismatch",
        "field_correct": fields, "predicted": predicted, "ocr_texts": texts,
        "expected": sample["expected"],
        "error": None,
    }


def summarize(samples: list[dict], results: list[dict]) -> dict:
    counts = Counter(row["status"] for row in results)
    expected_fields = sum(len(sample["expected"]) for sample in samples)
    correct = sum(sum(row.get("field_correct", {}).values()) for row in results)
    total = len(samples)
    return {
        "total": total, "completed": len(results), "pending": total - len(results),
        "passed": counts["passed"], "mismatch": counts["mismatch"],
        "errors": counts["error"],
        "execution_coverage": (counts["passed"] + counts["mismatch"]) / total if total else 0,
        "sample_exact_accuracy": counts["passed"] / total if total else 0,
        "field_accuracy": correct / expected_fields if expected_fields else 0,
    }


def compare_results(before: dict, after: dict) -> dict:
    if before["state"] != "completed" or after["state"] != "completed":
        raise ValueError("Only completed runs can be compared")
    for key in ("dataset_fingerprint", "metric_version"):
        if before["manifest"][key] != after["manifest"][key]:
            raise ValueError(f"Incompatible runs: {key}")
    old = {row["sample_id"]: row for row in before["results"]}
    new = {row["sample_id"]: row for row in after["results"]}
    if old.keys() != new.keys():
        raise ValueError("Incompatible sample sets")
    groups = {key: [] for key in ("regressions", "fixes", "stable_pass", "stable_failure", "execution_errors")}
    for sample_id in sorted(old):
        left, right = old[sample_id], new[sample_id]
        if "error" in (left["status"], right["status"]):
            group = "execution_errors"
        elif left["status"] == right["status"] == "passed":
            group = "stable_pass"
        elif left["status"] == "passed":
            group = "regressions"
        elif right["status"] == "passed":
            group = "fixes"
        else:
            group = "stable_failure"
        groups[group].append({"sample_id": sample_id, "image_path": right["image_path"],
                              "before": left["status"], "after": right["status"]})
    # Detect individual field regressions even if the sample already failed another field.
    field_regressions = [
        {"sample_id": sid, "field": field}
        for sid in sorted(old) if "error" not in (old[sid]["status"], new[sid]["status"])
        for field, correct in old[sid]["field_correct"].items()
        if correct and not new[sid]["field_correct"].get(field, False)
    ]
    return {"before": before["id"], "after": after["id"], "groups": groups,
            "counts": {key: len(rows) for key, rows in groups.items()},
            "field_regressions": field_regressions,
            "gate_passed": not (groups["regressions"] or groups["execution_errors"] or field_regressions)}
