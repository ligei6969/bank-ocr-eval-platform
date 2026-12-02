"""Validate synthetic datasets and freeze the exact inputs of a run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIELDS = {
    "bank_card": ("card_number", "name", "valid_date"),
    "id_card_front": ("name", "gender", "nation", "birth", "address", "id_number"),
    "id_card_back": ("issue_authority", "valid_period"),
}


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def image_path(value: str) -> Path:
    path = (ROOT / value).resolve()
    if not path.is_relative_to((ROOT / "data").resolve()):
        raise ValueError("Images must be inside the repository data directory")
    return path


def freeze_samples(
    labels: Path, snapshot: Path, *, mode: str, doc_type: str = "all",
    quality_type: str = "all", limit: int = 100,
) -> list[dict]:
    if mode not in {"replay", "mock", "paddle"}:
        raise ValueError("Unsupported evaluation mode")
    if doc_type != "all" and doc_type not in FIELDS:
        raise ValueError("Unsupported document type")
    if not 1 <= limit <= 10000:
        raise ValueError("limit must be between 1 and 10000")
    labels_data = json.loads(labels.read_text(encoding="utf-8"))
    if not isinstance(labels_data, list):
        raise ValueError("Labels must be a list")
    observations = {}
    if mode == "replay":
        data = json.loads(snapshot.read_text(encoding="utf-8"))
        if data.get("schema_version") != 1:
            raise ValueError("Unsupported OCR snapshot schema")
        observations = data["observations"]
    selected = [row for row in labels_data
                if (doc_type == "all" or row.get("doc_type") == doc_type)
                and (quality_type == "all" or row.get("quality_type") == quality_type)][:limit]
    if not selected:
        raise ValueError("No samples match the selection")
    result, seen = [], set()
    for row in selected:
        kind = row.get("doc_type")
        if kind not in FIELDS or row.get("is_synthetic") is not True:
            raise ValueError("Only supported, explicitly synthetic samples are accepted")
        relative = row["image_path"].replace("\\", "/")
        path = image_path(relative)
        canonical = path.relative_to(ROOT).as_posix()
        if canonical in seen:
            raise ValueError(f"Duplicate sample path: {canonical}")
        seen.add(canonical)
        expected = row.get("fields") or {}
        if any(not isinstance(expected.get(key), str) or not expected[key].strip()
               for key in FIELDS[kind]):
            raise ValueError(f"Missing ground truth fields: {canonical}")
        item = {
            "id": digest(canonical)[:24], "image_path": canonical,
            "doc_type": kind, "quality_type": row.get("quality_type", "unknown"),
            "expected": {key: expected[key] for key in FIELDS[kind]},
        }
        if mode == "replay":
            observation = observations.get(canonical)
            if not observation:
                raise ValueError(f"Missing OCR observation: {canonical}")
            texts = observation.get("ocr_texts")
            if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
                raise ValueError(f"Invalid OCR text: {canonical}")
            item["observation"] = {
                "texts": texts, "runtime": observation.get("ocr_runtime", {}),
            }
            item["image_sha256"] = observation.get("image_sha256", "")
            if not item["image_sha256"]:
                raise ValueError(f"Missing image fingerprint: {canonical}")
        else:
            item["image_sha256"] = file_digest(path)
        result.append(item)
    return result


def dataset_fingerprint(samples: list[dict]) -> str:
    # Observations and engine versions may change during a comparison; GT must not.
    return digest([{k: v for k, v in item.items() if k != "observation"}
                   for item in sorted(samples, key=lambda item: item["id"])])
