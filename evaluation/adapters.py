"""OCR modes share the production parsers; replay never uses saved parsed fields."""

from __future__ import annotations

from app.field_parser import parse_bank_card_fields
from app.id_card_parser import parse_id_card_fields
from app.ocr_service import _get_paddle_ocr_engine, recognize_text
from evaluation.dataset import file_digest, image_path
from evaluation.metrics import score


def initialize(mode: str) -> None:
    if mode == "paddle":
        # Missing dependencies/model initialization are task failures, not 2100 bad images.
        _get_paddle_ocr_engine()


def evaluate(sample: dict, mode: str) -> dict:
    if mode == "replay":
        texts = sample["observation"]["texts"]
    else:
        path = image_path(sample["image_path"])
        if file_digest(path) != sample["image_sha256"]:
            raise ValueError("Image changed since task creation")
        texts = recognize_text(str(path), mode=mode)
    text = "\n".join(texts)
    if sample["doc_type"] == "bank_card":
        predicted = parse_bank_card_fields(text)
    else:
        predicted = parse_id_card_fields(text)["fields"]
    return score(sample, predicted, texts)


def worker(connection, mode: str) -> None:
    """One spawned process owns one OCR engine for the lifetime of a run."""
    try:
        try:
            initialize(mode)
        except Exception as exc:
            connection.send({"fatal": type(exc).__name__})
            return
        connection.send({"ready": True})
        while True:
            try:
                sample = connection.recv()
            except EOFError:
                return
            if sample is None:
                return
            try:
                result = evaluate(sample, mode)
            except Exception as exc:
                # No raw exception text: OCR backends may echo sensitive input paths/data.
                result = {"sample_id": sample["id"], "image_path": sample["image_path"],
                          "status": "error", "field_correct": {}, "error": type(exc).__name__,
                          "expected": sample["expected"]}
            connection.send(result)
    finally:
        connection.close()
