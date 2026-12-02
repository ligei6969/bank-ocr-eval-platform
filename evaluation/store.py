"""Atomic local run artifacts and OS locks that release when a process dies."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from uuid import uuid4

from evaluation.metrics import summarize


class RunBusy(RuntimeError):
    """A local worker already owns the execution slot."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def exclusive(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RunBusy("Another evaluation worker is running") from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class RunStore:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def directory(self, run_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise ValueError("Invalid run ID")
        path = self.root / run_id
        if not (path / "manifest.json").is_file():
            raise FileNotFoundError("Evaluation run not found")
        return path

    def create(self, manifest: dict) -> str:
        run_id = uuid4().hex
        path = self.root / run_id
        path.mkdir(parents=True)
        write_json(path / "state.json", {"state": "pending", "updated_at": now(), "error": None})
        write_json(path / "manifest.json", manifest)
        return run_id

    def state(self, run_id: str, state: str, error: str | None = None) -> None:
        write_json(self.directory(run_id) / "state.json",
                   {"state": state, "updated_at": now(), "error": error})

    def result(self, run_id: str, result: dict) -> None:
        if not re.fullmatch(r"[0-9a-f]{24}", result["sample_id"]):
            raise ValueError("Invalid sample ID")
        write_json(self.directory(run_id) / "results" / f"{result['sample_id']}.json", result)

    def read(self, run_id: str) -> dict:
        path = self.directory(run_id)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        state = json.loads((path / "state.json").read_text(encoding="utf-8"))
        if state["state"] == "running":
            try:
                with exclusive(self.root / "worker.lock"):
                    state = state | {"state": "interrupted"}
            except RunBusy:
                pass
        results = [json.loads(item.read_text(encoding="utf-8"))
                   for item in sorted((path / "results").glob("*.json"))]
        return {"id": run_id, "manifest": manifest, **state, "results": results,
                "summary": summarize(manifest["samples"], results)}

    def list(self, limit: int = 50) -> list[dict]:
        paths = sorted(self.root.glob("*/manifest.json"), key=lambda path: path.stat().st_mtime, reverse=True)
        return [self.overview(self.read(path.parent.name)) for path in paths[:limit]]

    @staticmethod
    def overview(run: dict) -> dict:
        return {key: value for key, value in run.items() if key not in {"manifest", "results"}} | {
            "config": run["manifest"]["config"],
            "dataset_fingerprint": run["manifest"]["dataset_fingerprint"],
        }
