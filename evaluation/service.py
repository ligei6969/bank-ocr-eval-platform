"""Task lifecycle with frozen inputs, bounded execution and resumable results."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
import multiprocessing
import os
from pathlib import Path
import platform
import time
from typing import Callable

from evaluation.adapters import worker
from evaluation.dataset import ROOT, dataset_fingerprint, digest, file_digest, freeze_samples
from evaluation.metrics import NORMALIZATION_VERSION
from evaluation.store import RunStore, exclusive, now

DEFAULT_LABELS = ROOT / "data/annotations/labels.json"
DEFAULT_SNAPSHOT = ROOT / "data/annotations/ocr_outputs.json"


def default_store() -> RunStore:
    return RunStore(Path(os.getenv("EVALUATION_RUNS_DIR", str(ROOT / "reports/evaluation-runs"))))


def runtime_fingerprint(mode: str) -> str:
    sources = list((ROOT / "evaluation").glob("*.py")) + [
        ROOT / "app" / filename for filename in
        ("field_parser.py", "id_card_parser.py", "ocr_service.py")
    ]
    packages = {}
    for package in (("paddleocr", "paddlepaddle", "paddlepaddle-gpu") if mode == "paddle" else ()):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "absent"
    return digest({"sources": {str(path.relative_to(ROOT)): file_digest(path) for path in sources},
                   "python": platform.python_version(), "platform": platform.platform(), "packages": packages})


def create_run(
    store: RunStore, *, mode: str = "replay", doc_type: str = "all",
    quality_type: str = "all", limit: int = 100, timeout: float = 120,
    labels: Path = DEFAULT_LABELS, snapshot: Path = DEFAULT_SNAPSHOT,
) -> str:
    if not 0.1 <= timeout <= 600:
        raise ValueError("timeout must be between 0.1 and 600 seconds")
    samples = freeze_samples(labels, snapshot, mode=mode, doc_type=doc_type, quality_type=quality_type, limit=limit)
    config = {"mode": mode, "doc_type": doc_type, "quality_type": quality_type,
              "limit": limit, "timeout": timeout}
    manifest = {"schema_version": 1, "created_at": now(), "config": config, "samples": samples,
                "dataset_fingerprint": dataset_fingerprint(samples),
                "metric_version": NORMALIZATION_VERSION, "runtime_fingerprint": runtime_fingerprint(mode)}
    manifest["input_fingerprint"] = digest(manifest)
    return store.create(manifest)


class Cancelled(RuntimeError):
    pass


def _receive(connection, process, cancel: Path, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cancel.exists():
            raise Cancelled()
        if connection.poll(min(0.1, max(0, deadline - time.monotonic()))):
            try:
                return connection.recv()
            except EOFError as exc:
                raise RuntimeError("OCR worker exited unexpectedly") from exc
        if not process.is_alive():
            raise RuntimeError("OCR worker exited unexpectedly")
    raise TimeoutError("OCR worker exceeded task timeout")


def execute_run(store: RunStore, run_id: str, *, retry_errors: bool = False,
                on_started: Callable[[], None] | None = None) -> dict:
    # No queue or automatic retry: one explicit local execution slot across CLI/API.
    with exclusive(store.root / "worker.lock"):
        run = store.read(run_id)
        manifest = run["manifest"]
        payload = {key: value for key, value in manifest.items() if key != "input_fingerprint"}
        if digest(payload) != manifest["input_fingerprint"]:
            raise ValueError("Run inputs have changed")
        mode = manifest["config"]["mode"]
        if runtime_fingerprint(mode) != manifest["runtime_fingerprint"]:
            raise ValueError("Code or runtime changed; create a new run instead of resuming")
        finished = {row["sample_id"] for row in run["results"]
                    if not retry_errors or row["status"] != "error"}
        remaining = [sample for sample in manifest["samples"] if sample["id"] not in finished]
        cancel = store.directory(run_id) / "cancel.request"
        cancel.unlink(missing_ok=True)
        if not remaining:
            store.state(run_id, "completed")
            if on_started:
                on_started()
            return store.read(run_id)
        store.state(run_id, "running")
        if on_started:
            on_started()
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(target=worker, args=(child, mode), daemon=True)
        started = False
        try:
            process.start()
            started = True
            child.close()
            ready = _receive(parent, process, cancel, manifest["config"]["timeout"])
            if not ready.get("ready"):
                raise RuntimeError(f"OCR initialization failed: {ready.get('fatal', 'unknown')}")
            for sample in remaining:
                if cancel.exists():
                    raise Cancelled()
                parent.send(sample)
                result = _receive(parent, process, cancel, manifest["config"]["timeout"])
                store.result(run_id, result)
            store.state(run_id, "completed")
        except (Cancelled, KeyboardInterrupt):
            store.state(run_id, "cancelled")
        except Exception as exc:
            store.state(run_id, "failed", type(exc).__name__)
        finally:
            parent.close()
            child.close()
            if started:
                # Also terminates hung native inference; no lingering background thread.
                if process.is_alive():
                    process.terminate()
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)
                process.close()
        return store.read(run_id)


def cancel_run(store: RunStore, run_id: str) -> dict:
    path = store.directory(run_id) / "cancel.request"
    path.touch()
    return {"id": run_id, "cancellation_requested": True}
