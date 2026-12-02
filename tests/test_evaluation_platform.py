"""Evaluation lifecycle contracts using synthetic data and real process execution."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from evaluation.dataset import ROOT, digest, freeze_samples
from evaluation.metrics import compare_results, score, summarize
from evaluation.service import create_run, execute_run, _receive, Cancelled
from evaluation.store import RunBusy, RunStore, exclusive, write_json


@pytest.fixture
def inputs(tmp_path):
    rows = []
    observations = {}
    for index in range(2):
        path = f"data/synthetic-evaluation-{index}.png"
        rows.append({"image_path": path, "doc_type": "bank_card", "quality_type": "normal",
                     "is_synthetic": True, "fields": {
                         "card_number": "0000000000000000", "name": "ZHANG SAN", "valid_date": "12/30"}})
        observations[path] = {"image_sha256": str(index) * 64,
                              "ocr_texts": ["TEST BANK", "0000000000000000", "CARD HOLDER", "ZHANG SAN", "12/30"],
                              "parsed_fields": {"name": "WRONG SAVED VALUE"}}
    labels, snapshot = tmp_path / "labels.json", tmp_path / "snapshot.json"
    labels.write_text(json.dumps(rows), encoding="utf-8")
    snapshot.write_text(json.dumps({"schema_version": 1, "observations": observations}), encoding="utf-8")
    return {"labels": labels, "snapshot": snapshot}


@pytest.fixture
def store(tmp_path):
    return RunStore(tmp_path / "runs")


def test_real_replay_process_and_resume_do_not_rewrite_results(store, inputs):
    run_id = create_run(store, **inputs)
    run = execute_run(store, run_id)
    assert run["state"] == "completed"
    assert run["summary"]["passed"] == 2
    assert run["results"][0]["predicted"]["name"] == "ZHANG SAN"
    paths = list((store.directory(run_id) / "results").glob("*.json"))
    timestamps = [path.stat().st_mtime_ns for path in paths]
    execute_run(store, run_id)
    assert timestamps == [path.stat().st_mtime_ns for path in paths]


def test_resume_only_remaining_samples_after_worker_interruption(store, inputs):
    run_id = create_run(store, **inputs)
    sample = store.read(run_id)["manifest"]["samples"][0]
    store.result(run_id, score(sample, sample["expected"], []))
    saved = store.directory(run_id) / "results" / f"{sample['id']}.json"
    stamp = saved.stat().st_mtime_ns
    store.state(run_id, "running")  # Simulates parent death after committed sample.
    assert store.read(run_id)["state"] == "interrupted"
    result = execute_run(store, run_id)
    assert result["summary"]["completed"] == 2
    assert saved.stat().st_mtime_ns == stamp


def test_resume_rejects_changed_code(store, inputs, monkeypatch):
    run_id = create_run(store, **inputs)
    monkeypatch.setattr("evaluation.service.runtime_fingerprint", lambda mode: "changed")
    with pytest.raises(ValueError, match="Code or runtime"):
        execute_run(store, run_id)


def test_resume_rejects_modified_manifest(store, inputs):
    run_id = create_run(store, **inputs)
    run = store.read(run_id)
    run["manifest"]["samples"][0]["expected"]["name"] = "TAMPERED"
    write_json(store.directory(run_id) / "manifest.json", run["manifest"])
    with pytest.raises(ValueError, match="inputs have changed"):
        execute_run(store, run_id)


def test_original_inputs_can_change_without_changing_frozen_run(store, inputs):
    run_id = create_run(store, **inputs)
    inputs["labels"].write_text("[]", encoding="utf-8")
    inputs["snapshot"].write_text("{}", encoding="utf-8")
    assert execute_run(store, run_id)["summary"]["passed"] == 2


@pytest.mark.parametrize("change,match", [
    (lambda rows: rows.append(copy.deepcopy(rows[0])), "Duplicate"),
    (lambda rows: rows[0].update(is_synthetic=False), "synthetic"),
    (lambda rows: rows[0].update(image_path="../outside.png"), "data directory"),
    (lambda rows: rows[0]["fields"].pop("name"), "ground truth"),
])
def test_dataset_rejects_invalid_inputs(inputs, change, match):
    rows = json.loads(inputs["labels"].read_text())
    change(rows)
    inputs["labels"].write_text(json.dumps(rows))
    with pytest.raises(ValueError, match=match):
        freeze_samples(**inputs, mode="replay")


def test_missing_snapshot_never_falls_back_to_live_engine(inputs):
    inputs["snapshot"].write_text(json.dumps({"schema_version": 1, "observations": {}}))
    with pytest.raises(ValueError, match="Missing OCR"):
        freeze_samples(**inputs, mode="replay")


def test_errors_are_in_metrics_denominator():
    samples = [{"expected": {"name": "A"}} for _ in range(10)]
    results = [{"status": "passed", "field_correct": {"name": True}} for _ in range(7)]
    results += [{"status": "mismatch", "field_correct": {"name": False}} for _ in range(2)]
    results += [{"status": "error", "field_correct": {}}]
    summary = summarize(samples, results)
    assert summary["execution_coverage"] == 0.9
    assert summary["sample_exact_accuracy"] == 0.7
    assert summary["field_accuracy"] == 0.7
    assert summary["errors"] == 1


def test_compare_catches_field_regression_inside_already_failed_sample():
    before = {"id": "before", "state": "completed", "manifest": {
        "dataset_fingerprint": "same", "metric_version": "same"},
        "results": [{"sample_id": "x", "image_path": "data/x.png", "status": "mismatch",
                     "field_correct": {"name": False, "card_number": True}}]}
    after = copy.deepcopy(before)
    after["id"] = "after"
    after["results"][0]["field_correct"]["card_number"] = False
    comparison = compare_results(before, after)
    assert comparison["counts"]["stable_failure"] == 1
    assert comparison["field_regressions"] == [{"sample_id": "x", "field": "card_number"}]
    assert not comparison["gate_passed"]
    after["manifest"]["dataset_fingerprint"] = "different"
    with pytest.raises(ValueError, match="Incompatible"):
        compare_results(before, after)


def test_global_lock_rejects_concurrent_worker(store, inputs):
    run_id = create_run(store, **inputs)
    with exclusive(store.root / "worker.lock"):
        with pytest.raises(RunBusy):
            execute_run(store, run_id)
    assert execute_run(store, run_id)["state"] == "completed"


def test_cancel_and_timeout_are_bounded(tmp_path):
    class Connection:
        def poll(self, timeout):
            return False

    class Process:
        def is_alive(self):
            return True

    cancel = tmp_path / "cancel"
    with pytest.raises(TimeoutError):
        _receive(Connection(), Process(), cancel, 0.01)
    cancel.touch()
    with pytest.raises(Cancelled):
        _receive(Connection(), Process(), cancel, 1)


def test_run_timeout_leaves_resumable_failed_state(store, inputs):
    run_id = create_run(store, timeout=0.1, **inputs)
    # Spawn/import takes longer than 0.1s on supported environments; force timeout
    # at the receive boundary so the test does not depend on machine speed.
    from unittest.mock import patch
    with patch("evaluation.service._receive", side_effect=TimeoutError):
        run = execute_run(store, run_id)
    assert run["state"] == "failed"
    assert run["summary"]["completed"] == 0


def test_cli_returns_failure_for_regression_not_false_green(store, inputs):
    run_id = create_run(store, **inputs)
    run = execute_run(store, run_id)
    row = run["results"][0]
    row["status"] = "mismatch"
    row["field_correct"]["name"] = False
    store.result(run_id, row)
    command = [sys.executable, "-m", "scripts.evaluation", "--store", str(store.root), "run", run_id]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 1, result.stdout + result.stderr
    assert json.loads(result.stdout)["summary"]["mismatch"] == 1


def test_api_requires_admin_and_csrf(authenticated_admin_client, tmp_path, monkeypatch):
    monkeypatch.setenv("EVALUATION_RUNS_DIR", str(tmp_path / "api-runs"))
    response = authenticated_admin_client.post("/api/evaluations", json={"limit": 1})
    assert response.status_code == 201, response.text
    run_id = response.json()["id"]
    assert authenticated_admin_client.get(f"/api/evaluations/{run_id}").status_code == 200
    assert authenticated_admin_client.get(f"/api/evaluations/{run_id}/results").json()["total"] == 0
    authenticated_admin_client.headers.pop("X-CSRF-Token")
    assert authenticated_admin_client.post("/api/evaluations", json={"limit": 1}).status_code == 403


def test_api_rejects_regular_user(authenticated_client):
    assert authenticated_client.get("/api/evaluations").status_code == 403


def test_api_rejects_anonymous(isolated_auth_client):
    assert isolated_auth_client.get("/api/evaluations").status_code == 401


def test_portal_assets_work_without_windows_mime_registry(isolated_auth_client, monkeypatch):
    def forbidden(*args, **kwargs):
        raise PermissionError("registry unavailable")
    monkeypatch.setattr("starlette.responses.guess_type", forbidden)
    response = isolated_auth_client.get("/static/portal/evaluations.js")
    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]
    cached = isolated_auth_client.get("/static/portal/evaluations.js", headers={"If-None-Match": response.headers["etag"]})
    assert cached.status_code == 304


def test_evaluation_page_requires_admin(authenticated_client):
    assert authenticated_client.get("/admin/evaluations").status_code == 403


def test_evaluation_page_is_available_to_admin(authenticated_admin_client):
    assert authenticated_admin_client.get("/admin/evaluations").status_code == 200
