"""Admin-only evaluation control plane; long work runs outside HTTP processes."""

from __future__ import annotations

from contextlib import contextmanager
import os
import subprocess
import sys
import time
import json
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app.auth_routes import require_admin_api_user
from app.csrf import validate_csrf_request
from evaluation.dataset import ROOT
from evaluation.metrics import compare_results
from evaluation.service import cancel_run, create_run, default_store
from evaluation.store import RunBusy

router = APIRouter(prefix="/api/evaluations", tags=["Evaluation tasks"],
                   dependencies=[Depends(require_admin_api_user)])


class CreateRun(BaseModel):
    mode: Literal["replay", "mock", "paddle"] = "replay"
    doc_type: Literal["all", "bank_card", "id_card_front", "id_card_back"] = "all"
    quality_type: str = Field(default="all", max_length=40)
    limit: int = Field(default=100, ge=1, le=10000)
    timeout: float = Field(default=120, ge=0.1, le=600)


@contextmanager
def errors():
    try:
        yield
    except FileNotFoundError as exc:
        raise HTTPException(404, "Run or configured dataset not found") from exc
    except RunBusy as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("", status_code=201, dependencies=[Depends(validate_csrf_request)])
def create(body: CreateRun) -> dict:
    with errors():
        store = default_store()
        run_id = create_run(store, **body.model_dump())
        return store.overview(store.read(run_id))


@router.get("")
def list_runs(limit: int = Query(50, ge=1, le=100)) -> list[dict]:
    return default_store().list(limit)


@router.get("/compare")
def compare(before: str, after: str) -> dict:
    with errors():
        store = default_store()
        return compare_results(store.read(before), store.read(after))


@router.get("/{run_id}")
def detail(run_id: str) -> dict:
    with errors():
        store = default_store()
        run = store.read(run_id)
        return store.overview(run) | {"manifest": {key: value for key, value in run["manifest"].items()
                                                   if key != "samples"}}


@router.get("/{run_id}/results")
def results(run_id: str, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200)) -> dict:
    with errors():
        rows = default_store().read(run_id)["results"]
        return {"total": len(rows), "items": rows[offset:offset + limit]}


@router.post("/{run_id}/start", status_code=202, dependencies=[Depends(validate_csrf_request)])
def start(run_id: str, retry_errors: bool = False) -> dict:
    with errors():
        store = default_store()
        directory = store.directory(run_id)
        token = uuid4().hex
        receipt = directory / f"dispatch-{token}.json"
        with (directory / "worker.log").open("ab") as log:
            args = [sys.executable, "-m", "scripts.evaluation", "--store", str(store.root),
                    "run", run_id, "--receipt", token]
            if retry_errors:
                args.append("--retry-errors")
            process = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if receipt.exists():
                outcome = json.loads(receipt.read_text(encoding="utf-8"))
                if not outcome["accepted"]:
                    process.wait(timeout=5)
                    raise HTTPException(409, outcome["error"])
                return {"id": run_id, "dispatch": "accepted", "status_url": f"/api/evaluations/{run_id}"}
            if process.poll() is not None:
                raise HTTPException(500, "Evaluation worker failed to start")
            time.sleep(0.05)
        # This is an explicit pending receipt, not a claim that work has started.
        return {"id": run_id, "dispatch": "pending", "status_url": f"/api/evaluations/{run_id}"}


@router.post("/{run_id}/cancel", status_code=202, dependencies=[Depends(validate_csrf_request)])
def cancel(run_id: str) -> dict:
    with errors():
        return cancel_run(default_store(), run_id)
