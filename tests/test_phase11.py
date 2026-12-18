"""Regression tests for frozen Phase 1.1 exit criteria and minimal fixes."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from agentic_mlops.analysis import analyze
from agentic_mlops.connector import load_snapshot
from agentic_mlops.schemas import AnalysisRequest, MetricSpec, Objective, RunRecord
from agentic_mlops.validation import UnsupportedNumericClaim, validate_numeric_claims
from agentic_mlops.web import app

ROOT = Path(__file__).parents[1]


def _report(runs: list[RunRecord], *, secondary: bool = False):
    return analyze(AnalysisRequest(
        runs=runs,
        primary_metric=MetricSpec(name="score", objective=Objective.MAXIMIZE),
        secondary_metrics=[MetricSpec(name="latency", objective=Objective.MINIMIZE)]
        if secondary else [],
    ))


def test_missing_secondary_does_not_exclude_best_primary_run() -> None:
    report = _report([
        RunRecord(run_id="best", metrics={"score": 0.95}),
        RunRecord(run_id="complete", metrics={"score": 0.90, "latency": 20}),
    ], secondary=True)
    assert report.best_run.run_id == "best"
    assert report.analyzed_run_count == 2
    assert report.ranked_runs[0].is_pareto_optimal is None  # incomparable
    assert any("secondary metric" in warning for warning in report.warnings)


def test_secondary_missing_only_affects_primary_ties() -> None:
    report = _report([
        RunRecord(run_id="missing", metrics={"score": 0.9}),
        RunRecord(run_id="complete", metrics={"score": 0.9, "latency": 30}),
        RunRecord(run_id="inferior", metrics={"score": 0.89, "latency": 1}),
    ], secondary=True)
    assert [item.run_id for item in report.ranked_runs] == ["complete", "missing", "inferior"]


def test_invalid_metrics_and_duplicate_runs_rejected() -> None:
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValidationError, match="finite"):
            RunRecord(run_id="bad", metrics={"score": value})
    with pytest.raises(ValidationError, match="Run IDs must be unique"):
        AnalysisRequest(runs=[RunRecord(run_id="same"), RunRecord(run_id="same")],
            primary_metric=MetricSpec(name="score", objective=Objective.MAXIMIZE))


def test_malformed_snapshot_does_not_get_accepted_as_runs(tmp_path: Path) -> None:
    malformed = tmp_path / "malformed.json"
    malformed.write_text(json.dumps({"source": {"run_id": "fake", "metrics": {"score": 1}}}))
    with pytest.raises(ValueError, match="Snapshot must"):
        load_snapshot(malformed)


def test_html_escapes_untrusted_run_identifiers_and_json_is_valid() -> None:
    client = TestClient(app)
    payload = {
        "runs": [{"run_id": "</script><script>alert(1)</script>", "metrics": {"score": 0.99}}],
        "primary_metric": {"name": "score", "objective": "maximize"},
    }
    response = client.post("/api/analyze", json=payload)
    assert response.status_code == 200
    assert response.json()["best_run"]["run_id"] == payload["runs"][0]["run_id"]


def test_web_missing_snapshot_returns_readable_error() -> None:
    client = TestClient(app)
    response = client.post("/analyze", data={
        "source_mode": "snapshot", "snapshot_path": "unavailable.json",
        "primary_metric": "score", "objective": "maximize",
    })
    assert response.status_code == 422
    assert "Snapshot not found" in response.text


def test_web_secondary_values_visible() -> None:
    client = TestClient(app)
    response = client.post("/analyze", data={
        "source_mode": "snapshot", "snapshot_path": str(ROOT / "tests/fixtures/current_sample.json"),
        "primary_metric": "accuracy", "objective": "maximize",
        "secondary_metric": "log_loss", "secondary_objective": "minimize",
    })
    assert response.status_code == 200
    assert "log_loss" in response.text
    assert "0.0350375429843" in response.text


def test_demo_runs_outside_repository_from_package_fixture(tmp_path: Path) -> None:
    environment = {"PYTHONPATH": str(ROOT / "src")}
    import os
    env = {**os.environ, **environment}
    result = subprocess.run([sys.executable, "-m", "agentic_mlops.cli", "demo", "--format", "json"],
        cwd=tmp_path, env=env, text=True, capture_output=True, check=True)
    payload = json.loads(result.stdout)
    assert payload["best_run"]["run_id"] == "9fa5dc27108a4fb0be89497dfc8c6d5a"


def test_numeric_claim_not_whitelisted_from_run_id() -> None:
    report = _report([RunRecord(run_id="run42", metrics={"score": 0.9})])
    with pytest.raises(UnsupportedNumericClaim):
        validate_numeric_claims("The improvement was 42%", report)


def test_narrative_metric_is_not_mislabeled_percentage() -> None:
    report = _report([RunRecord(run_id="best", metrics={"score": 0.9})])
    with pytest.raises(UnsupportedNumericClaim):
        validate_numeric_claims("Accuracy is 0.9%", report)


def test_ranking_tie_evidence_includes_compared_runs() -> None:
    report = _report([
        RunRecord(run_id="a", metrics={"score": 0.9, "latency": 30}),
        RunRecord(run_id="b", metrics={"score": 0.9, "latency": 20}),
    ], secondary=True)
    assert set(report.evidence[0].run_ids) == {"a", "b"}
    assert report.best_run.run_id == "b"
