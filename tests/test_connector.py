from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_mlops.connector import MLflowConnector, load_snapshot, save_snapshot


def test_legacy_snapshot_round_trip(tmp_path: Path) -> None:
    source = tmp_path / "legacy.json"
    source.write_text(
        json.dumps({"run_0": {"run_id": "abc", "params": {}, "metrics": {"score": 1}}})
    )
    runs = load_snapshot(source)
    target = tmp_path / "v2.json"
    save_snapshot(runs, target, source="test")
    assert load_snapshot(target)[0].run_id == "abc"


def test_seeded_local_mlflow_store(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    tracking_uri = tmp_path.as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    experiment_id = mlflow.create_experiment("integration-test")
    with mlflow.start_run(experiment_id=experiment_id):
        mlflow.log_param("depth", 3)
        mlflow.log_metric("score", 0.91)
    connector = MLflowConnector(tracking_uri)
    connector.test_connection()
    experiments = connector.list_experiments()
    assert any(item["experiment_id"] == experiment_id for item in experiments)
    runs = connector.get_runs(experiment_id, statuses={"FINISHED"})
    assert len(runs) == 1
    assert runs[0].metrics["score"] == pytest.approx(0.91)
