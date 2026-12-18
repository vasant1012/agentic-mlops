from __future__ import annotations

from fastapi.testclient import TestClient

from agentic_mlops.web import app

client = TestClient(app)


def test_health_and_home() -> None:
    assert client.get("/health").json()["status"] == "ok"
    assert "Trusted Experiment Copilot" in client.get("/").text


def test_validated_api() -> None:
    response = client.post(
        "/api/analyze",
        json={
            "runs": [
                {"run_id": "a", "metrics": {"score": 0.8}},
                {"run_id": "b", "metrics": {"score": 0.9}},
            ],
            "primary_metric": {"name": "score", "objective": "maximize"},
        },
    )
    assert response.status_code == 200
    assert response.json()["best_run"]["run_id"] == "b"


def test_demo_form_renders_expected_winner_and_exports() -> None:
    response = client.post(
        "/analyze",
        data={
            "source_mode": "snapshot",
            "snapshot_path": "tests/fixtures/current_sample.json",
            "primary_metric": "accuracy",
            "objective": "maximize",
            "secondary_metric": "log_loss",
            "secondary_objective": "minimize",
            "baseline_run_id": "",
            "max_results": "100",
            "tracking_uri": "",
            "experiment_id": "",
        },
    )
    assert response.status_code == 200
    assert "9fa5dc27108a4fb0be89497dfc8c6d5a" in response.text
    assert "Download JSON" in response.text
    assert "Download Markdown" in response.text
