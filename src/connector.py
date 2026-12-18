"""Public-API-only MLflow connector with explicit live/snapshot handling."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.schemas import RunRecord


class MLflowConnectionError(RuntimeError):
    """A user-actionable MLflow connection or query failure."""


class MLflowConnector:
    def __init__(self, tracking_uri: str | None = None) -> None:
        self.tracking_uri = tracking_uri

    def _client(self) -> Any:
        try:
            from mlflow import MlflowClient

            return MlflowClient(tracking_uri=self.tracking_uri)
        except Exception as exc:  # pragma: no cover - import/environment specific
            raise MLflowConnectionError(
                "MLflow is unavailable. Check the tracking URI, credentials, and installation."
            ) from exc

    def test_connection(self) -> None:
        try:
            self._client().search_experiments(max_results=1)
        except Exception as exc:
            raise MLflowConnectionError(
                f"Cannot connect to MLflow at '{self.tracking_uri or 'default tracking URI'}'."
            ) from exc

    def list_experiments(self, max_results: int = 100) -> list[dict[str, str]]:
        try:
            experiments = self._client().search_experiments(max_results=max_results)
            return [
                {
                    "experiment_id": str(experiment.experiment_id),
                    "name": experiment.name,
                    "lifecycle_stage": experiment.lifecycle_stage,
                }
                for experiment in experiments
            ]
        except Exception as exc:
            raise MLflowConnectionError("Could not list MLflow experiments.") from exc

    def get_runs(
        self,
        experiment_id: str,
        *,
        max_results: int = 100,
        statuses: set[str] | None = None,
        start_after: datetime | None = None,
        start_before: datetime | None = None,
    ) -> list[RunRecord]:
        if max_results < 1 or max_results > 5000:
            raise ValueError("max_results must be between 1 and 5000")
        try:
            raw_runs = self._client().search_runs(
                experiment_ids=[experiment_id],
                order_by=["attributes.start_time DESC"],
                max_results=max_results,
            )
        except Exception as exc:
            raise MLflowConnectionError(
                f"Could not retrieve runs for experiment '{experiment_id}'."
            ) from exc

        wanted = {status.upper() for status in statuses} if statuses else None
        result: list[RunRecord] = []
        for run in raw_runs:
            start_time = (
                datetime.fromtimestamp(run.info.start_time / 1000, tz=timezone.utc)  # noqa: UP017
                if run.info.start_time
                else None
            )
            if wanted and run.info.status.upper() not in wanted:
                continue
            if start_after and (start_time is None or start_time < start_after):
                continue
            if start_before and (start_time is None or start_time > start_before):
                continue
            datasets: list[dict[str, Any]] = []
            for item in getattr(run, "inputs", []) or []:
                datasets.append({"dataset": str(item)})
            result.append(
                RunRecord(
                    run_id=run.info.run_id,
                    experiment_id=str(run.info.experiment_id),
                    status=run.info.status,
                    start_time=start_time,
                    end_time=(
                        datetime.fromtimestamp(run.info.end_time / 1000, tz=timezone.utc)  # noqa: UP017
                        if run.info.end_time
                        else None
                    ),
                    params=dict(run.data.params),
                    metrics={key: float(value) for key, value in run.data.metrics.items()},
                    tags=dict(run.data.tags),
                    dataset_inputs=datasets,
                )
            )
        return result


def load_snapshot(path: str | Path) -> list[RunRecord]:
    """Load either the legacy run_0 mapping or the V2 {runs:[...]} format."""
    snapshot_path = Path(path)
    try:
        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Snapshot not found: {snapshot_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Snapshot is not valid JSON: {snapshot_path}") from exc

    raw_runs: list[dict[str, Any]]
    if isinstance(payload, dict) and isinstance(payload.get("runs"), list):
        raw_runs = payload["runs"]
    elif isinstance(payload, dict) and all(
        key.startswith("run_") and isinstance(value, dict)
        for key, value in payload.items()
    ):
        raw_runs = list(payload.values())
    else:
        raise ValueError("Snapshot must be an object containing runs")
    if not raw_runs:
        raise ValueError("Snapshot contains no runs")
    try:
        return [RunRecord.model_validate(run) for run in raw_runs]
    except Exception as exc:
        raise ValueError("Snapshot run data does not match the expected schema") from exc


def save_snapshot(runs: list[RunRecord], path: str | Path, *, source: str) -> None:
    payload = {
        "snapshot_version": "2.0",
        "created_at": datetime.now().astimezone().isoformat(),
        "source": source,
        "runs": [run.model_dump(mode="json") for run in runs],
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
