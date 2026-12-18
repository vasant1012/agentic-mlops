"""Application orchestration kept thin so the core remains easy to change."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from src.analysis import analyze
from src.connector import MLflowConnector, load_snapshot
from src.schemas import AnalysisReport, AnalysisRequest, MetricSpec, Objective


def analyze_snapshot(
    path: str | Path,
    primary_metric: str,
    objective: Objective,
    *,
    secondary_metric: str | None = None,
    secondary_objective: Objective = Objective.MINIMIZE,
    baseline_run_id: str | None = None,
) -> AnalysisReport:
    runs = load_snapshot(path)
    secondary = (
        [MetricSpec(name=secondary_metric, objective=secondary_objective)]
        if secondary_metric
        else []
    )
    return analyze(
        AnalysisRequest(
            runs=runs,
            primary_metric=MetricSpec(name=primary_metric, objective=objective),
            secondary_metrics=secondary,
            baseline_run_id=baseline_run_id,
            source=f"snapshot:{Path(path).name}",
        )
    )


def analyze_live(
    tracking_uri: str | None,
    experiment_id: str,
    primary_metric: str,
    objective: Objective,
    *,
    secondary_metric: str | None = None,
    secondary_objective: Objective = Objective.MINIMIZE,
    baseline_run_id: str | None = None,
    max_results: int = 100,
    statuses: set[str] | None = None,
    start_after: datetime | None = None,
    start_before: datetime | None = None,
) -> AnalysisReport:
    connector = MLflowConnector(tracking_uri)
    runs = connector.get_runs(
        experiment_id,
        max_results=max_results,
        statuses=statuses,
        start_after=start_after,
        start_before=start_before,
    )
    if not runs:
        raise ValueError("No runs matched the selected experiment and filters")
    secondary = (
        [MetricSpec(name=secondary_metric, objective=secondary_objective)]
        if secondary_metric
        else []
    )
    return analyze(
        AnalysisRequest(
            runs=runs,
            primary_metric=MetricSpec(name=primary_metric, objective=objective),
            secondary_metrics=secondary,
            baseline_run_id=baseline_run_id,
            source=f"live:{tracking_uri or 'default'}:{experiment_id}",
        )
    )
