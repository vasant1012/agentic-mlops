from __future__ import annotations

from agentic_mlops.schemas import RunRecord


def run(
    run_id: str, value: float | None, *, status: str = "FINISHED", **metrics: float
) -> RunRecord:
    all_metrics = dict(metrics)
    if value is not None:
        all_metrics["score"] = value
    return RunRecord(
        run_id=run_id, status=status, metrics=all_metrics, params={"depth": run_id[-1]}
    )
