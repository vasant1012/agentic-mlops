from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_mlops.analysis import analyze
from agentic_mlops.connector import load_snapshot
from agentic_mlops.schemas import AnalysisRequest, MetricSpec, Objective, RunRecord

FIXTURE = Path(__file__).parent / "fixtures" / "current_sample.json"


def request(
    runs: list[RunRecord], objective: Objective = Objective.MAXIMIZE, **kwargs: object
) -> AnalysisRequest:
    return AnalysisRequest(
        runs=runs,
        primary_metric=MetricSpec(name="score", objective=objective),
        **kwargs,
    )


def test_current_sample_regression_winner_and_json_object() -> None:
    report = analyze(
        AnalysisRequest(
            runs=load_snapshot(FIXTURE),
            primary_metric=MetricSpec(name="accuracy", objective=Objective.MAXIMIZE),
            secondary_metrics=[MetricSpec(name="log_loss", objective=Objective.MINIMIZE)],
            source="snapshot:test",
        )
    )
    assert report.best_run.run_id == "9fa5dc27108a4fb0be89497dfc8c6d5a"
    assert report.best_run.primary_value == 1.0
    payload = json.loads(report.model_dump_json())
    assert isinstance(payload, dict)
    assert payload["best_run"]["run_id"] == "9fa5dc27108a4fb0be89497dfc8c6d5a"


def test_minimize_metric() -> None:
    report = analyze(
        request(
            [
                RunRecord(run_id="a", metrics={"score": 0.3}),
                RunRecord(run_id="b", metrics={"score": 0.1}),
            ],
            Objective.MINIMIZE,
        )
    )
    assert report.best_run.run_id == "b"


def test_tie_uses_secondary_metric() -> None:
    runs = [
        RunRecord(run_id="a", metrics={"score": 0.9, "loss": 0.3}),
        RunRecord(run_id="b", metrics={"score": 0.9, "loss": 0.2}),
    ]
    report = analyze(
        request(runs, secondary_metrics=[MetricSpec(name="loss", objective=Objective.MINIMIZE)])
    )
    assert report.best_run.run_id == "b"
    assert any("tie" in warning.lower() for warning in report.warnings)


def test_missing_and_failed_runs_are_excluded() -> None:
    runs = [
        RunRecord(run_id="good", metrics={"score": 0.7}),
        RunRecord(run_id="missing", metrics={}),
        RunRecord(run_id="failed", status="FAILED", metrics={"score": 1.0}),
    ]
    report = analyze(request(runs))
    assert report.best_run.run_id == "good"
    assert report.run_count == 3
    assert report.analyzed_run_count == 1
    assert any("Excluded 2" in warning for warning in report.warnings)


def test_contradictory_metrics_produce_pareto_candidates() -> None:
    runs = [
        RunRecord(run_id="accurate", metrics={"score": 0.95, "latency": 100}),
        RunRecord(run_id="fast", metrics={"score": 0.90, "latency": 10}),
        RunRecord(run_id="dominated", metrics={"score": 0.80, "latency": 120}),
    ]
    report = analyze(
        request(runs, secondary_metrics=[MetricSpec(name="latency", objective=Objective.MINIMIZE)])
    )
    pareto = {item.run_id for item in report.ranked_runs if item.is_pareto_optimal}
    assert pareto == {"accurate", "fast"}


def test_parameter_claims_are_hypotheses_and_no_variation_warns() -> None:
    fixed = [
        RunRecord(run_id="a", metrics={"score": 0.7}, params={"depth": "2"}),
        RunRecord(run_id="b", metrics={"score": 0.8}, params={"depth": "2"}),
        RunRecord(run_id="c", metrics={"score": 0.9}, params={"depth": "2"}),
    ]
    report = analyze(request(fixed))
    assert not report.parameter_findings
    assert any("No parameter varies" in warning for warning in report.warnings)

    varied = [
        RunRecord(run_id="a", metrics={"score": 0.7}, params={"depth": "2"}),
        RunRecord(run_id="b", metrics={"score": 0.8}, params={"depth": "3"}),
        RunRecord(run_id="c", metrics={"score": 0.9}, params={"depth": "3"}),
    ]
    report = analyze(request(varied))
    assert report.parameter_findings[0].confidence == "hypothesis"
    assert "not proof of causality" in report.parameter_findings[0].statement


def test_zero_baseline_does_not_invent_percentage() -> None:
    runs = [
        RunRecord(run_id="zero", metrics={"score": 0}),
        RunRecord(run_id="one", metrics={"score": 1}),
    ]
    report = analyze(request(runs, baseline_run_id="zero"))
    assert "undefined because the baseline is zero" in report.metric_findings[1].statement


def test_no_primary_metric_is_actionable() -> None:
    with pytest.raises(ValueError, match="No finished run"):
        analyze(request([RunRecord(run_id="a", metrics={"other": 1})]))
