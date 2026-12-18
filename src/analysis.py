"""Deterministic experiment analysis. No language model chooses or calculates winners."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from statistics import mean

from src.schemas import (
    AnalysisReport,
    AnalysisRequest,
    Evidence,
    Finding,
    MetricSpec,
    Objective,
    RankedRun,
    Recommendation,
    RunRecord,
)


def _sort_value(value: float, objective: Objective) -> float:
    return -value if objective == Objective.MAXIMIZE else value


def _ordered_runs(runs: list[RunRecord], metrics: list[MetricSpec]) -> list[RunRecord]:
    """Primary score always leads; missing tie-breakers sort last within a tie."""

    def key(run: RunRecord) -> tuple[float | str, ...]:
        parts: list[float | str] = []
        for metric in metrics:
            value = run.metrics.get(metric.name)
            parts.extend(
                (
                    0.0 if value is not None else 1.0,
                    _sort_value(value, metric.objective) if value is not None else 0.0,
                )
            )
        return (*parts, run.run_id)

    return sorted(runs, key=key)


def _is_better(left: float, right: float, objective: Objective) -> bool:
    return left > right if objective == Objective.MAXIMIZE else left < right


def _is_pareto(run: RunRecord, candidates: list[RunRecord], metrics: list[MetricSpec]) -> bool:
    for other in candidates:
        if other.run_id == run.run_id:
            continue
        no_worse = all(
            other.metrics[m.name] >= run.metrics[m.name]
            if m.objective == Objective.MAXIMIZE
            else other.metrics[m.name] <= run.metrics[m.name]
            for m in metrics
        )
        strictly_better = any(
            _is_better(other.metrics[m.name], run.metrics[m.name], m.objective) for m in metrics
        )
        if no_worse and strictly_better:
            return False
    return True


def _percent_delta(best: float, baseline: float) -> float | None:
    if baseline == 0:
        return None
    return (best - baseline) / abs(baseline) * 100


def _metric_evidence(run: RunRecord, metrics: list[MetricSpec]) -> dict[str, dict[str, float]]:
    return {run.run_id: {m.name: run.metrics[m.name] for m in metrics if m.name in run.metrics}}


def analyze(request: AnalysisRequest) -> AnalysisReport:
    """Rank runs and create a fully validated, evidence-linked report."""
    specs = [request.primary_metric, *request.secondary_metrics]
    primary = request.primary_metric
    finished = [run for run in request.runs if run.status.upper() == "FINISHED"]
    eligible = [run for run in finished if primary.name in run.metrics]
    if not eligible:
        raise ValueError(f"No finished run contains primary metric '{primary.name}'")

    fully_comparable = [run for run in eligible if all(m.name in run.metrics for m in specs)]
    # A secondary metric must never disqualify a better primary-metric run.
    ordered = _ordered_runs(eligible, specs)
    pareto_metrics = specs if request.secondary_metrics else [primary]

    ranked_runs = [
        RankedRun(
            rank=index,
            run_id=run.run_id,
            primary_value=run.metrics[primary.name],
            metrics=run.metrics,
            params=run.params,
            is_pareto_optimal=(
                _is_pareto(run, fully_comparable, pareto_metrics)
                if run in fully_comparable
                else None
            ),
        )
        for index, run in enumerate(ordered, start=1)
    ]
    best = ranked_runs[0]
    best_record = ordered[0]

    evidence: list[Evidence] = []
    metric_findings: list[Finding] = []
    parameter_findings: list[Finding] = []
    warnings: list[str] = []
    recommendations: list[Recommendation] = []

    primary_ties = [r for r in ordered if r.metrics[primary.name] == best.primary_value]
    ev_best = Evidence(
        evidence_id="E1",
        run_ids=[r.run_id for r in primary_ties],
        metric_values={
            run_id: values
            for run in primary_ties
            for run_id, values in _metric_evidence(run, specs).items()
        },
        description="Primary ties and available secondary metrics used for ranking.",
    )
    evidence.append(ev_best)
    tie_text = ""
    if len(primary_ties) > 1 and request.secondary_metrics:
        tie_text = (
            f" A tie on {primary.name} was ordered using configured secondary metrics "
            "where available (missing values last)."
        )
    metric_findings.append(
        Finding(
            title="Best run",
            statement=(
                f"Run {best.run_id} ranks first with {primary.name}={best.primary_value:.12g}."
                f"{tie_text}"
            ),
            evidence_ids=["E1"],
        )
    )

    if request.baseline_run_id:
        baseline = next((r for r in eligible if r.run_id == request.baseline_run_id), None)
        if baseline is None:
            warnings.append("The selected baseline was not eligible for comparison.")
        else:
            best_value = best_record.metrics[primary.name]
            baseline_value = baseline.metrics[primary.name]
            absolute = best_value - baseline_value
            percent = _percent_delta(best_value, baseline_value)
            ev = Evidence(
                evidence_id="E2",
                run_ids=[best.run_id, baseline.run_id],
                metric_values={
                    best.run_id: {primary.name: best_value},
                    baseline.run_id: {primary.name: baseline_value},
                },
                description="Primary metric values for best-run versus baseline comparison.",
            )
            evidence.append(ev)
            pct_text = (
                "undefined because the baseline is zero" if percent is None else f"{percent:.4g}%"
            )
            metric_findings.append(
                Finding(
                    title="Baseline delta",
                    statement=(
                        f"Compared with baseline {baseline.run_id}, the absolute {primary.name} "
                        f"delta is {absolute:.12g}; the relative delta is {pct_text}."
                    ),
                    evidence_ids=["E2"],
                )
            )

    if len(primary_ties) > 1:
        warnings.append(
            f"{len(primary_ties)} runs tie on the primary metric; secondary metrics and run ID "
            "provide deterministic ordering."
        )
    if len(eligible) < 3:
        warnings.append("Fewer than three eligible runs; parameter-pattern evidence is weak.")
    excluded = len(request.runs) - len(eligible)
    if excluded:
        warnings.append(
            f"Excluded {excluded} run(s) because they were not FINISHED or lacked '{primary.name}'."
        )
    missing_secondary = len(eligible) - len(fully_comparable)
    if request.secondary_metrics and missing_secondary:
        warnings.append(
            f"{missing_secondary} eligible run(s) lacked at least one secondary metric; "
            "all primary-eligible runs remain ranked; Pareto status requires complete metrics."
        )

    parameter_values: dict[str, set[str]] = defaultdict(set)
    for run in eligible:
        for name, value in run.params.items():
            parameter_values[name].add(value)
    varying = sorted(name for name, values in parameter_values.items() if len(values) > 1)
    if not varying:
        warnings.append(
            "No parameter varies across eligible runs; parameter effects cannot be assessed."
        )
    else:
        next_evidence_number = len(evidence) + 1
        for parameter in varying:
            groups: dict[str, list[float]] = defaultdict(list)
            group_runs: dict[str, list[str]] = defaultdict(list)
            for run in eligible:
                if parameter in run.params:
                    groups[run.params[parameter]].append(run.metrics[primary.name])
                    group_runs[run.params[parameter]].append(run.run_id)
            if len(groups) < 2:
                continue
            group_means = {value: mean(values) for value, values in groups.items()}
            preferred_value = (
                max(group_means, key=group_means.get)
                if primary.objective == Objective.MAXIMIZE
                else min(group_means, key=group_means.get)
            )
            ev_id = f"E{next_evidence_number}"
            next_evidence_number += 1
            run_ids = [run_id for ids in group_runs.values() for run_id in ids]
            evidence.append(
                Evidence(
                    evidence_id=ev_id,
                    run_ids=run_ids,
                    metric_values={
                        value: {f"mean_{primary.name}": avg} for value, avg in group_means.items()
                    },
                    description=f"Observed group means for parameter '{parameter}'.",
                )
            )
            parameter_findings.append(
                Finding(
                    title=f"Observed pattern for {parameter}",
                    statement=(
                        f"In this dataset, {parameter}={preferred_value} has the best observed mean "  # noqa: E501
                        f"{primary.name} ({group_means[preferred_value]:.12g}). This is correlation, "  # noqa: E501
                        "not proof of causality."
                    ),
                    evidence_ids=[ev_id],
                    confidence="hypothesis",
                )
            )
            recommendations.append(
                Recommendation(
                    action=f"Validate {parameter} around {preferred_value} in a controlled follow-up run.",  # noqa: E501
                    rationale="The observed group mean is promising, but other parameters may confound it.",  # noqa: E501
                    evidence_ids=[ev_id],
                )
            )

    if not recommendations:
        recommendations.append(
            Recommendation(
                action="Run a controlled experiment that changes one parameter at a time.",
                rationale="The available runs do not isolate a parameter effect.",
            )
        )
    recommendations.append(
        Recommendation(
            action=f"Reproduce run {best.run_id} before promotion.",
            rationale="A repeat run tests whether the leading result is stable.",
            evidence_ids=["E1"],
            kind="validation",
        )
    )

    return AnalysisReport(
        generated_at=datetime.now(UTC),
        source=request.source,
        primary_metric=primary,
        secondary_metrics=request.secondary_metrics,
        run_count=len(request.runs),
        analyzed_run_count=len(ranked_runs),
        best_run=best,
        ranked_runs=ranked_runs,
        metric_findings=metric_findings,
        parameter_findings=parameter_findings,
        recommendations=recommendations,
        warnings=warnings,
        evidence=evidence,
    )
