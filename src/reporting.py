"""JSON and Markdown exports."""

from __future__ import annotations

import json

from .schemas import AnalysisReport


def as_json(report: AnalysisReport) -> str:
    return json.dumps(report.model_dump(mode="json"), indent=2)


def as_markdown(report: AnalysisReport) -> str:
    lines = [
        "# Trusted Experiment Report",
        "",
        f"- Source: `{report.source}`",
        f"- Primary metric: `{report.primary_metric.name}` ({report.primary_metric.objective})",
        f"- Runs analyzed: {report.analyzed_run_count} of {report.run_count}",
        f"- Best run: `{report.best_run.run_id}`",
        "",
        "## Ranking",
        "",
        "| Rank | Run ID | Primary value | Pareto optimal |",
        "|---:|---|---:|:---:|",
    ]
    for run in report.ranked_runs:
        pareto_status = (
            "Not comparable"
            if run.is_pareto_optimal is None
            else ("Yes" if run.is_pareto_optimal else "No")
        )
        lines.append(
            f"| {run.rank} | `{run.run_id}` | {run.primary_value:.12g} | "
            f"{pareto_status} |"
        )
    lines.extend(["", "## Findings", ""])
    for finding in [*report.metric_findings, *report.parameter_findings]:
        lines.append(
            f"- **{finding.title}:** {finding.statement} "
            f"(Evidence: {', '.join(finding.evidence_ids)})"
        )
    lines.extend(["", "## Recommendations", ""])
    for recommendation in report.recommendations:
        lines.append(f"- {recommendation.action} — {recommendation.rationale}")
    if report.warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in report.warnings)
    return "\n".join(lines) + "\n"
