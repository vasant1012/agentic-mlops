"""Guardrails for optional model narratives."""

from __future__ import annotations

import math
import re
from typing import Any

from src.providers import NarrativeProvider
from src.schemas import AnalysisReport

_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?%?(?![\w.])")


class UnsupportedNumericClaim(ValueError):
    pass


def _numbers(value: Any) -> list[float]:
    found: list[float] = []
    if isinstance(value, bool):
        return found
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, str):
        for token in _NUMBER.findall(value):
            found.append(float(token.rstrip("%")))
    elif isinstance(value, dict):
        for item in value.values():
            found.extend(_numbers(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_numbers(item))
    return found


def validate_numeric_claims(text: str, report: AnalysisReport) -> None:
    """Reject narrative numbers absent from or not derived in the validated report."""
    # Enumerating arbitrary numbers from identifiers, timestamps or unrelated
    # metrics would let invented claims pass. Compare numeric literals with
    # the explicitly reported deterministic evidence instead.
    allowed = _numbers({
        "findings": [finding.statement for finding in [
            *report.metric_findings, *report.parameter_findings
        ]],
        "evidence": [entry.metric_values for entry in report.evidence],
        "ranked_metrics": [entry.metrics for entry in report.ranked_runs],
        "warnings": report.warnings,
    })
    # A decimal metric is not itself a percentage: only a calculated relative
    # delta in a finding can authorize a percentage token in the narrative.
    percent_allowed = [
        float(token[:-1])
        for finding in report.metric_findings
        for token in _NUMBER.findall(finding.statement)
        if token.endswith("%")
    ]
    unknown: list[str] = []
    for token in _NUMBER.findall(text):
        value = float(token.rstrip("%"))
        candidates = percent_allowed if token.endswith("%") else allowed
        if not any(math.isclose(value, item, rel_tol=1e-9, abs_tol=1e-12) for item in candidates):
            unknown.append(token)
    if unknown:
        raise UnsupportedNumericClaim(
            "Narrative contains unsupported numeric claim(s): " + ", ".join(unknown)
        )


def explain_safely(report: AnalysisReport, provider: NarrativeProvider) -> str:
    narrative = provider.explain(report)
    validate_numeric_claims(narrative, report)
    return narrative
