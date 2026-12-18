from __future__ import annotations

import pytest

from agentic_mlops.analysis import analyze
from agentic_mlops.schemas import AnalysisRequest, MetricSpec, Objective, RunRecord
from agentic_mlops.validation import UnsupportedNumericClaim, explain_safely


class Provider:
    def __init__(self, text: str) -> None:
        self.text = text

    def explain(self, report: object) -> str:
        return self.text


def report():
    return analyze(
        AnalysisRequest(
            runs=[RunRecord(run_id="best", metrics={"score": 0.9})],
            primary_metric=MetricSpec(name="score", objective=Objective.MAXIMIZE),
        )
    )


def test_known_number_is_allowed() -> None:
    assert "0.9" in explain_safely(report(), Provider("The score is 0.9."))


def test_unknown_number_is_rejected() -> None:
    with pytest.raises(UnsupportedNumericClaim, match="42"):
        explain_safely(report(), Provider("The score improved by 42%."))
