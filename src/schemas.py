"""Validated contracts for the Trusted Experiment Copilot."""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Objective(StrEnum):
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class RunStatus(StrEnum):
    FINISHED = "FINISHED"
    FAILED = "FAILED"
    RUNNING = "RUNNING"
    SCHEDULED = "SCHEDULED"
    KILLED = "KILLED"


class RunRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    run_id: str = Field(min_length=1)
    experiment_id: str | None = None
    status: str = "FINISHED"
    start_time: datetime | None = None
    end_time: datetime | None = None
    params: dict[str, str] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    tags: dict[str, str] = Field(default_factory=dict)
    dataset_inputs: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("metrics")
    @classmethod
    def metrics_must_be_finite(cls, values: dict[str, float]) -> dict[str, float]:
        if any(not math.isfinite(value) for value in values.values()):
            raise ValueError("Metrics must be finite numbers")
        return values


class MetricSpec(BaseModel):
    name: str = Field(min_length=1)
    objective: Objective


class AnalysisRequest(BaseModel):
    runs: list[RunRecord] = Field(min_length=1)
    primary_metric: MetricSpec
    secondary_metrics: list[MetricSpec] = Field(default_factory=list)
    baseline_run_id: str | None = None
    source: str = "snapshot"

    @model_validator(mode="after")
    def run_ids_are_unique(self) -> AnalysisRequest:
        ids = [r.run_id for r in self.runs]
        if len(ids) != len(set(ids)):
            raise ValueError("Run IDs must be unique")
        return self

    @model_validator(mode="after")
    def metrics_are_unique(self) -> AnalysisRequest:
        names = [self.primary_metric.name, *(m.name for m in self.secondary_metrics)]
        if len(names) != len(set(names)):
            raise ValueError("Metric names must be unique")
        return self


class RankedRun(BaseModel):
    rank: int = Field(ge=1)
    run_id: str
    primary_value: float
    metrics: dict[str, float]
    params: dict[str, str]
    is_pareto_optimal: bool | None = None


class Evidence(BaseModel):
    evidence_id: str
    run_ids: list[str] = Field(min_length=1)
    metric_values: dict[str, dict[str, float]] = Field(default_factory=dict)
    description: str


class Finding(BaseModel):
    title: str
    statement: str
    evidence_ids: list[str] = Field(min_length=1)
    confidence: str = "deterministic"


class Recommendation(BaseModel):
    action: str
    rationale: str
    evidence_ids: list[str] = Field(default_factory=list)
    kind: str = "hypothesis"


class AnalysisReport(BaseModel):
    report_version: str = "2.0"
    generated_at: datetime
    source: str
    primary_metric: MetricSpec
    secondary_metrics: list[MetricSpec]
    run_count: int = Field(ge=1)
    analyzed_run_count: int = Field(ge=1)
    best_run: RankedRun
    ranked_runs: list[RankedRun] = Field(min_length=1)
    metric_findings: list[Finding]
    parameter_findings: list[Finding]
    recommendations: list[Recommendation]
    warnings: list[str]
    evidence: list[Evidence]
