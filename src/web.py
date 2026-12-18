"""FastAPI web experience and validated JSON API."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.analysis import analyze
from src.connector import MLflowConnectionError, MLflowConnector
from src.reporting import as_markdown
from src.schemas import AnalysisRequest, Objective
from src.service import analyze_live, analyze_snapshot

PACKAGE_DIR = Path(__file__).parent
DEMO_SNAPSHOT = PACKAGE_DIR / "fixtures" / "current_sample.json"

app = FastAPI(
    title="Trusted Experiment Copilot",
    version="2.0.0",
    description="Deterministic MLflow ranking with evidence-backed explanations.",
)
app.mount("/static", StaticFiles(directory=PACKAGE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=PACKAGE_DIR / "templates")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": app.version}


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"report": None, "error": None, "demo_snapshot": str(DEMO_SNAPSHOT)},
    )


@app.get("/api/experiments")
def experiments(tracking_uri: str | None = None) -> list[dict[str, str]]:
    try:
        return MLflowConnector(tracking_uri or None).list_experiments()
    except MLflowConnectionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/analyze")
def analyze_api(payload: AnalysisRequest) -> JSONResponse:
    try:
        report = analyze(payload)
        return JSONResponse(report.model_dump(mode="json"))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/analyze", response_class=HTMLResponse)
def analyze_form(
    request: Request,
    source_mode: Annotated[str, Form()],
    primary_metric: Annotated[str, Form()],
    objective: Annotated[Objective, Form()],
    tracking_uri: Annotated[str, Form()] = "",
    experiment_id: Annotated[str, Form()] = "",
    snapshot_path: Annotated[str, Form()] = str(DEMO_SNAPSHOT),
    secondary_metric: Annotated[str, Form()] = "",
    secondary_objective: Annotated[Objective, Form()] = Objective.MINIMIZE,
    baseline_run_id: Annotated[str, Form()] = "",
    max_results: Annotated[int, Form(ge=1, le=5000)] = 100,
) -> HTMLResponse:
    values = {
        "source_mode": source_mode,
        "primary_metric": primary_metric,
        "objective": objective,
        "tracking_uri": tracking_uri,
        "experiment_id": experiment_id,
        "snapshot_path": snapshot_path,
        "secondary_metric": secondary_metric,
        "secondary_objective": secondary_objective,
        "baseline_run_id": baseline_run_id,
        "max_results": max_results,
    }
    try:
        if source_mode == "live":
            if not experiment_id:
                raise ValueError("Choose or enter an MLflow experiment ID")
            report = analyze_live(
                tracking_uri or None,
                experiment_id,
                primary_metric,
                objective,
                secondary_metric=secondary_metric or None,
                secondary_objective=secondary_objective,
                baseline_run_id=baseline_run_id or None,
                max_results=max_results,
                statuses={"FINISHED"},
            )
        elif source_mode == "snapshot":
            report = analyze_snapshot(
                snapshot_path,
                primary_metric,
                objective,
                secondary_metric=secondary_metric or None,
                secondary_objective=secondary_objective,
                baseline_run_id=baseline_run_id or None,
            )
        else:
            raise ValueError("Source mode must be 'live' or 'snapshot'")
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "report": report,
                "report_json": report.model_dump_json(indent=2),
                "report_markdown": as_markdown(report),
                "error": None,
                "values": values,
                "demo_snapshot": str(DEMO_SNAPSHOT),
            },
        )
    except (ValueError, MLflowConnectionError, OSError) as exc:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            status_code=422,
            context={
                "report": None,
                "error": str(exc),
                "values": values,
                "demo_snapshot": str(DEMO_SNAPSHOT),
            },
        )
