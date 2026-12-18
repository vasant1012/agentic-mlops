# Agentic MLOps V2 — Trusted Experiment Copilot

A small, browser-based MLflow analysis application built around one rule:

> **Code decides. AI explains. Evidence proves.**

Phase 1 replaces model-generated ranking with deterministic Python. Every calculated ranking and metric finding is linked to run evidence; follow-up recommendations are explicitly hypotheses or validation steps. The default path uses no language model; optional local and remote providers can only explain the already-validated report, and unsupported numeric claims are rejected.

## What Phase 1 includes

- Deterministic best-run selection for maximize or minimize objectives
- Secondary-metric tie-breaking and multi-metric Pareto candidates
- Missing-metric, failed-run, small-sample, and parameter-variation warnings
- Baseline absolute and relative deltas
- Configurable MLflow tracking URI, experiment, run count, and status
- Explicit live-versus-snapshot modes (no silent cache override)
- One-page FastAPI interface with ranking, chart, evidence, recommendations, and JSON/Markdown exports
- Strict Pydantic input/output contracts
- Optional load-once Hugging Face and OpenAI-compatible narrative providers
- Golden tests plus a seeded local-MLflow integration test
- `pyproject.toml`, container, health check, lint/type/test workflow

## One-command demo

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv run agentic-mlops demo
```

The bundled five-run fixture must select `9fa5dc27108a4fb0be89497dfc8c6d5a`: both leading runs have accuracy `1.0`, and that run has the lower log loss (`0.0350375429843396`).

## Browser experience

```bash
uv lock
uv sync --extra dev
uv run agentic-mlops serve
```

Open <http://127.0.0.1:8000>. The initial screen uses the saved demo snapshot. Choose **Live MLflow**, enter a tracking URI, load accessible experiments, select metrics, and analyze.

The deterministic report appears as soon as analysis finishes. It includes:

- source badge (`snapshot` or `live`)
- best-run card and complete ranking
- primary-metric comparison chart
- Pareto flags
- parameter-pattern hypotheses
- warnings and evidence ledger
- JSON and Markdown downloads

## Other commands

Analyze any supported snapshot:

```bash
uv run agentic-mlops analyze snapshot.json \
  --metric accuracy --objective maximize \
  --secondary-metric log_loss --secondary-objective minimize \
  --format json
```

Legacy launchers can use:

```bash
uv run python ml_logs_pipeline.py demo
```

## Snapshot formats

Legacy format remains readable:

```json
{
  "run_0": {
    "run_id": "abc",
    "params": {"C": "1.0"},
    "metrics": {"accuracy": 0.92}
  }
}
```

V2 snapshots add metadata and a `runs` list. Live results are only saved when explicitly requested through `save_snapshot`; a saved file never silently replaces live data.

## Validated API

- `GET /health`
- `GET /api/experiments?tracking_uri=...`
- `POST /api/analyze` with an `AnalysisRequest`
- interactive API documentation at `/docs`

Example request:

```json
{
  "runs": [
    {"run_id": "a", "metrics": {"score": 0.8}},
    {"run_id": "b", "metrics": {"score": 0.9}}
  ],
  "primary_metric": {"name": "score", "objective": "maximize"}
}
```

The response is one validated JSON object, never a JSON string containing escaped JSON.

## Project structure

```text
src/agentic_mlops/
├── analysis.py       # deterministic ranking, deltas, Pareto, warnings
├── connector.py      # public MLflow APIs and snapshots
├── schemas.py        # validated contracts
├── service.py        # thin orchestration
├── providers.py      # optional narrative providers
├── validation.py     # rejects unsupported model numbers
├── reporting.py      # JSON and Markdown exports
├── web.py            # FastAPI application
├── cli.py            # demo, analyze, serve
├── templates/        # server-rendered single page
└── static/           # lightweight responsive styling
tests/
├── fixtures/current_sample.json
├── test_analysis.py
├── test_connector.py
├── test_validation.py
└── test_web.py
```

There is deliberately no agent framework or workflow graph in Phase 1. The workflow is short and deterministic; additional orchestration would add complexity without increasing trust.

## Test and quality gates

```bash
uv lock
uv sync --extra dev
uv run pytest
uv run ruff check .
uv run mypy src/agentic_mlops
```

The tests cover maximize, minimize, ties, missing metrics, failed runs, contradictory metrics, Pareto ranking, zero baselines, insufficient variation, JSON shape, unsupported model numbers, the browser/API smoke path, and a seeded local MLflow store.

## Container

```bash
docker build -t trusted-experiment-copilot .
docker run --rm -p 8000:8000 trusted-experiment-copilot
```

Configure remote services with environment variables; copy `.env.example` for local development. The application does not embed credentials.

The source package includes its demo fixture under `src/agentic_mlops/fixtures`,
so `agentic-mlops demo` also works when started outside the checkout after installation.
`uv lock --offline` could not resolve uncached FastAPI in this verification environment.
A clean lockfile installation and seeded MLflow integration test still need a connected
build environment; do not treat them as passing gates yet.

## Design boundaries

Phase 1 does **not** launch training, deploy or roll back models, implement multi-tenancy, run hyperparameter searches, or use multi-agent orchestration. Those actions need approvals, durable state, and a separate Phase 2 design.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/MIGRATION.md](docs/MIGRATION.md).

## Phase 1.1 stabilization (frozen scope)

This update preserves the Phase 1 architecture. The following narrow fixes were
made based on the seven Phase 1.1 exit criteria:

- All finished runs with the primary metric remain in ranking, even when a
  secondary metric is missing. Secondary values break primary ties, with missing
  values ordered last. Pareto status is `null` for incomparably incomplete runs.
- Ranking evidence includes the leading primary-tied runs, not just the winner.
- Invalid metrics (NaN/Infinity), duplicate run IDs, and invalid snapshot objects
  are rejected with readable errors.
- The installed package path matches the source layout and CLI entry point; the
  demo fixture is included in the package. The compatibility launcher remains.
- Secondary metric values are visible in the browser comparison table; the
  JSON/Markdown download data is safely embedded, and experiment selector
  options use DOM APIs instead of injecting untrusted HTML.
- Optional narrative claims cannot turn an ordinary metric value into a percentage
  without a corresponding computed relative-percent finding.

Use `PYTHONPATH=src python -m pytest` before installation, or `uv run pytest`
after installing the `dev` extra. See `PHASE_1_1_VERIFICATION.md` for the criterion
checklist, test evidence, and unverified environment-dependent checks.
