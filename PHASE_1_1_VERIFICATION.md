# Agentic MLOps — Phase 1.1 stabilization verification

Date: 2026-12-16. Frozen scope: reliability, usability, experiment decision-making. No new orchestration, services, training/deployment automation, or agent frameworks were added.

## Outcome

- Automated checks in this environment: **24 passed, 1 skipped** (`PYTHONPATH=src python3 -m pytest -q`).
- Python syntax compile: **passed** (`PYTHONPATH=src python3 -m compileall -q src tests`).
- Deterministic demo and backward-compatible launcher: **passed** from the source tree. Preferred run: `9fa5dc27108a4fb0be89497dfc8c6d5a` (accuracy = 1.0; log_loss = 0.0350375429843396).
- JSON reports parse as one object. Browser snapshot form returns HTTP 200 and includes rankings, secondary metric values, evidence, and export data. Error UI returns HTTP 422 and describes missing snapshot paths.
- The MLflow seeded-store integration test is **skipped**, because MLflow is not installed here. Actual live server access is **not verified**.
- An offline `uv lock` attempt could not resolve uncached FastAPI. A lockfile, clean install, wheel build, container build, actual local LLM output and Ruff/mypy checks are **not verified** here. The package metadata and folder layout were reconciled; installation still requires confirmation in a connected build environment.

## Seven frozen Phase 1.1 exit criteria

| Criterion | Result | Evidence / limitation |
|---|---|---|
| 1. Experiment rankings are mathematically correct | **Passed on fixtures and edge cases** | Original golden sample; maximize/minimize, exact ties, secondary metrics, Pareto candidates, and regression for higher-primary run lacking secondary metric. Missing secondary metric no longer removes the leading run. |
| 2. AI explanations agree with computed metrics | **Partially verified** | Deterministic findings and numeric guard are tested, including unsupported percentages. Optional live LLM output and semantic non-numeric claims were not evaluated; the guard is numeric, not a full fact checker. |
| 3. Missing or incomplete MLflow data is handled | **Passed locally; live unverified** | Exclusions and warnings for failed/missing metric runs; malformed/empty snapshots, duplicate run IDs, and non-finite metric values rejected. Seeded real MLflow connector test unavailable. |
| 4. Users can compare experiments through the interface | **Passed for snapshot workflow** | Form/API smoke, winning run, secondary metric columns, JSON/Markdown export serialization, error display, source badge. Live experiment picker requires a reachable MLflow server to validate. |
| 5. Critical automated tests pass | **Passed with one skip** | 24 passed; 1 MLflow integration skipped. |
| 6. Existing functionality remains unchanged | **Passed for tested workflows** | Existing tests still pass: CLI demo, snapshot conversion, API, browser, ranking and validation. Package import paths intentionally standardized. Full installed/container experience not verified. |
| 7. Setup and execution instructions are reproducible | **Partially verified** | Source-tree CLI/test steps verified. Wheel/lockfile clean environment and Docker setup await network/package-index access. |

## Focused changes

1. Corrected a decision error where the existence of *any* fully comparable run caused higher-primary runs lacking a secondary metric to be dropped. Now primary-ranked eligible runs remain visible, with secondary metrics used for tie-breaking; incomplete multi-metric Pareto status is `null`, not falsely positive or negative.
2. Attached all primary-tied run IDs/metric values to best-run evidence. Added secondary metric values to the results table for direct trade-off review.
3. Tightened inputs: finite metrics only, unique run IDs, nonempty and well-structured snapshot, clear form errors. Browser mode toggling now hides inactive controls and option creation avoids injecting untrusted HTML.
4. Corrected CLI/package layout (`src/agentic_mlops`) and module imports to match `pyproject.toml` and Docker entry points. Bundled the demo fixture inside the package for invocation outside repository root. Kept `ml_logs_pipeline.py` as compatibility launcher.
5. Escaped JSON/Markdown embeds in the template and restricted narrative percentage claims to computed percentage findings. Added 11 targeted regression tests.
6. Updated README and architecture notes while retaining the approved single FastAPI application, MLflow connector, deterministic analyzer, and optional narrative provider design.

## Remaining verification commands (connected development environment)

```bash
uv lock
uv sync --extra dev
uv run pytest -q
uv run ruff check .
uv run mypy src/agentic_mlops
uv run agentic-mlops demo --format json
uv run agentic-mlops serve
# Verify the live experiment selector and analysis against a reachable MLflow tracking store.
# After verifying and committing uv.lock, repeat installation from the locked environment.
```

Do not treat the skipped integration, unavailable clean install, or unevaluated live-model narratives as confirmed. Phase 1.2 is not started.
