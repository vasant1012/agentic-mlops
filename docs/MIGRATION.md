# Migration from the prototype

## Dependency and runtime change

Phase 1 targets Python 3.12+ and MLflow 3.x. Back up a file- or database-backed MLflow store before allowing a newer MLflow server to perform schema upgrades. Test migration on a copy first; server and client credentials remain deployment-specific.

## Code change

| Prototype | Phase 1 |
|---|---|
| hard-coded `iris_demo` | selected experiment ID |
| private `_experiment_id` | public `experiment_id` and `MlflowClient` APIs |
| silent root JSON cache | explicit snapshot/live mode |
| model ranks raw runs | deterministic analyzer ranks validated runs |
| duplicate ReAct/direct agents | optional provider interface |
| prompted JSON string | Pydantic `AnalysisReport` object |
| model loaded per run | local provider lazy-loads once per process |
| terminal-only | one-page web UI plus CLI/API |

## Safe rollout

1. Copy the old project and MLflow backend.
2. Run `uv sync --extra dev` and `uv run pytest`.
3. Run the bundled demo and confirm the expected winner.
4. Point the application at a copied MLflow 3.x environment.
5. Compare a known experiment manually.
6. Only then connect to the primary server.
