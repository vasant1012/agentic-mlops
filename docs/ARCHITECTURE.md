# Phase 1 architecture

```text
Browser / JSON client
        |
      FastAPI
        |
 thin service layer
   /            \
MLflow/snapshot  deterministic analyzer
                       |
              validated AnalysisReport
                  /            \
             web/export   optional narrative provider
                                |
                       numeric-claim validator
```

## Decisions

1. **The analyzer owns truth.** Ranking, ties, deltas, Pareto status, exclusions, and warnings are deterministic.
2. **The language model is optional.** It receives a validated report, not raw runs. It cannot change the winner. Unknown numeric claims are rejected.
3. **The source is visible.** Live and snapshot flows are explicit and labelled.
4. **One deployable unit.** FastAPI serves both the interface and API; there is no separate frontend build.
5. **Small modules, stable contracts.** Pydantic models isolate MLflow, presentation, and optional provider changes.
6. **No graph yet.** Phase 1 has no durable or approval-paused workflow that would justify LangGraph.

## Failure behavior

- Unreachable MLflow: actionable connection error
- Unknown experiment: actionable retrieval error
- No eligible primary metric: validation error naming the metric
- Missing/failed runs: exclusion warning and counts
- Invalid snapshot: schema error
- Unsupported model number: narrative rejected, deterministic report remains valid

## Phase 1.1 invariants

- Every FINISHED run with a valid primary metric stays in the ranked comparison.
- A secondary metric orders only runs tied on the primary metric. Missing
  secondary metrics never disqualify an otherwise leading primary run.
- Pareto classification is unavailable (`null`) if required comparison metrics
  are missing.
- No second frontend service, agent graph, retraining workflow, or deployment
  automation is introduced in this release.
