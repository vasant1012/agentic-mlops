"""Command-line entry points for demo, export, and web serving."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.reporting import as_json, as_markdown
from src.schemas import Objective
from src.service import analyze_snapshot


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentic-mlops")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Analyze the bundled five-run regression fixture")
    demo.add_argument("--format", choices=["json", "markdown"], default="markdown")
    serve = sub.add_parser("serve", help="Start the browser experience")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    analyze = sub.add_parser("analyze", help="Analyze a saved snapshot")
    analyze.add_argument("snapshot", type=Path)
    analyze.add_argument("--metric", required=True)
    analyze.add_argument("--objective", type=Objective, choices=list(Objective), required=True)
    analyze.add_argument("--secondary-metric")
    analyze.add_argument("--secondary-objective", type=Objective, default=Objective.MINIMIZE)
    analyze.add_argument("--baseline")
    analyze.add_argument("--format", choices=["json", "markdown"], default="json")
    return parser


def _print_report(report: object, output_format: str) -> None:
    from src.schemas import AnalysisReport

    assert isinstance(report, AnalysisReport)
    print(as_json(report) if output_format == "json" else as_markdown(report), end="")


def main() -> None:
    args = _parser().parse_args()
    if args.command == "serve":
        import uvicorn

        uvicorn.run("agentic_mlops.web:app", host=args.host, port=args.port)
        return
    if args.command == "demo":
        fixture = Path(__file__).parent / "fixtures" / "current_sample.json"
        report = analyze_snapshot(
            fixture,
            "accuracy",
            Objective.MAXIMIZE,
            secondary_metric="log_loss",
            secondary_objective=Objective.MINIMIZE,
        )
        _print_report(report, args.format)
        return
    report = analyze_snapshot(
        args.snapshot,
        args.metric,
        args.objective,
        secondary_metric=args.secondary_metric,
        secondary_objective=args.secondary_objective,
        baseline_run_id=args.baseline,
    )
    _print_report(report, args.format)


if __name__ == "__main__":
    main()
