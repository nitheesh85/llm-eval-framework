"""Command line entry point.

Exit codes: 0 all good, 1 pass rate below threshold, 2 regression against baseline, 3 bad usage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .providers import build_provider
from .report import compare_to_baseline, summary_text, to_dict, write_json, write_junit
from .runner import run_suite
from .suite import SuiteError, load_suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llmeval", description="Regression tests for LLM behaviour")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a suite")
    run.add_argument("suite", help="path to a YAML suite")
    run.add_argument("--provider", required=True, help="anthropic | replay:FILE.json | callable:module:function")
    run.add_argument("--system-prompt", help="file holding the system prompt under test (anthropic provider)")
    run.add_argument("--threshold", type=float, help="override the suite's pass_threshold")
    run.add_argument("--report", help="write a JSON report here")
    run.add_argument("--junit", help="write JUnit XML here")
    run.add_argument("--baseline", help="JSON report from a known-good run; fail if a passing case now fails")
    args = parser.parse_args(argv)

    try:
        suite = load_suite(args.suite)
        if args.threshold is not None:
            suite["pass_threshold"] = args.threshold
        system = Path(args.system_prompt).read_text(encoding="utf-8") if args.system_prompt else None
        provider = build_provider(args.provider, system)
    except (SuiteError, OSError, ValueError, RuntimeError, ImportError, AttributeError) as exc:
        print(f"error: {exc}")
        return 3

    report = run_suite(suite, provider)
    print(summary_text(report))
    if args.report:
        write_json(report, args.report)
    if args.junit:
        write_junit(report, args.junit)

    if not report.passed:
        return 1
    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        comparison = compare_to_baseline(to_dict(report), baseline)
        if not comparison.ok:
            print(f"REGRESSION against baseline: {', '.join(comparison.regressions)}")
            return 2
    return 0
