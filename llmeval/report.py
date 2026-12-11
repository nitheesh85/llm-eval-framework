"""Reports for humans (console), CI servers (JUnit XML) and regression tracking (JSON baseline)."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from .runner import SuiteReport


def to_dict(report: SuiteReport) -> dict:
    return {
        "suite": report.suite,
        "threshold": report.threshold,
        "pass_rate": report.pass_rate,
        "passed": report.passed,
        "cases": [
            {
                "id": r.id,
                "passed": r.passed,
                "consistency": r.consistency,
                "failures": r.failures,
                "outputs": [run.output for run in r.runs],
                "latency_ms": [round(run.latency_ms, 2) for run in r.runs],
            }
            for r in report.results
        ],
    }


def write_json(report: SuiteReport, path: str | Path) -> None:
    Path(path).write_text(json.dumps(to_dict(report), indent=2), encoding="utf-8")


def write_junit(report: SuiteReport, path: str | Path) -> None:
    """JUnit XML is understood by Jenkins, GitHub Actions summaries, GitLab and most CI tools."""
    failures = sum(not r.passed for r in report.results)
    total_time = sum(run.latency_ms for r in report.results for run in r.runs) / 1000
    suite = ET.Element(
        "testsuite", name=report.suite, tests=str(len(report.results)), failures=str(failures),
        time=f"{total_time:.3f}",
    )
    for r in report.results:
        case = ET.SubElement(
            suite, "testcase", classname=report.suite, name=r.id,
            time=f"{sum(run.latency_ms for run in r.runs) / 1000:.3f}",
        )
        if not r.passed:
            failure = ET.SubElement(case, "failure", message=r.failures[0] if r.failures else "failed")
            failure.text = "\n".join(r.failures)
    ET.ElementTree(suite).write(path, encoding="utf-8", xml_declaration=True)


def summary_text(report: SuiteReport) -> str:
    lines = [f"Suite '{report.suite}': {sum(r.passed for r in report.results)}/{len(report.results)} cases passed "
             f"({report.pass_rate:.0%}, threshold {report.threshold:.0%})"]
    for r in report.results:
        lines.append(f"  {'PASS' if r.passed else 'FAIL'}  {r.id}")
        lines.extend(f"        - {f}" for f in r.failures)
    return "\n".join(lines)


@dataclass
class Comparison:
    regressions: list[str]  # cases that passed in the baseline and fail now
    fixes: list[str]
    pass_rate_change: float

    @property
    def ok(self) -> bool:
        return not self.regressions


def compare_to_baseline(current: dict, baseline: dict) -> Comparison:
    before = {c["id"]: c["passed"] for c in baseline["cases"]}
    after = {c["id"]: c["passed"] for c in current["cases"]}
    return Comparison(
        regressions=sorted(i for i, ok in after.items() if not ok and before.get(i)),
        fixes=sorted(i for i, ok in after.items() if ok and before.get(i) is False),
        pass_rate_change=current["pass_rate"] - baseline["pass_rate"],
    )
