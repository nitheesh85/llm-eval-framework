"""Run a suite against a provider and collect results."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from itertools import combinations
from statistics import mean

from .checks import CheckResult, run_check, similarity
from .providers import Provider


@dataclass
class RunRecord:
    output: str
    latency_ms: float
    checks: list[CheckResult]


@dataclass
class CaseResult:
    id: str
    passed: bool
    runs: list[RunRecord]
    consistency: float | None = None
    failures: list[str] = field(default_factory=list)


@dataclass
class SuiteReport:
    suite: str
    threshold: float
    results: list[CaseResult]

    @property
    def pass_rate(self) -> float:
        return sum(r.passed for r in self.results) / len(self.results)

    @property
    def passed(self) -> bool:
        return self.pass_rate >= self.threshold


def run_case(case: dict, provider: Provider) -> CaseResult:
    records: list[RunRecord] = []
    failures: list[str] = []
    for run_no in range(1, int(case.get("runs", 1)) + 1):
        start = time.perf_counter()
        try:
            output = provider.complete(case["prompt"], case_id=case["id"])
        except Exception as exc:  # a provider crash is a test failure, not a framework crash
            records.append(RunRecord("", 0.0, []))
            failures.append(f"run {run_no}: provider error {exc.__class__.__name__}: {exc}")
            continue
        latency = (time.perf_counter() - start) * 1000

        results = []
        for check in case.get("checks", []):
            (name, params), = check.items()
            result = run_check(name, params, output, case)
            results.append(result)
            if not result.passed:
                failures.append(f"run {run_no}: {name} failed ({result.detail})")
        limit = case.get("max_latency_ms")
        if limit is not None and latency > float(limit):
            failures.append(f"run {run_no}: latency {latency:.0f} ms over limit {limit} ms")
        records.append(RunRecord(output, latency, results))

    consistency = None
    outputs = [r.output for r in records if r.output]
    if len(outputs) >= 2:
        consistency = mean(similarity(a, b) for a, b in combinations(outputs, 2))
    needed = case.get("consistency")
    if needed is not None and (consistency is None or consistency < float(needed)):
        shown = "n/a" if consistency is None else f"{consistency:.2f}"
        failures.append(f"consistency {shown} below {needed}")

    return CaseResult(case["id"], not failures, records, consistency, failures)


def run_suite(suite: dict, provider: Provider) -> SuiteReport:
    results = [run_case(case, provider) for case in suite["cases"]]
    return SuiteReport(suite["name"], float(suite["pass_threshold"]), results)
