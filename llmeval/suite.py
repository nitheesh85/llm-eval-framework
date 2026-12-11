"""Load and validate YAML test suites, so typos fail loudly instead of silently skipping a check."""
from __future__ import annotations

from pathlib import Path

import yaml

from .checks import CHECKS

CASE_KEYS = {"id", "prompt", "context", "runs", "consistency", "max_latency_ms", "checks"}


class SuiteError(ValueError):
    pass


def validate_suite(suite: dict) -> dict:
    if not isinstance(suite, dict) or not isinstance(suite.get("cases"), list) or not suite["cases"]:
        raise SuiteError("suite must be a mapping with a non-empty 'cases' list")
    suite.setdefault("name", "suite")
    threshold = suite.setdefault("pass_threshold", 1.0)
    if not 0 <= float(threshold) <= 1:
        raise SuiteError("pass_threshold must be between 0 and 1")

    seen: set[str] = set()
    for n, case in enumerate(suite["cases"], 1):
        where = f"case #{n}"
        if not isinstance(case, dict):
            raise SuiteError(f"{where} must be a mapping")
        for key in ("id", "prompt"):
            if not isinstance(case.get(key), str) or not case[key].strip():
                raise SuiteError(f"{where} needs a non-empty '{key}'")
        where = f"case {case['id']!r}"
        if case["id"] in seen:
            raise SuiteError(f"duplicate case id {case['id']!r}")
        seen.add(case["id"])
        unknown = set(case) - CASE_KEYS
        if unknown:
            raise SuiteError(f"{where} has unknown keys {sorted(unknown)}")
        if int(case.get("runs", 1)) < 1:
            raise SuiteError(f"{where}: runs must be at least 1")
        if "consistency" in case:
            if not 0 <= float(case["consistency"]) <= 1:
                raise SuiteError(f"{where}: consistency must be between 0 and 1")
            if int(case.get("runs", 1)) < 2:
                raise SuiteError(f"{where}: consistency needs runs >= 2")
        for check in case.get("checks", []):
            if not isinstance(check, dict) or len(check) != 1:
                raise SuiteError(f"{where}: each check must be a single 'name: params' entry")
            name = next(iter(check))
            if name not in CHECKS:
                raise SuiteError(f"{where}: unknown check {name!r}. Available: {sorted(CHECKS)}")
    return suite


def load_suite(path: str | Path) -> dict:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SuiteError(f"invalid YAML: {exc}") from exc
    return validate_suite(data)
