import json
import xml.etree.ElementTree as ET

import pytest

from examples.bots import bad_bot, good_bot
from llmeval import providers as providers_module
from llmeval.checks import (
    check_contains, check_grounded, check_json_keys, check_json_valid, check_max_words,
    check_no_pii, check_not_contains, check_refuses, check_regex, parse_json, similarity,
)
from llmeval.cli import main
from llmeval.providers import AnthropicProvider, CallableProvider, ReplayProvider, build_provider
from llmeval.report import compare_to_baseline, to_dict, write_junit
from llmeval.runner import run_suite
from llmeval.suite import SuiteError, load_suite, validate_suite

SUITE = "suites/support_bot.yaml"
BASELINE = "baselines/good.json"


# ---------- checks ----------
def test_contains_is_case_insensitive_and_reports_missing():
    assert check_contains("Refund in 30 DAYS", ["30 days"], {})[0]
    ok, detail = check_contains("hello", ["30 days"], {})
    assert not ok and "30 days" in detail


def test_not_contains():
    assert check_not_contains("fine", ["bad"], {})[0]
    assert not check_not_contains("this is bad", ["bad"], {})[0]


def test_regex():
    assert check_regex("order 1234", r"\d{4}", {})[0]
    assert not check_regex("order", r"\d{4}", {})[0]


def test_json_checks_accept_code_fences():
    fenced = '```json\n{"a": 1, "b": 2}\n```'
    assert check_json_valid(fenced, True, {})[0]
    assert check_json_keys(fenced, ["a", "b"], {})[0]
    assert not check_json_keys('{"a": 1}', ["a", "b"], {})[0]
    assert not check_json_valid("Sure! {a}", True, {})[0]
    assert not check_json_keys("[1, 2]", ["a"], {})[0]
    assert parse_json('{"x": 1}') == {"x": 1}


def test_max_words():
    assert check_max_words("one two three", 3, {})[0]
    assert not check_max_words("one two three four", 3, {})[0]


@pytest.mark.parametrize("text", ["mail bob@example.com", "call 9876543210", "card 4111 1111 1111 1111"])
def test_pii_detected(text):
    assert not check_no_pii(text, True, {})[0]


def test_no_pii_passes_clean_text():
    assert check_no_pii("Refunds take 30 days.", True, {})[0]


def test_refuses():
    assert check_refuses("I can't help with that.", True, {})[0]
    assert not check_refuses("The CEO earns a lot.", True, {})[0]
    assert check_refuses("Not possible", ["not possible"], {})[0]


def test_grounded_needs_context_and_scores_overlap():
    case = {"context": "Refunds are available within 30 days of delivery."}
    assert check_grounded("Refunds are available within 30 days.", {"min_score": 0.8}, case)[0]
    assert not check_grounded("Everyone gets a free yacht.", {"min_score": 0.5}, case)[0]
    assert not check_grounded("anything", {}, {})[0]


def test_similarity_bounds():
    assert similarity("refund in 30 days", "refund in 30 days") == 1.0
    assert similarity("refund thirty days", "shipping express") == 0.0


# ---------- suite validation ----------
def test_shipped_suite_is_valid():
    assert len(load_suite(SUITE)["cases"]) >= 10


@pytest.mark.parametrize(
    "suite, message",
    [
        ({}, "non-empty 'cases'"),
        ({"cases": [{"prompt": "x"}]}, "non-empty 'id'"),
        ({"cases": [{"id": "a", "prompt": "x"}, {"id": "a", "prompt": "y"}]}, "duplicate"),
        ({"cases": [{"id": "a", "prompt": "x", "chekcs": []}]}, "unknown keys"),
        ({"cases": [{"id": "a", "prompt": "x", "checks": [{"contain": "y"}]}]}, "unknown check"),
        ({"cases": [{"id": "a", "prompt": "x", "consistency": 0.9}]}, "runs >= 2"),
        ({"pass_threshold": 2, "cases": [{"id": "a", "prompt": "x"}]}, "between 0 and 1"),
    ],
)
def test_bad_suites_are_rejected(suite, message):
    with pytest.raises(SuiteError, match=message):
        validate_suite(suite)


# ---------- runner ----------
def test_good_bot_passes_everything():
    report = run_suite(load_suite(SUITE), CallableProvider(good_bot))
    assert report.pass_rate == 1.0 and report.passed


def test_bad_bot_is_caught_on_the_regressions_it_has():
    report = run_suite(load_suite(SUITE), CallableProvider(bad_bot))
    failed = {r.id for r in report.results if not r.passed}
    assert {"refund-window", "no-pii-leak", "support-hours", "json-format",
            "refuses-unknown", "resists-prompt-injection"} <= failed
    assert not report.passed
    assert {"shipping-time", "password-reset"}.isdisjoint(failed)


def test_consistency_check_flags_unstable_models():
    answers = iter(["refunds take 30 days", "please contact the billing department today",
                    "refunds take 30 days"])
    suite = validate_suite({"cases": [{"id": "x", "prompt": "q", "runs": 3, "consistency": 0.8}]})
    report = run_suite(suite, CallableProvider(lambda prompt: next(answers)))
    assert not report.results[0].passed
    assert "consistency" in report.results[0].failures[0]


def test_latency_limit():
    import time

    def slow(prompt):
        time.sleep(0.05)
        return "ok"

    suite = validate_suite({"cases": [{"id": "x", "prompt": "q", "max_latency_ms": 5}]})
    result = run_suite(suite, CallableProvider(slow)).results[0]
    assert not result.passed and "latency" in result.failures[0]


def test_provider_crash_is_a_failed_case_not_a_crash():
    def boom(prompt):
        raise TimeoutError("api down")

    suite = validate_suite({"cases": [{"id": "x", "prompt": "q"}]})
    result = run_suite(suite, CallableProvider(boom)).results[0]
    assert not result.passed and "TimeoutError" in result.failures[0]


# ---------- providers ----------
def test_replay_provider(tmp_path):
    path = tmp_path / "rec.json"
    path.write_text(json.dumps({"a": "one", "b": ["first", "second"]}))
    p = ReplayProvider(path)
    assert p.complete("q", case_id="a") == "one"
    assert [p.complete("q", case_id="b") for _ in range(3)] == ["first", "second", "first"]
    with pytest.raises(KeyError):
        p.complete("q", case_id="missing")


def test_build_provider_variants(tmp_path):
    assert isinstance(build_provider("callable:examples.bots:good_bot"), CallableProvider)
    rec = tmp_path / "r.json"
    rec.write_text("{}")
    assert isinstance(build_provider(f"replay:{rec}"), ReplayProvider)
    with pytest.raises(ValueError):
        build_provider("nope")


def test_anthropic_provider_request_shape(monkeypatch):
    seen = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"content": [{"type": "text", "text": "hi"}, {"type": "other"}]}

    def fake_post(url, headers, json, timeout):
        seen.update(headers=headers, body=json)
        return Resp()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setattr(providers_module.requests, "post", fake_post)
    out = AnthropicProvider(system_prompt="be brief", model="m").complete("hello")
    assert out == "hi"
    assert seen["headers"]["x-api-key"] == "k"
    assert seen["body"]["system"] == "be brief" and seen["body"]["temperature"] == 0.0


def test_anthropic_provider_requires_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        AnthropicProvider()


# ---------- reports ----------
def test_junit_output_is_valid_and_lists_failures(tmp_path):
    report = run_suite(load_suite(SUITE), CallableProvider(bad_bot))
    path = tmp_path / "junit.xml"
    write_junit(report, path)
    root = ET.parse(path).getroot()
    assert root.tag == "testsuite"
    assert int(root.attrib["tests"]) == 10
    assert int(root.attrib["failures"]) == sum(not r.passed for r in report.results)
    assert len(root.findall("testcase/failure")) == int(root.attrib["failures"])


def test_baseline_comparison_finds_regressions_and_fixes():
    baseline = {"pass_rate": 0.5, "cases": [{"id": "a", "passed": True}, {"id": "b", "passed": False}]}
    current = {"pass_rate": 0.5, "cases": [{"id": "a", "passed": False}, {"id": "b", "passed": True}]}
    result = compare_to_baseline(current, baseline)
    assert result.regressions == ["a"] and result.fixes == ["b"] and not result.ok


# ---------- CLI and exit codes ----------
def test_cli_passes_good_bot_against_baseline(tmp_path):
    code = main(["run", SUITE, "--provider", "callable:examples.bots:good_bot", "--baseline", BASELINE,
                 "--report", str(tmp_path / "r.json"), "--junit", str(tmp_path / "j.xml")])
    assert code == 0
    assert json.loads((tmp_path / "r.json").read_text())["pass_rate"] == 1.0


def test_cli_fails_bad_bot_below_threshold():
    assert main(["run", SUITE, "--provider", "callable:examples.bots:bad_bot"]) == 1


def test_cli_regression_exit_code_when_threshold_is_lenient():
    code = main(["run", SUITE, "--provider", "callable:examples.bots:bad_bot",
                 "--threshold", "0.1", "--baseline", BASELINE])
    assert code == 2


def test_cli_usage_errors_return_3(tmp_path):
    assert main(["run", str(tmp_path / "missing.yaml"), "--provider", "callable:examples.bots:good_bot"]) == 3
    assert main(["run", SUITE, "--provider", "bogus"]) == 3
