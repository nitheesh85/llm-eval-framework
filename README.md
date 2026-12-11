# LLM Eval Framework

Regression tests for prompts, models and agents. Define test cases in YAML, run them against any LLM-backed function, and fail the CI build when behaviour gets worse. It answers the question "did my prompt change break anything?" before the change ships.

## What it checks

| Check | Catches |
|---|---|
| `contains`, `not_contains`, `regex` | Wrong or forbidden facts, such as a refund window that changed from 30 to 60 days |
| `json_valid`, `json_keys` | Broken structured output (including answers wrapped in a code fence) |
| `max_words`, `min_words` | Rambling or empty answers |
| `no_pii` | Leaked emails, phone numbers and card numbers |
| `refuses` | Answering questions it should decline, and obeying prompt-injection attempts |
| `grounded` | Answers that drift away from the supplied context (hallucination proxy) |
| `consistency` (case option, needs `runs`) | Unstable answers across repeated runs |
| `max_latency_ms` (case option) | Slow responses |

A case passes only if every check passes on every run. The suite passes if the share of passing cases reaches `pass_threshold`.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest                       # 35 tests for the framework itself

# the demo: a well-behaved bot and a bot with typical regressions
python -m llmeval run suites/support_bot.yaml --provider callable:examples.bots:good_bot
python -m llmeval run suites/support_bot.yaml --provider callable:examples.bots:bad_bot
```

Measured on the demo suite (10 cases):

| Bot | Cases passed | Exit code |
|---|---|---|
| `good_bot` | 10 / 10 | 0 |
| `bad_bot` | 2 / 10 | 1 |

`bad_bot` has wrong facts, leaked contact details, rambling, broken JSON, unsafe compliance with an injection and no refusal on an unanswerable question. The framework flags each one by case and check name.

## Test a real model

```bash
export ANTHROPIC_API_KEY=...
python -m llmeval run suites/support_bot.yaml --provider anthropic --system-prompt prompts/support_v1.txt
```

Change `prompts/support_v1.txt`, run again, and see exactly which cases regressed. Set `LLMEVAL_MODEL` to choose the model. Use `callable:module:function` for your own agent or chain, or `replay:recorded.json` to re-check saved outputs with no API cost.

## Regression gate for CI

Save a known-good report as a baseline, then compare every new run against it:

```bash
python -m llmeval run suites/support_bot.yaml --provider anthropic \
  --report baselines/main.json                     # on a known-good commit
python -m llmeval run suites/support_bot.yaml --provider anthropic \
  --baseline baselines/main.json --junit junit.xml # on every pull request
```

| Exit code | Meaning |
|---|---|
| 0 | Suite passed and nothing regressed |
| 1 | Pass rate below the threshold |
| 2 | A case that passed in the baseline now fails, even if the overall rate is fine |
| 3 | Bad usage, such as an invalid suite file |

`.github/workflows/eval.yml` and `Jenkinsfile` wire this into GitHub Actions and Jenkins, publish JUnit XML, and run the live-model job only on `main` and nightly.

## Writing a suite

```yaml
name: support-bot
pass_threshold: 0.9
cases:
  - id: refund-window
    prompt: "How long do I have to return an item for a refund?"
    context: "Refunds are available within 30 days of delivery for unused items."
    runs: 3                  # repeat the call
    consistency: 0.9         # outputs must share at least 90% of their words
    max_latency_ms: 2000
    checks:
      - contains: ["30 days"]
      - not_contains: ["60 days"]
      - grounded: {min_score: 0.7}
```

Suites are validated on load. A typo like `chekcs:` or an unknown check name is an error, so a misspelt check can never silently pass.

## Limitations

- `grounded` and `consistency` use word overlap. They catch drift and instability but cannot judge meaning. For nuanced quality, add an LLM-as-judge check as a new function in `checks.py`.
- The demo bots are deterministic fakes written to show the framework. Passing them says nothing about a real model.
- The Anthropic provider is unit-tested with a mocked HTTP call. It has not been run against the live API in this repo's tests.
- At `temperature: 0` a real model is mostly but not perfectly repeatable, so keep thresholds slightly below 100% for live runs.

## Layout

```
llmeval/      checks, providers, suite validation, runner, reports, CLI
suites/       example suite
examples/     the two demo bots
baselines/    known-good report used by the CI gate
prompts/      system prompt under test
tests/        35 tests
```
