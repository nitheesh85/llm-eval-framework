"""llmeval: regression tests for prompts, models and agents that run in CI."""
from .runner import run_suite
from .suite import SuiteError, load_suite

__all__ = ["run_suite", "load_suite", "SuiteError"]
