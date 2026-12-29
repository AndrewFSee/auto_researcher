"""Tests for running the workstation's calls on a Claude plan, with a fake ``claude``."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from auto_researcher.workstation.batch import BatchLLM, ReplyCache
from auto_researcher.workstation.schemas import Plan
from auto_researcher.workstation.subscription import PlanLimitError, PlanRunner

PLAN = {"sections": [], "metrics": [], "context": [], "queries": []}
OPUS = "claude-opus-5-5"


class FakeClaude:
    """Answers ``claude auth status`` and ``claude -p``, and records each call."""

    def __init__(self, answer, login=None, served=OPUS, limits=None, error=None):
        self.answer, self.served, self.error = answer, served, error
        self.login = login or {"loggedIn": True, "authMethod": "claude.ai"}
        self.limits = limits or {"status": "allowed", "unifiedWindows": {"five_hour": {"utilization": 0.32}}}
        self.calls = []

    def __call__(self, cmd, **kw):
        if cmd[1:] == ["auth", "status"]:
            return SimpleNamespace(stdout=json.dumps(self.login), stderr="", returncode=0)
        with open(cmd[cmd.index("--system-prompt-file") + 1], encoding="utf-8") as f:
            self.calls.append({"cmd": cmd, "system": f.read(), **kw})
        usage = {"inputTokens": 2, "cacheCreationInputTokens": 1200, "cacheReadInputTokens": 0, "outputTokens": 90}
        result = {"type": "result", "subtype": "success", "is_error": False, "structured_output": self.answer,
                  "session_id": "s1", "modelUsage": {self.served: usage}}
        if self.error:
            result = {"type": "result", "subtype": "success", "is_error": True, "result": self.error}
        events = [{"type": "system", "subtype": "init"}, {"type": "rate_limit_event", "rate_limit_info": self.limits}, result]
        return SimpleNamespace(stdout="\n".join(json.dumps(e) for e in events), stderr="", returncode=0)


@pytest.fixture
def answer():
    return {k: v for k, v in PLAN.items() if k in Plan.model_fields}


def runner(tmp_path, fake):
    return PlanRunner(ReplyCache(tmp_path), claude="claude", run=fake)


def ask(r):
    llm = BatchLLM(r, cost_factor=0.0)   # type: ignore[arg-type]
    return llm, r.run([lambda: llm.complete_json(role="orchestrator_plan", task="Plan it.", inputs={"q": "x"}, schema=Plan)])


def test_a_call_runs_on_the_plan_without_keys_or_tools_and_is_cached(tmp_path, answer, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-not-real")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    fake = FakeClaude(answer)
    llm, (got,) = ask(runner(tmp_path, fake))
    assert isinstance(got, Plan) and llm.cost == 0.0
    (call,) = fake.calls
    assert not any(k.startswith("ANTHROPIC_") or k.startswith("CLAUDE_CODE_USE_") for k in call["env"])
    assert call["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "32000"
    assert call["system"].endswith("Plan it.") and '"q": "x"' in call["input"]
    cmd = call["cmd"]
    assert cmd[cmd.index("--model") + 1] == OPUS and cmd[cmd.index("--effort") + 1] == "high"
    assert cmd[cmd.index("--tools") + 1] == "" and "--safe-mode" in cmd
    again = runner(tmp_path, fake)
    llm, (got,) = ask(again)
    assert isinstance(got, Plan) and len(fake.calls) == 1 and llm.calls[0]["cached"]


def test_another_model_or_a_failed_call_is_an_error_and_is_not_cached(tmp_path, answer):
    for fake, words in ((FakeClaude(answer, served="claude-haiku-5-5"), "answered by"),
                        (FakeClaude(answer, error="overloaded"), "overloaded")):
        _, (got,) = ask(runner(tmp_path, fake))
        assert words in str(got) and not list(tmp_path.glob("*.json"))


def test_the_run_stops_at_the_plans_limit_and_never_on_a_paid_login(tmp_path, answer):
    full = FakeClaude(answer, error="You've hit your limit", limits={"status": "rejected", "resetsAt": 1798412400})
    r = runner(tmp_path, full)
    _, (got,) = ask(r)
    assert isinstance(got, PlanLimitError) and "limit is reached" in str(got)
    _, (got,) = ask(r)
    assert isinstance(got, PlanLimitError) and len(full.calls) == 1   # later calls are not sent
    paid = FakeClaude(answer, limits={"status": "allowed", "isUsingOverage": True})
    r = runner(tmp_path / "b", paid)
    ask(r)
    with pytest.raises(PlanLimitError, match="paid extra usage"):
        r.submit({"model": OPUS})
    with pytest.raises(PlanLimitError, match="not signed in"):
        ask(runner(tmp_path / "c", FakeClaude(answer, login={"loggedIn": True, "authMethod": "api_key"})))
