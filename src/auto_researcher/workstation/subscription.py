"""Role calls through Claude Code on the user's Claude plan, instead of the API.

``claude -p`` (Claude Code's non-interactive mode) runs on the plan's usage when it is
signed in with a claude.ai account and finds no API key. ``PlanRunner`` stands in for
``batch.Batcher``: the same request parameters, the same reply cache, each call its own
process with the role's task as the whole system prompt and no tools, settings files,
memory or MCP servers. So a run can be interrupted, or run into the plan's limit, and be
started again without repeating a finished call.

Two differences from an API call: Claude Code adds a little text of its own (about 1,200
tokens), and it takes the JSON reply through a tool call checked against the schema rather
than by constrained decoding.

It never bills: API keys are taken out of the child's environment, the login is checked
first, and a reply that reports paid extra usage stops the run.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from .batch import ReplyCache, params_key

logger = logging.getLogger(__name__)

# Anything that would send the call to a paid API or another provider.
_DROP = ("ANTHROPIC_", "CLAUDE_CODE_USE_", "CLAUDE_CODE_OAUTH_TOKEN", "AWS_BEARER_TOKEN_BEDROCK")
TIMEOUT = 3600.0   # seconds; a long draft at high effort takes several minutes


class PlanLimitError(RuntimeError):
    """The plan's usage limit is reached (or the login would bill): stop, resume later."""


def find_claude() -> str:
    """Claude Code on the PATH, or the newest copy bundled with the VS Code extension."""
    if found := shutil.which("claude"):
        return found
    def version(p: Path) -> list[int]:
        return [int(x) for x in p.parents[2].name.split("-")[2].split(".")]
    bundled = sorted((Path.home() / ".vscode" / "extensions").glob(
        "anthropic.claude-code-*/resources/native-binary/claude*"), key=version)
    if not bundled:
        raise PlanLimitError("Claude Code is not installed: no 'claude' on the PATH or in VS Code's extensions")
    return str(bundled[-1])


def child_env(max_tokens: int) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(_DROP) and k != "CLAUDECODE"}
    return {**env, "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max_tokens), "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}


def command(claude: str, params: dict[str, Any], system_file: str) -> list[str]:
    """The ``claude -p`` call for a request; its user turn goes in on stdin."""
    out = params["output_config"]
    return [claude, "-p", "--model", params["model"], "--effort", out["effort"], "--tools", "", "--safe-mode",
            "--strict-mcp-config", "--no-session-persistence", "--system-prompt-file", system_file,
            "--output-format", "stream-json", "--verbose", "--json-schema", json.dumps(out["format"]["schema"])]


def read_events(text: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """(the final result event, the last usage report) of a ``stream-json`` reply."""
    result: dict[str, Any] = {}
    limits: dict[str, Any] = {}
    for line in text.splitlines():
        if not line.startswith("{"):
            continue
        e = json.loads(line)
        if e.get("type") == "result":
            result = e
        elif e.get("type") == "rate_limit_event":
            limits = e.get("rate_limit_info") or {}
    return result, limits


def reply_from(result: dict[str, Any], model: str) -> dict[str, Any]:
    """The result event as ``claude.reply_of`` keeps a Message; an ``error`` reply if the
    call failed or another model answered."""
    used = result.get("modelUsage") or {}
    answer = result.get("structured_output")
    if result.get("is_error") or result.get("subtype") != "success" or answer is None:
        return {"error": f"claude -p: {result.get('subtype') or 'no result'}: {str(result.get('result'))[:300]}"}
    if set(used) != {model}:
        return {"error": f"claude -p: asked for {model}, answered by {sorted(used)}"}
    u = used[model]
    return {"text": json.dumps(answer), "stop_reason": "end_turn", "model": model,
            "request_id": f"plan/{result.get('session_id')}",
            "usage": {"input_tokens": u["inputTokens"], "cache_creation_input_tokens": u["cacheCreationInputTokens"],
                      "cache_read_input_tokens": u["cacheReadInputTokens"], "output_tokens": u["outputTokens"]}}


class PlanRunner:
    """Runs jobs side by side, with at most ``parallel`` Claude Code calls at a time."""

    def __init__(self, cache: ReplyCache, parallel: int = 4, claude: str | None = None,
                 run: Callable[..., Any] = subprocess.run) -> None:
        self.cache, self.claude, self._run = cache, claude or find_claude(), run
        self._slots = threading.Semaphore(parallel)
        self._lock = threading.Lock()
        self._inflight: dict[str, threading.Lock] = {}
        self._stopped: str | None = None
        self.batches: list[dict[str, Any]] = []   # one entry per call, as Batcher keeps one per batch
        self.limits: dict[str, Any] = {}

    def check_login(self) -> None:
        """Raise unless Claude Code is signed in with a claude.ai plan."""
        got = self._run([self.claude, "auth", "status"], capture_output=True, text=True, encoding="utf-8",
                        env=child_env(1), timeout=60)
        try:
            status = json.loads(got.stdout)
        except json.JSONDecodeError:
            status = {}
        if not status.get("loggedIn") or status.get("authMethod") != "claude.ai":
            raise PlanLimitError("Claude Code is not signed in with a claude.ai plan")

    def submit(self, params: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """(reply, from cache)."""
        key = params_key(params)
        with self._lock:
            one = self._inflight.setdefault(key, threading.Lock())
        with one:   # the same request twice is asked once
            if (cached := self.cache.get(key)) is not None:
                return cached, True
            with self._slots:
                if self._stopped:
                    raise PlanLimitError(self._stopped)
                reply = self._call(params)
            if not reply.get("error"):
                self.cache.put(key, reply)
            return reply, False

    def _call(self, params: dict[str, Any]) -> dict[str, Any]:
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="plan-") as folder:
            system = Path(folder) / "system.txt"
            system.write_text("\n\n".join(b["text"] for b in params["system"]), encoding="utf-8")
            got = self._run(command(self.claude, params, str(system)), input=params["messages"][0]["content"],
                            capture_output=True, text=True, encoding="utf-8", cwd=folder,
                            env=child_env(params["max_tokens"]), timeout=TIMEOUT)
        result, limits = read_events(got.stdout or "")
        reply = reply_from(result, params["model"]) if result else {
            "error": f"claude -p: exit {got.returncode}: {(got.stderr or '')[-300:]}"}
        with self._lock:
            self.limits = limits or self.limits
            self.batches.append({"id": reply.get("request_id"), "requests": 1,
                                 "seconds": round(time.monotonic() - start, 1)})
            if limits.get("isUsingOverage"):
                self._stopped = "the plan is on paid extra usage"
            elif limits.get("status") == "rejected":
                self._stopped = f"the plan's usage limit is reached; it resets {self._reset(limits)}"
            stopped = self._stopped
        logger.info("%s answered in %.0f s; plan usage %s%s", params["model"], time.monotonic() - start, self.usage(),
                    f"; {reply['error']}" if reply.get("error") else "")
        if stopped and reply.get("error"):
            raise PlanLimitError(stopped)
        return reply

    @staticmethod
    def _reset(limits: dict[str, Any]) -> str:
        at = limits.get("resetsAt")
        return f"{datetime.fromtimestamp(at):%Y-%m-%d %H:%M}" if at else "later"

    def usage(self) -> str:
        """The plan's windows as last reported: "five_hour 32%, seven_day 27%"."""
        windows = self.limits.get("unifiedWindows") or {}
        return ", ".join(f"{k} {w['utilization']:.0%}" for k, w in windows.items() if "utilization" in w) or "unknown"

    def run(self, jobs: list[Callable[[], Any]]) -> list[Any]:
        """Each job's result, or the exception it raised."""
        self.check_login()
        results: list[Any] = [None] * len(jobs)

        def wrap(i: int, job: Callable[[], Any]) -> None:
            try:
                results[i] = job()
            except Exception as e:  # noqa: BLE001 - one failed memo must not stop the others
                logger.exception("job %d failed", i)
                results[i] = e

        threads = [threading.Thread(target=wrap, args=(i, j), daemon=True) for i, j in enumerate(jobs)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return results
