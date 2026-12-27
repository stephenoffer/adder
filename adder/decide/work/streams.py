"""How to run each coding agent once, and what its event stream says as it works.

Ranking 600 models helped nobody who could not then use one: outside Claude Code there
was no way here to put a task on the model that won. Every agent below can run one
prompt, on a named model, and print what it does as JSON lines. So one table is enough
to start any of them, and one small reader each to follow it.

Each reader was written from what the released program printed while a stand-in model
drove it. Four things in those streams are easy to get wrong:

* Copilot CLI marks a command that exited 1 as `success: true`. The exit code is only in
  the text, and in its telemetry category.
* Qwen Code prints Claude Code's records, but its input count includes the cached part.
* Claude Code puts the output count of a message that has only begun on each `assistant`
  record: 1 for a reply of 5,000. The real one is in the partial messages, and its bill for
  the whole run, subagents included, is in the last record.
* Codex and Goose report tokens once, at the end, so a run that is stopped has no cost.

No agent here stopped by itself when the stand-in repeated one failing command: they went
on until it gave up, at 40. That is what `watch.py` is for.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Step:
    """One finished tool call."""

    tool: str
    call: str               # the tool and its arguments, to recognise a repeat
    failed: bool
    said: str = ""


@dataclass(frozen=True)
class Usage:
    """Tokens billed. `context` is what the model was holding, 0 where not known."""

    fresh: int
    cached: int
    out: int
    written: int = 0
    context: int = 0
    # Claude Code repeats a message's usage on every content block, under one id.
    id: str = ""
    # Of `written`, what is kept for an hour, which costs more to write.
    hour: int = 0


@dataclass(frozen=True)
class Billed:
    """What the agent says the whole run cost, at list price. It replaces the sum."""

    usd: float


@dataclass(frozen=True)
class Said:
    text: str


Event = Step | Usage | Billed | Said
Reader = Callable[[dict[str, Any], dict[str, str]], Iterator[Event]]


def _int(v: Any) -> int:
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else 0


def _dict(v: Any) -> dict[str, Any]:
    return v if isinstance(v, dict) else {}


def _dicts(v: Any) -> list[dict[str, Any]]:
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def _call(tool: Any, args: Any) -> str:
    return f"{tool} {json.dumps(args, sort_keys=True, default=str)}"


def _tail(v: Any) -> str:
    text = v if isinstance(v, str) else " ".join(
        str(b.get("text") or "") for b in _dicts(v)) or ("" if v is None else str(v))
    return text.strip()[-300:]


def _step(calls: dict[str, str], key: Any, failed: bool, said: Any) -> Step:
    call = calls.pop(str(key), "")
    return Step(call.partition(" ")[0], call, failed, _tail(said))


def _claude(d: dict[str, Any], calls: dict[str, str], *, inclusive: bool = False) -> Iterator[Event]:
    m = _dict(d.get("message"))
    for b in _dicts(m.get("content")):
        if b.get("type") == "tool_use":
            calls[str(b.get("id"))] = _call(b.get("name"), b.get("input"))
        elif b.get("type") == "tool_result":
            yield _step(calls, b.get("tool_use_id"), bool(b.get("is_error")), b.get("content"))
        elif b.get("type") == "text" and d.get("type") == "assistant":
            yield Said(str(b.get("text") or ""))
    u = _dict(m.get("usage"))
    if d.get("type") == "assistant" and u:
        cached, written = _int(u.get("cache_read_input_tokens")), _int(u.get("cache_creation_input_tokens"))
        fresh = _int(u.get("input_tokens"))
        if inclusive:
            fresh = max(0, fresh - cached)
        # A subagent's context is not the one this run has to fit in.
        held = 0 if d.get("parent_tool_use_id") else fresh + cached + written
        hour = _int(_dict(u.get("cache_creation")).get("ephemeral_1h_input_tokens"))
        yield Usage(fresh, cached, _int(u.get("output_tokens")), written, held,
                    str(m.get("id") or ""), min(hour, written))


def _claude_code(d: dict[str, Any], calls: dict[str, str]) -> Iterator[Event]:
    if d.get("type") == "stream_event":
        ev = _dict(d.get("event"))
        begun = f"begun {d.get('parent_tool_use_id') or ''}"
        if ev.get("type") == "message_start":
            calls[begun] = json.dumps(_dict(ev.get("message")))
        # At the start too: by then what it read is billed, and the reply can take minutes.
        if ev.get("type") in ("message_start", "message_delta") and begun in calls:
            m = json.loads(calls[begun])
            # What it leaves null has not changed.
            now = {k: v for k, v in _dict(ev.get("usage")).items() if v is not None}
            usage = _dict(m.get("usage")) | now
            yield from _claude({"type": "assistant", "message": {"id": m.get("id"), "usage": usage},
                                "parent_tool_use_id": d.get("parent_tool_use_id")}, calls)
    elif d.get("type") == "result":
        usd = d.get("total_cost_usd")
        if isinstance(usd, (int, float)) and usd >= 0:
            yield Billed(float(usd))
    else:
        yield from _claude(d, calls)


def _qwen(d: dict[str, Any], calls: dict[str, str]) -> Iterator[Event]:
    return _claude(d, calls, inclusive=True)


def _opencode(d: dict[str, Any], calls: dict[str, str]) -> Iterator[Event]:
    p = _dict(d.get("part"))
    if d.get("type") == "tool_use":
        s = _dict(p.get("state"))
        code = _dict(s.get("metadata")).get("exit")
        failed = s.get("status") == "error" or (isinstance(code, int) and code != 0)
        yield Step(str(p.get("tool") or ""), _call(p.get("tool"), s.get("input")), failed,
                   _tail(s.get("error") or s.get("output")))
    elif d.get("type") == "step_finish":
        t = _dict(p.get("tokens"))
        c = _dict(t.get("cache"))
        fresh, cached, written = _int(t.get("input")), _int(c.get("read")), _int(c.get("write"))
        yield Usage(fresh, cached, _int(t.get("output")) + _int(t.get("reasoning")), written,
                    fresh + cached + written)
    elif d.get("type") == "text":
        yield Said(str(p.get("text") or ""))


def _codex(d: dict[str, Any], calls: dict[str, str]) -> Iterator[Event]:
    it = _dict(d.get("item"))
    if d.get("type") == "item.completed":
        kind = str(it.get("type") or "")
        if kind == "agent_message":
            yield Said(str(it.get("text") or ""))
        elif kind in ("command_execution", "mcp_tool_call", "file_change"):
            what = it.get("command") or it.get("arguments") or it.get("changes")
            yield Step(kind, _call(it.get("tool") or kind, what), it.get("status") == "failed",
                       _tail(it.get("aggregated_output") or it.get("error")))
    elif d.get("type") == "turn.completed":
        u = _dict(d.get("usage"))
        cached = _int(u.get("cached_input_tokens"))
        yield Usage(max(0, _int(u.get("input_tokens")) - cached), cached, _int(u.get("output_tokens")))


_EXITED = re.compile(r"exit(?:ed with)? code (\d+)")


def _copilot(d: dict[str, Any], calls: dict[str, str]) -> Iterator[Event]:
    x = _dict(d.get("data"))
    if d.get("type") == "tool.execution_start":
        calls[str(x.get("toolCallId"))] = _call(x.get("toolName"), x.get("arguments"))
    elif d.get("type") == "tool.execution_complete":
        said = _dict(x.get("result")).get("content") or _dict(x.get("error")).get("message")
        ended = _EXITED.findall(str(said or "")[-200:])
        yield _step(calls, x.get("toolCallId"),
                    x.get("success") is False or bool(ended and ended[-1] != "0"), said)
    elif d.get("type") == "assistant.message" and x.get("content"):
        yield Said(str(x["content"]))


def _goose(d: dict[str, Any], calls: dict[str, str]) -> Iterator[Event]:
    m = _dict(d.get("message"))
    for b in _dicts(m.get("content")):
        if b.get("type") == "toolRequest":
            v = _dict(_dict(b.get("toolCall")).get("value"))
            calls[str(b.get("id"))] = _call(v.get("name"), v.get("arguments"))
        elif b.get("type") == "toolResponse":
            r = _dict(b.get("toolResult"))
            v = _dict(r.get("value"))
            yield _step(calls, b.get("id"), r.get("status") == "error" or bool(v.get("isError")),
                        r.get("error") or v.get("content"))
        elif b.get("type") == "text" and m.get("role") == "assistant":
            yield Said(str(b.get("text") or ""))
    if d.get("type") == "complete":
        cached = _int(d.get("cache_read_input_tokens"))
        written = _int(d.get("cache_write_input_tokens"))
        yield Usage(max(0, _int(d.get("input_tokens")) - cached - written), cached,
                    _int(d.get("output_tokens")), written)


def _pi(d: dict[str, Any], calls: dict[str, str]) -> Iterator[Event]:
    if d.get("type") == "tool_execution_start":
        calls[str(d.get("toolCallId"))] = _call(d.get("toolName"), d.get("args"))
    elif d.get("type") == "tool_execution_end":
        yield _step(calls, d.get("toolCallId"), bool(d.get("isError")),
                    _dict(d.get("result")).get("content"))
    elif d.get("type") == "turn_end":
        m = _dict(d.get("message"))
        u = _dict(m.get("usage"))
        fresh, cached, written = (_int(u.get(k)) for k in ("input", "cacheRead", "cacheWrite"))
        yield Usage(fresh, cached, _int(u.get("output")), written, fresh + cached + written)
        said = " ".join(str(b.get("text") or "") for b in _dicts(m.get("content"))
                        if b.get("type") == "text").strip()
        if said:
            yield Said(said)


@dataclass(frozen=True)
class Runner:
    """One agent that can be handed a prompt and a model on its command line."""

    name: str
    program: str
    read: Reader
    # The arguments before the model, and the flag the prompt follows.
    before: tuple[str, ...]
    prompt: tuple[str, ...] = ()
    # Let it edit files, and nothing more where the agent can tell the two apart.
    edits: tuple[str, ...] = ()
    anything: tuple[str, ...] = ()
    # The same, for one shell command: how this agent spells permission to run it.
    may_run: Callable[[str], tuple[str, ...]] | None = None
    # What to ask the program for its models, or None where it has no such command.
    lists: tuple[str, ...] | None = None
    # Set for the run, unless the user has set them already.
    env: tuple[tuple[str, str], ...] = ()
    # Its tokens come once, with the work done. Stopping it over them saves nothing.
    bills_last: bool = False

    def command(self, model: str, prompt: str, *, check: str = "", allow_all: bool = False) -> list[str]:
        allowed = self.anything if allow_all else self.edits + (
            self.may_run(check) if check and self.may_run else ())
        # Resolved, because Windows does not find `kilo.cmd` by the name `kilo`.
        return [shutil.which(self.program) or self.program, *self.before, "--model", model,
                *allowed, *self.prompt, prompt]


RUNNERS: dict[str, Runner] = {r.name: r for r in (
    Runner("claude-code", "claude", _claude_code,
           ("--output-format", "stream-json", "--verbose", "--include-partial-messages"), ("-p",),
           ("--permission-mode", "acceptEdits"), ("--dangerously-skip-permissions",),
           lambda c: ("--allowedTools", f"Bash({c})")),
    Runner("codex", "codex", _codex, ("exec", "--json"), (),
           ("--sandbox", "workspace-write"), ("--dangerously-bypass-approvals-and-sandbox",),
           bills_last=True),
    Runner("copilot-cli", "copilot", _copilot, ("--output-format", "json"), ("-p",),
           ("--allow-tool=write",), ("--allow-all-tools",), lambda c: (f"--allow-tool=shell({c})",)),
    Runner("goose", "goose", _goose, ("run", "--output-format", "stream-json"), ("-t",),
           bills_last=True),
    # Kilo Code locks its undo snapshots at every step. Stopped at the wrong moment, it left
    # the next run in that folder waiting: 4 of 8 with snapshots, 0 of 8 without.
    Runner("kilo-code", "kilo", _opencode, ("run", "--format", "json"), (), (), ("--auto",),
           lists=("models",), env=(("KILO_CONFIG_CONTENT", '{"snapshot": false}'),)),
    Runner("opencode", "opencode", _opencode, ("run", "--format", "json"), (), (), ("--auto",),
           lists=("models",)),
    Runner("pi", "pi", _pi, ("--mode", "json"), ("-p",), lists=("--list-models",)),
    Runner("qwen-code", "qwen", _qwen, ("-o", "stream-json"), ("-p",),
           ("--approval-mode", "auto-edit"), ("--yolo",),
           lambda c: (f"--allowed-tools=run_shell_command({c})",)),
)}


def events(line: str, runner: Runner, calls: dict[str, str]) -> list[Event]:
    """What one line of output says. Nothing, for a banner, a warning or a new record."""
    try:
        d = json.loads(line)
    except (ValueError, RecursionError):
        return []
    return list(runner.read(d, calls)) if isinstance(d, dict) else []
