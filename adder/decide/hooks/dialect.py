"""The duplicate-read guard for Codex, Gemini CLI and Qwen Code.

`adder auto on` told users of these agents that only Claude Code can refuse a
tool call. That was true when it was written. All three now run a command before
a tool call and accept a refusal from it, so the one refusal that needs no
estimate is available to them: the re-read of a file the context already holds.

Of the guard, only that one. The rest prices a call on this session's horizon and
on sizes learned from Claude Code transcripts, and none of that has been measured
here. No advice either: whether these agents put a hook's advice in front of the
model differs by agent, and a sentence nobody reads saves nothing.

Codex and Qwen Code can also have the checked worker of `auto on --check`. They send
the same event when a subagent finishes and take the same answer, so `print_check`
prints a setup around the same hook, on whatever model the user names.

**What makes the refusal safe is that the file's text was seen in the result.**
Each agent cuts long output at its own limit, and none documents it well enough
to compute "the whole file came back". So nothing is computed: a read counts
only if the result handed to the model contains every character of the file.

Codex gets a second check. In its script mode a command's output returns to the
script, and the model sees only what the script prints, while the hook is told
the full output either way. Before refusing, the transcript is searched for a
tool result holding the file since the last compaction or rollback. Qwen Code has the same
mode and no format adder has checked, so `print_config` says not to combine them.

Nothing here writes an agent's configuration. `adder hook --print-config codex`
prints the block to paste.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from collections.abc import Iterator
from pathlib import Path

# Per agent: the tool names that read, in Claude Code's terms. Codex has no read
# tool; it reads with the shell.
TOOLS = {
    "codex": {"Bash": "Bash"},
    "gemini": {"read_file": "Read", "run_shell_command": "Bash"},
    "qwen": {"read_file": "Read", "run_shell_command": "Bash"},
}
AGENTS = tuple(TOOLS)

BEFORE = ("PreToolUse", "BeforeTool")
AFTER = ("PostToolUse", "AfterTool")
COMPACTING = ("PreCompact", "PreCompress")

# An argument that makes a read a slice of the file, in either spelling.
_SLICE = ("start_line", "end_line", "offset", "limit", "pages")

_CONFIG = {
    "codex": ("~/.codex/hooks.json", BEFORE[0], AFTER[0], COMPACTING[0], "Bash", 10,
              ("Then run /hooks in Codex and trust the new entries: it ignores a hook "
               "until you do.")),
    "gemini": ("~/.gemini/settings.json", BEFORE[1], AFTER[1], COMPACTING[1],
               "read_file|run_shell_command", 10_000,
               ("Gemini CLI does not tell a hook which agent made a call, so a file the "
                "main session read can be refused once to a subagent. It goes through "
                "when asked again.")),
    "qwen": ("~/.qwen/settings.json", BEFORE[0], AFTER[0], COMPACTING[0],
             "^(read_file|run_shell_command)$", 10,
             ("Do not use this with tools.mode set to code_mode or repl. There a file a "
              "script read was never shown to the model, and the hook cannot tell.")),
}


def print_config(agent: str) -> str:
    """The hook block for one agent, and where it goes. Writes nothing."""
    path, before, after, compacting, matcher, timeout, note = _CONFIG[agent]
    run = {"type": "command", "command": f"adder hook --agent {agent}", "timeout": timeout}
    block = {"hooks": {before: [{"matcher": matcher, "hooks": [run]}],
                       after: [{"matcher": matcher, "hooks": [run]}],
                       compacting: [{"hooks": [run]}]}}
    return (f"# Merge into {path}. adder has not written it.\n# {note}\n"
            f"# Refuses only a re-read of a file the context already holds, once each.\n"
            f"# ADDER_GUARD_ENFORCE=shadow records what it would refuse; off stops it.\n"
            f"{json.dumps(block, indent=2)}")


# Per agent: where its own agents live, and how one is written there. Gemini CLI is
# not here: it tells a hook nothing when a subagent finishes.
_WORKER = {
    "codex": ("~/.codex/agents/checked-worker.toml",
              ("name = {name}\ndescription = {about}\nmodel = {model}\n"
               "developer_instructions = {body}\n")),
    "qwen": ("~/.qwen/agents/checked-worker.md",
             "---\nname: {name}\ndescription: {about}\nmodel: {model}\n---\n\n{text}"),
}
CHECKERS = tuple(_WORKER)


def check_file(agent: str) -> Path:
    """Where this agent's checks are kept, apart from Claude Code's.

    Sharing one file, `auto off` ended the check here, and a project whose Claude
    worker is on Sonnet sent this agent to a worker it does not have.
    """
    return Path.home() / f".{agent}" / "adder.json"


def _quoted(text: str) -> str:
    """A JSON string that is also a TOML basic string and a YAML double-quoted one."""
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")


def print_check(agent: str, command: str, model: str, root: str) -> str:
    """The checked worker of `auto on --check`, for an agent adder does not configure.

    Blocks to paste, and nothing is written. The hook is the one Claude Code
    runs: both agents send it the same event and take the same answer. The model is
    the user's to name, since adder has measured this worker on Claude models alone.
    """
    from adder.decide.auto import CHECK_HOOKS, HOOK_TIMEOUT_S, WORKER, agent_text
    from adder.decide.hooks.worker_check import AGENT

    path, template = _WORKER[agent]
    front, _, text = agent_text(WORKER).removeprefix("---\n").partition("\n---\n")
    about = next(x.partition(": ")[2] for x in front.splitlines() if x.startswith("description: "))
    text = text.lstrip("\n")
    name, about, model, body = (_quoted(x) for x in (AGENT, about, model, text))
    worker = template.format(name=name, about=about, model=model, body=body, text=text)
    hooks = {str(h["event"]): [{"hooks": [{"type": "command", "command": f"adder hook worker-check --agent {agent}",
                                           "timeout": h.get("timeout", HOOK_TIMEOUT_S)}]}] for h in CHECK_HOOKS}
    trust = f" {_CONFIG[agent][-1]}" if agent == "codex" else ""
    here = Path(root)
    part = not (here / ".git").exists() and any((d / ".git").exists() for d in here.parents)
    return ((f"# This covers sessions started in {root} or below it, and not the rest of the\n"
             "# repository. Run it from the top of the repository to cover it all.\n" if part else "")
            + f"# 1. Merge into {_CONFIG[agent][0]}. adder has not written any of this.{trust}\n"
            "# `adder` has to be on the PATH that agent sees. If it is not, nothing is checked.\n"
            f"{json.dumps({'hooks': hooks}, indent=2)}\n\n"
            f"# 2. Save as {path}\n{worker}\n"
            f"# 3. Merge into {check_file(agent)}. The check runs only for projects listed here.\n"
            f"{json.dumps({'checks': {root: command}}, indent=2)}\n\n"
            + ("# 4. Codex tells its model to delegate only when you or AGENTS.md ask. Add there:\n"
               f"Hand code changes of more than a few lines to the {AGENT} agent, and wait for it.\n\n"
               if agent == "codex" else "") +
            "# It holds the worker to your tests and sees nothing they miss. adder has measured\n"
            "# this on Claude models only: compare a few changes before relying on another.")


def _strings(value: object) -> Iterator[str]:
    """Every string inside a JSON value."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def _text(path: str) -> str:
    """The file as a result would show it, or "" for anything not plain text."""
    from adder.decide.guard import MAX_HASHED_BYTES

    try:
        if os.path.getsize(path) > MAX_HASHED_BYTES:
            return ""
        with open(path, encoding="utf-8") as fh:      # universal newlines
            return fh.read().strip()
    except (OSError, ValueError):
        return ""


def _holds(value: object, text: str) -> bool:
    return bool(text) and any(text in s.replace("\r\n", "\n") for s in _strings(value))


def _codex_showed(transcript: object, texts: list[str]) -> bool:
    """Did tool results since the last compaction show the model all of these?"""
    missing = set(texts)
    try:
        with open(str(transcript or ""), encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not any(k in line for k in ('"compacted"', '"thread_rolled_back"',
                                               '_output"')):
                    continue
                try:
                    d = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if not isinstance(d, dict):
                    continue
                p = d.get("payload")
                # Rolling back drops turns, and the event does not say which.
                if d.get("type") == "compacted" or (
                        isinstance(p, dict) and p.get("type") == "thread_rolled_back"):
                    missing = set(texts)
                elif (d.get("type") == "response_item" and isinstance(p, dict)
                        and str(p.get("type")).endswith("_output")):
                    missing -= {t for t in missing if _holds(p.get("output"), t)}
    except OSError:
        return False
    return not missing


def _claude_input(tool: str, inp: dict) -> dict:
    """This call's arguments under the names the guard reads."""
    if tool == "Bash":
        out = {"command": str(inp.get("command") or "")}
        if inp.get("is_background") or inp.get("run_in_background"):
            out["run_in_background"] = True
        return out
    sliced = any(inp.get(k) not in (None, "") for k in _SLICE)
    return {"file_path": str(inp.get("file_path") or ""), **({"limit": 1} if sliced else {})}


def handle(agent: str, payload: dict) -> dict:
    """What to print for one hook event. `{}` lets the call proceed."""
    event = payload.get("hook_event_name")
    session = payload.get("session_id")
    # A subagent's context is its own, and nothing it reads is in its parent's.
    if not isinstance(session, str) or not session or payload.get("agent_id"):
        return {}
    if event not in COMPACTING:
        tool = TOOLS[agent].get(str(payload.get("tool_name")))
        raw = payload.get("tool_input")
        # Codex: the command ran on another machine, so a file here is not it.
        if tool is None or not isinstance(raw, dict) or payload.get("tool_target_is_remote"):
            return {}

    from adder.decide import guard

    key = f"{agent}:{session}"
    state = guard.load_state(key)
    if event in COMPACTING:
        guard.save_state(key, state.forget_context())
        return {}

    inp = _claude_input(tool, raw)
    # Codex and Gemini CLI let a shell call name its own directory.
    cwd = os.path.join(str(payload.get("cwd") or ""),
                       str(raw.get("workdir") or raw.get("dir_path")
                           or raw.get("directory") or "")) or None
    if event in AFTER:
        from adder.core.reads import whole_reads

        paths = whole_reads(tool, inp, cwd=cwd)
        if paths and all(_holds(payload.get("tool_response"), _text(p)) for p in paths):
            # Said in the words Claude Code uses for "all of it came back".
            whole = {} if tool == "Bash" else {
                "type": "text", "file": {"startLine": 1, "numLines": 1, "totalLines": 1}}
            guard.save_state(key, guard.confirm(tool, inp, whole, state, cwd=cwd))
        return {}
    if event not in BEFORE:
        return {}

    verdict = _verdict(agent, tool, inp, payload, state, cwd)
    # Until a result has been seen the guard takes a read on trust. Never here.
    state.post_seen = 1
    guard.observe(tool, inp, state, verdict, cwd=cwd)
    guard.save_state(key, state)
    if not verdict.fire:
        return {}
    guard.record_fire(session, tool, inp, verdict)
    if not verdict.deny:                                # shadow
        return {}
    if agent == "gemini":
        return {"decision": "deny", "reason": verdict.message}
    return verdict.payload()


def _verdict(agent: str, tool: str, inp: dict, payload: dict, state, cwd: str | None):
    """The guard's answer, kept only if it is certain and the text was shown."""
    from dataclasses import replace

    from adder.core import settings
    from adder.core.native import latest_model
    from adder.core.reads import tool_targets
    from adder.decide import guard
    from adder.measure.session.horizon import DEFAULT_REMAINING

    silent = guard.Verdict(False, "not a certain duplicate")
    if not any(t.path in state.reads for t in tool_targets(tool, inp, cwd=cwd)):
        return silent                                   # the common case, and unpriced
    cfg = guard.Settings.resolve(cwd=cwd)
    # Pasting the block is asking for refusals, as installing the plugin is.
    if cfg.enforce == "full" or settings.resolve(cwd=cwd)["guard_enforce"].source == "default":
        cfg = replace(cfg, enforce="certain")
    transcript = payload.get("transcript_path") or ""
    model = (payload.get("model") or (latest_model(transcript) if transcript else "")
             or settings.session_model())
    verdict = guard.judge(tool, inp, model=str(model), remaining_turns=DEFAULT_REMAINING,
                          cfg=cfg, state=state, cwd=cwd)
    if not (verdict.certain and (verdict.deny or verdict.shadow)):
        return silent
    if agent == "codex" and not _codex_showed(
            transcript, [_text(t.path) for t in tool_targets(tool, inp, cwd=cwd)]):
        return silent
    return verdict


def main(agent: str) -> int:
    """Read one event, print the answer. Every failure lets the call proceed."""
    try:
        payload = json.load(sys.stdin)
        out = handle(agent, payload) if isinstance(payload, dict) else {}
    except Exception as e:
        if os.environ.get("ADDER_GUARD_DEBUG") == "1":
            print("".join(traceback.format_exception(e)), file=sys.stderr)
        return 0
    if out:
        json.dump(out, sys.stdout)
    return 0
