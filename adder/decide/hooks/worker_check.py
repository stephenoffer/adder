#!/usr/bin/env python3
"""SessionStart and SubagentStop: a cheap worker that the project's tests keep honest.

Every other lever here trims what a turn carries, and on the author's history all
of those together, hands off, were worth about 2%. The large one is which model
does the work, and it was never used because nothing said whether a cheap model
had got the work right. About half of that history's spend was steps that edited
code and then ran the project's own tests, so for those something does say.

So: the main model plans, `checked-worker` does the work on Haiku in a context of
its own, and this hook runs the tests when it tries to stop. If they fail it goes
back, with the output, up to `MAX_TRIES` times. After that it may stop, and is
told to say that it failed, so the main model takes over.

It is only as good as the tests. A pass is not proof that the change is right.

**The command comes from `~/.claude/adder.json` and nowhere else**, keyed by the
project's path (`checks`, written by `adder auto on --check`). It is not a setting
with an environment variable: a repository's `.claude/settings.json` can set those,
and the first version of this ran whatever a cloned one asked for.

**It runs in the tree the worker changed.** A git worktree is another copy of the
project, often inside it, and running the check in the registered folder passed any
change made in one.

With no command for this project both halves do nothing.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

AGENT = "checked-worker"
SONNET = "checked-worker-sonnet"   # the same worker, for a project that asked for Sonnet
MAX_TRIES = 3
FAILED = "CHECK FAILED"           # how its reply begins if it could not get there
MAX_ASKS = 2                      # times it is asked for that before the user is told instead
# Under the hook's own limit in `auto.HOOKS`, so that a slow suite is reported to
# the worker and not cut off by Claude Code, which would let it finish unchecked.
TIMEOUT_S = 540
TAIL_CHARS = 2_500             # a failing suite's end, about 700 tokens

BRIEF = (
    "This project's owner has set up `{agent}`, a cheaper agent whose code changes are checked by "
    "`{command}` before it may finish. For a change to code that is more than a few lines, plan it, "
    "then hand the whole of it to one `{agent}`: give it the user's request word for word and "
    "anything you know that it cannot. Do not read or edit files for that change yourself, do not "
    "split it between workers, and do not run the check again. If its reply begins with CHECK "
    "FAILED, finish the change yourself, and tell the user if the check still does not pass. "
    "Small edits, questions and work the check cannot judge "
    "stay with you.")


def entry(value: object) -> tuple[str, str] | None:
    """The (command, agent) in one registry entry, or None if it is not a check.

    A project on Haiku is kept as its command alone, and one on Sonnet as a table.
    """
    command, worker = (value.get("command"), value.get("worker")) if isinstance(value, dict) \
        else (value, "")
    if not command or not isinstance(command, str):
        return None
    return command, SONNET if worker == "sonnet" else AGENT


def checks(config: Path | None = None) -> dict[str, tuple[str, str]]:
    """Every registered (command, agent) by project path. An unreadable file has none."""
    from adder.core.settings import user_file

    try:
        found = json.loads((config or user_file()).read_text(encoding="utf-8")).get("checks")
    except (OSError, ValueError, AttributeError):
        return {}
    known = {str(k): entry(v) for k, v in found.items()} if isinstance(found, dict) else {}
    return {k: v for k, v in known.items() if v}


def main_checkout(tree: Path) -> Path:
    """The repository a linked worktree belongs to, or `tree` itself.

    Believed only if that repository lists the worktree too. The `.git` file is in
    the tree, and one that pointed at another project of the user's would have that
    project's command run here.
    """
    with contextlib.suppress(OSError, ValueError):
        gitdir = (tree / (tree / ".git").read_text(encoding="utf-8").partition("gitdir:")[2].strip())
        gitdir = gitdir.resolve()
        listed = gitdir / (gitdir / "gitdir").read_text(encoding="utf-8").strip()
        if (gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git"
                and listed.resolve() == (tree / ".git").resolve()):
            return gitdir.parent.parent.parent
    return tree


def command_for(cwd: str, config: Path | None = None) -> tuple[str, Path, str] | None:
    """The check for the project holding `cwd`, the folder to run it in, and the agent it holds.

    Never looked for above the repository `cwd` is in: a clone or a submodule inside
    a registered project is another project.
    """
    known = checks(config)
    here = Path(cwd).resolve()
    tree = next((d for d in (here, *here.parents) if (d / ".git").exists()), None)
    main = main_checkout(tree) if tree else None
    for d in (here, *here.parents):
        # A worktree can be registered itself, or through the checkout it came from.
        for name in (d, main / d.relative_to(tree) if tree and main else d):
            if str(name) in known:
                command, agent = known[str(name)]
                return command, d, agent
        if d == tree:
            break
    return None


class CheckStoppedError(SystemExit):
    """The check was ended by a signal: a clean exit for a hook, and `signum` for others."""

    def __init__(self, signum: int) -> None:
        super().__init__(0)
        self.signum = signum


def run_check(command: str, root: Path, timeout: float = TIMEOUT_S) -> str:
    """"" if the command passed, else what to tell the worker.

    Without `PYTHONPATH`: the one here is adder's, and the user's own is gone by the
    time this runs. The output goes to a file and the whole process group is ended,
    so neither a suite that hangs nor a server it left running outlives this. Being
    in its own group, it also has to be ended by hand when this hook is.
    """
    started: list[subprocess.Popen] = []
    ended = []

    def end():
        for p in started:
            with contextlib.suppress(OSError):
                if os.name == "posix":
                    os.killpg(p.pid, signal.SIGKILL)
                else:
                    p.kill()

    def stopped(signum, _frame):
        # Never raises: that skipped the cleanup when it came during the cleanup.
        # Ending the check is what ends the wait for it.
        ended.append(signum)
        end()

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    ends = [getattr(signal, n) for n in ("SIGTERM", "SIGINT", "SIGHUP") if hasattr(signal, n)]
    ends = [s for s in ends if signal.getsignal(s) is not signal.SIG_IGN]   # as under `nohup`
    with tempfile.TemporaryFile() as out:
        # Before the check starts: one that began first outlived a hook ended just then.
        before = {s: signal.signal(s, stopped) for s in ends}
        code, said = None, ""
        try:
            started.append(subprocess.Popen(
                command, shell=True, cwd=root, env=env, stdout=out, stdin=subprocess.DEVNULL,
                stderr=subprocess.STDOUT, start_new_session=True))
            if ended:
                end()
            code = started[0].wait(timeout)
        except OSError as e:
            said = f"`{command}` could not be run: {e}"
        except subprocess.TimeoutExpired:
            said = f"`{command}` did not finish in {timeout:.0f} seconds."
        finally:
            end()
            for p in started:
                p.wait()
            for s, was in before.items():
                signal.signal(s, was)
        if ended:
            raise CheckStoppedError(ended[0])
        if said or code == 0:
            return said
        out.seek(max(0, out.seek(0, os.SEEK_END) - TAIL_CHARS))
        return f"`{command}` failed:\n{out.read().decode('utf-8', 'replace')}"


def answer(payload: dict, config: Path | None = None) -> dict | None:
    """What to print for one event, or None to say nothing."""
    event = payload.get("hook_event_name")
    if event == "SubagentStop" and payload.get("agent_type") not in (AGENT, SONNET):
        return None
    found = command_for(str(payload.get("cwd") or os.getcwd()), config)
    if found is None:
        return None
    command, root, agent = found
    if event == "SessionStart":
        return {"hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": BRIEF.format(agent=agent, command=command)}}
    if event != "SubagentStop":
        return None

    from adder.decide import guard
    from adder.decide.hooks.pretooluse_read_guard import context_key

    key = context_key(payload)
    state = guard.load_state(key)
    tries = state.shape_calls.get(AGENT, 0)
    owned_up = str(payload.get("last_assistant_message") or "").lstrip(" *`#\n").startswith(FAILED)
    if tries >= MAX_TRIES and owned_up:
        return None
    failed = run_check(command, root)
    # A worker that passes and is sent more work gets its tries back.
    state.shape_calls[AGENT] = tries + 1 if failed else 0
    if failed or tries:
        guard.save_state(key, state)
    if not failed:
        return None
    # A count that was not kept would send it back for ever.
    kept = guard.load_state(key).shape_calls.get(AGENT, 0) == tries + 1
    if not kept or tries >= MAX_TRIES + MAX_ASKS:
        return {"systemMessage": f"adder: {payload.get('agent_type')} finished while `{command}` still fails."}
    if tries >= MAX_TRIES:
        # Told once to admit it, a worker replied that the file was fixed, and its
        # reply is all the main model sees.
        return {"decision": "block", "reason": (
            f"`{command}` still fails, and your reply does not say so. Change nothing more. Reply "
            f"again, beginning with exactly `{FAILED}: ` and one sentence on what is still wrong.")}
    last = tries + 1 == MAX_TRIES
    return {"decision": "block", "reason": failed + (
        "\n\nThis is the last try. Fix the cause and run it yourself. If it still fails, begin "
        f"your reply with {FAILED}." if last else
        "\n\nFix the cause, without weakening a test, then finish.")}


def main(config: str | None = None) -> int:
    try:
        payload = json.load(sys.stdin)
        out = answer(payload, Path(config) if config else None) if isinstance(payload, dict) else None
    except Exception as e:             # a hook must never break the session
        print(f"adder worker-check: {e}", file=sys.stderr)
        return 0
    if out:
        print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:2]))     # another config file, for `adder trial`
