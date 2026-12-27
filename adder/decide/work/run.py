"""`adder work`: a subagent on the cheapest model you have that can do the task.

Claude Code can put a subagent on another model, so that is where adder's one large saving
lived, and nobody else could have it. This does the same from any terminal, and from inside
any agent that can run a command. It picks from the models that are really available, runs
the task in the current folder, and watches.

What it does about a wrong choice, because a ranking from public ratings is one often:

* A model that is stuck, or out of room, is stopped (`watch.py`) and the task goes to a
  better rated one, or to one with a bigger window.
* With `--check`, the work is not done until your command passes. If it fails, the next
  model gets the output.
* The second model is told what the first did, since its edits are still in the files.

It spends money: it starts an agent, on that agent's own account. adder itself opens no
connection. It never undoes an edit, so start from a clean tree if you may want to.

A worker reads the same project instructions as the agent that called it, including the
line that says to hand work to `adder work`. So a worker cannot start another.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from adder.core import native
from adder.core import settings as _settings
from adder.decide.hooks.worker_check import CheckStoppedError, command_for, run_check
from adder.decide.route.classify import Tier, classify
from adder.decide.route.select import _cache_rates
from adder.decide.work.available import Option, after, available, installed, ranked
from adder.decide.work.streams import RUNNERS, Billed, Said, Usage, events
from adder.decide.work.watch import Watch
from adder.pricing.catalog import Entry
from adder.pricing.providers import for_model

MAX_MODELS = 3
# Models that would not start at all, on top of those: an account that lacks one.
MAX_DEAD = 3
TIMEOUT_S = 1_800
# How long an agent that was asked to stop gets to do it.
GRACE_S = 5
INSIDE = "ADDER_WORK"
# What comes back to the calling agent is re-read on each of its turns.
REPLY_CHARS = 4_000

BRIEF = """You are doing one task for another agent, in the current directory. Finish it, then \
reply with what you changed and anything left undone, in a few sentences. Do not paste \
file contents. If a command is refused, do not repeat it.
{check}{before}
Task:
{task}"""

RULE = """## Handing work to a cheaper model

For a self-contained task, such as a search, a scoped edit or writing tests, run this
instead of doing it yourself:

    adder work{check} "<the task, with every path and detail it needs>"

It runs the task in this directory on the cheapest model available that can do it, and
moves to a better one if that one struggles. The worker cannot see this conversation. Read
its reply and check the change. Do small things yourself: handing over costs a turn."""


@dataclass
class Attempt:
    option: Option
    why: str = ""            # why it was taken away, or "" if it finished
    said: str = ""
    cost: float | None = None
    steps: int = 0
    started: bool = True     # False: it never did anything, so this was not a fair try
    full: bool = False
    capped: bool = False
    # It printed a record of its own, so it may have been billed, whatever `started` says.
    spoke: bool = False


def cost_of_usage(e: Entry, uses: list[Usage]) -> float | None:
    """List price of what one run used, or None if the agent reported no tokens."""
    if not any(u.fresh or u.cached or u.written or u.out for u in uses):
        return None
    total = 0.0
    for u in uses:
        at = e.at_prompt(u.context)
        read, write, _ = _cache_rates(at)
        hour = (at.inp or 0.0) * for_model(e.id or e.key, e.org).write_mult("1h") if u.hour else 0.0
        total += (u.fresh * (at.inp or 0.0) + u.cached * read
                  + (u.written - u.hour) * write + u.hour * hour
                  + u.out * (at.out or 0.0)) / 1e6
    return total


def _end(p: subprocess.Popen) -> None:
    """The agent and everything it started: asked first, then made to.

    Asked as Ctrl-C asks, which every one of them handles, because they keep their
    sessions in a database.
    """
    try:
        with contextlib.suppress(OSError):
            if os.name == "posix":
                os.killpg(p.pid, signal.SIGINT)
            else:
                p.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(GRACE_S)
    finally:
        # Also when this wait is itself interrupted, by a second Ctrl-C or SIGTERM.
        with contextlib.suppress(OSError):
            if os.name == "posix":
                os.killpg(p.pid, signal.SIGKILL)
            else:
                p.kill()


def _lines(p: subprocess.Popen) -> Iterator[str]:
    """What the agent prints, until it ends.

    Not until its output is closed: a server it started and left running holds that open. A
    finished run then waited out the time limit, was called unfinished and was paid for again.
    """
    got: queue.Queue[tuple[float, bytes]] = queue.Queue()

    def read() -> None:
        # As it comes, not by the line: the last one may never be given its end.
        with p.stdout or contextlib.nullcontext() as out:
            while out and (some := os.read(out.fileno(), 65_536)):
                got.put((time.monotonic(), some))
        got.put((0.0, b""))

    threading.Thread(target=read, daemon=True).start()
    ended, rest = 0.0, b""
    while True:
        if not ended and p.poll() is not None:
            ended = time.monotonic()
        try:
            came, some = got.get(timeout=0.2)
        except queue.Empty:
            if ended:
                break
            continue
        # By when it came, not by now: a long run's last words can wait a while to be read.
        if not some or (ended and came - ended > GRACE_S):
            break
        first, *more = some.split(b"\n")
        rest += first
        for part in more:
            yield rest.decode("utf-8", "replace")
            rest = part
    if rest:
        yield rest.decode("utf-8", "replace")


class _Stops:
    """Being told to stop, put off while an agent is being started.

    Between its start and the `try` that ends it, nothing would have.
    """

    def __init__(self) -> None:
        self.held: list[int] | None = None

    def __call__(self, signum: int, _frame: object = None) -> None:
        if self.held is None:
            raise SystemExit(128 + signum)
        self.held.append(signum)

    def hold(self) -> None:
        self.held = []

    def release(self) -> None:
        held, self.held = self.held, None
        if held:
            self(held[0])


_STOPS = _Stops()


def attempt(option: Option, prompt: str, *, check: str = "", allow_all: bool = False,
            timeout: float = TIMEOUT_S, cap: float | None = None) -> Attempt:
    """Run the task once on one model, and stop it if it struggles."""
    runner = RUNNERS[option.agent]
    out = Attempt(option)
    watch = Watch(option.entry.context)
    uses: dict[str, Usage] = {}
    calls: dict[str, str] = {}
    timed_out = threading.Event()
    with tempfile.TemporaryFile() as err:
        _STOPS.hold()
        try:
            p = subprocess.Popen(
                runner.command(option.model, prompt, check=check, allow_all=allow_all),
                stdout=subprocess.PIPE, stderr=err, stdin=subprocess.DEVNULL,
                env={**dict(runner.env), **os.environ, INSIDE: "1"},
                start_new_session=True)
        except (OSError, ValueError) as e:      # ValueError: a NUL in the task
            _STOPS.release()
            return Attempt(option, f"{runner.program} could not be started: {e}", started=False)

        def late() -> None:
            if p.poll() is None:
                timed_out.set()
                _end(p)

        clock = threading.Timer(timeout, late)
        tail, billed = "", None
        try:
            try:
                _STOPS.release()
            except SystemExit:
                if p.stdout:
                    p.stdout.close()        # nothing is going to read it now
                raise
            clock.start()
            for line in _lines(p):
                tail = line.strip() or tail
                out.spoke = out.spoke or line.lstrip().startswith("{")
                for ev in events(line, runner, calls):
                    if isinstance(ev, Usage):
                        key = ev.id or str(len(uses))
                        # One message, printed once per block: the fullest copy is the bill.
                        if key not in uses or ev.out >= uses[key].out:
                            uses[key] = ev
                    elif isinstance(ev, Billed):
                        billed = ev.usd
                    elif isinstance(ev, Said) and ev.text.strip():
                        out.said = ev.text.strip()
                    out.why = watch.see(ev)
                    if out.why:
                        break
                    if cap is not None and not runner.bills_last and (
                            cost_of_usage(option.entry, list(uses.values())) or 0) > cap:
                        out.why, out.capped = "it reached the --max-cost you set", True
                        break
                if out.why:
                    break
            if out.why:
                _end(p)
            code = p.wait()
        finally:
            # Also on Ctrl-C: it is in a group of its own, so the terminal does not end it.
            clock.cancel()
            _end(p)
            p.wait()
        out.cost = cost_of_usage(option.entry, list(uses.values()))
        if billed or out.cost is None:
            out.cost = billed           # a bill of nothing does not undo tokens it reported
        out.steps, out.full = watch.steps, watch.full
        if out.why:
            return out
        if timed_out.is_set():
            out.why = f"it had not finished after {timeout / 60:.0f} minutes"
        elif code or not (out.said or out.steps):
            err.seek(max(0, err.seek(0, os.SEEK_END) - 400))
            said = err.read().decode("utf-8", "replace").strip() or tail
            out.why = f"{runner.program} ended with code {code}: {said[-300:]}"
            out.started = bool(out.steps)
    return out


def work(task: str, options: list[Option], *, check: str = "", root: Path | None = None,
         max_models: int = MAX_MODELS, allow_all: bool = False, timeout: float = TIMEOUT_S,
         max_cost: float | None = None, say: Callable[[str], None] = lambda s: None,
         ) -> tuple[bool, list[Attempt]]:
    """Try models until one finishes, and passes `check` if there is one."""
    tried: list[Attempt] = []
    dead: list[Option] = []
    now: Option | None = options[0] if options else None
    before = ""
    while now is not None:
        say(f"running on {now.model} ({now.agent})")
        spent = sum(a.cost or 0.0 for a in tried)
        brief = BRIEF.format(
            task=task, before=before,
            check=f"`{check}` must pass when you finish.\n" if check else "")
        # What a check printed can hold a NUL, and no program can be given one.
        got = attempt(now, brief.replace("\0", ""),
            check=check, allow_all=allow_all, timeout=timeout,
            cap=None if max_cost is None else max_cost - spent)
        tried.append(got)
        failed = ""
        if not got.why:
            try:
                failed = run_check(check, root or Path.cwd()) if check else ""
            except CheckStoppedError as e:
                # Stopped during the check. That is a clean end for a hook, which is what
                # `run_check` was written for, and here it said the task was done.
                raise SystemExit(128 + e.signum) from None
            if not failed:
                return True, tried
            got.why = f"`{check}` still failed when it finished"
        say(f"{now.model}: {got.why}")
        if max_cost is not None and got.cost is None and (got.started or got.spoke):
            got.why += ". It reported no cost, so --max-cost allows no other model"
            break
        if got.capped or (max_cost is not None and sum(a.cost or 0.0 for a in tried) >= max_cost):
            break
        fair = [t for t in tried if t.started]
        if got.started:
            before = (f"Another model worked on this and was stopped: {got.why}. Its changes "
                      "are still in the files. Look at them before you build on them.\n"
                      + (failed + "\n" if failed else ""))
        else:
            dead.append(now)
        if len(fair) >= max_models or len(dead) > MAX_DEAD:
            break
        left = [o for o in options if o not in dead]
        now = (after(left, [t.option for t in fair], full=fair[-1].full,
                     last=len(fair) + 1 >= max_models) if fair
               else next(iter(left), None))
    return False, tried


@contextlib.contextmanager
def _ended_with_us() -> Iterator[None]:
    """Turn being told to stop into an exception, so the worker is ended too.

    An agent ends a command that outlives its own limit, and by default that ends this
    process on the spot: the worker, in a group of its own, went on working and spending.
    """
    # One that was already ignored, as a script's `&` and `nohup` do, stays ignored.
    before = {n: signal.signal(n, _STOPS) for n in
              (getattr(signal, x) for x in ("SIGTERM", "SIGHUP", "SIGINT") if hasattr(signal, x))
              if signal.getsignal(n) is not signal.SIG_IGN}
    try:
        yield
    finally:
        for n, was in before.items():
            signal.signal(n, was)


def _dollars(v: float | None) -> str:
    if v is None:
        return "cost not reported"
    return "under $0.0001" if v < 0.0001 else f"~${v:,.4f} at list price"


def _table(options: list[Option], out: list[str], limit: int) -> str:
    lines = [f"{'model':<44} {'run by':<12} {'arena':>6} {'agent':>6} {'redo':>5} {'$/task':>8} {'expected':>9}"]
    for o in options[:limit]:
        lines.append(f"{o.model[:44]:<44} {o.agent:<12} {o.rating:>6,.0f} "
                     f"{(f'{o.entry.agent.score:+.2f}' if o.entry.agent else '-'):>6} {o.p_fail:>5.0%} "
                     f"{o.run:>8.4f} {o.expected:>9.4f}")
    if len(options) > limit:
        lines.append(f"... and {len(options) - limit} more (--limit)")
    lines += ["", "agent:    Agent Arena score, from real agent sessions. Shown, not used in the order.",
              "redo:     modelled chance the work has to be done again on the best model here.",
              "expected: $/task plus that chance times the best model's price. Both are",
              "          estimates from Arena ratings and list prices, for ordering only."]
    notes = sorted({f"{o.model}: {o.note}" for o in options[:limit] if o.note})
    lines += [f"  ! {n}" for n in notes]
    if out:
        lines += ["", f"left out ({len(out)}):", *[f"  {x}" for x in out[:limit]]]
        if len(out) > limit:
            lines.append(f"  ... and {len(out) - limit} more")
    return "\n".join(lines)


def _json_option(o: Option) -> dict:
    return {"model": o.model, "agent": o.agent, "id": o.entry.id, "rating": o.rating,
            "p_fail": round(o.p_fail, 3), "run": round(o.run, 6),
            "expected": round(o.expected, 6), "context": o.entry.context, "note": o.note}


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="adder work",
        description="run a task on the cheapest good model your agents can use, and move "
                    "it to a better one if it struggles. Spends money on that agent's account")
    ap.add_argument("task", nargs="*", help="what to do, with every detail the worker needs")
    ap.add_argument("--check", default=None, metavar="COMMAND",
                    help="the work is done only when this passes, e.g. 'pytest -q'. "
                         "Default: the one `adder auto on --check` holds for this project")
    ap.add_argument("--models", default=None, metavar="LIST",
                    help="only these, comma-separated (the `models` setting)")
    ap.add_argument("--agent", default="", help="only this agent: " + ", ".join(RUNNERS))
    ap.add_argument("--tier", choices=[t.name for t in Tier], default=None,
                    help="how hard the task is, instead of guessing from its text")
    ap.add_argument("--max-models", type=int, default=MAX_MODELS)
    ap.add_argument("--max-cost", type=float, default=None, metavar="USD",
                    help="stop here. Codex and Goose report tokens only at the end, and "
                         "Copilot CLI not at all: those are not stopped part-way, and no "
                         "other model follows one whose cost is unknown")
    ap.add_argument("--timeout", type=float, default=TIMEOUT_S / 60, metavar="MINUTES",
                    help="for each model (default: 30)")
    ap.add_argument("--allow-all", action="store_true",
                    help="let the worker run any command without asking. Without it, it may "
                         "edit files and run --check, where the agent can tell them apart")
    ap.add_argument("--list", action="store_true",
                    help="show the models it would choose from, in order, and run nothing")
    ap.add_argument("--print-rule", action="store_true",
                    help="print a paragraph for AGENTS.md that tells your agent to use this")
    ap.add_argument("--limit", type=int, default=15)
    ap.add_argument("--json", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _parser()
    a = ap.parse_args(argv)
    if a.print_rule:
        print(RULE.format(check=f' --check "{a.check}"' if a.check else ""))
        return 0
    if os.environ.get(INSIDE) and not a.list:
        print("adder work: this is already a worker. Do the task yourself.", file=sys.stderr)
        return 2
    task = " ".join(a.task).strip()
    if not task and not a.list:
        ap.error("give a task, or --list")
    if a.max_models < 1 or a.timeout <= 0 or (a.max_cost is not None and a.max_cost <= 0):
        ap.error("--max-models, --timeout and --max-cost must be above zero")
    agent = native.canonical(a.agent) or a.agent
    if agent and agent not in RUNNERS:
        ap.error(f"--agent must be one of: {', '.join(RUNNERS)}")
    runners = installed(agent)
    if not runners:
        print(f"adder work: {agent or 'none of ' + ', '.join(RUNNERS)} is on your PATH.",
              file=sys.stderr)
        return 2

    check, root = a.check or "", Path.cwd()
    if a.check is None and (found := command_for(str(root))):
        check, root = found[0], found[1]
    tier = Tier[a.tier] if a.tier else classify(task).tier if task else Tier.T1
    named = a.models if a.models is not None else str(_settings.get("models") or "")
    pairs, lost = available(runners, named)
    options, out = ranked(pairs, tier)
    out = [f"{n}: no installed agent lists it" for n in lost] + out
    if a.list:
        if a.json:
            print(json.dumps({"tier": tier.name, "options": [_json_option(o) for o in options],
                              "left_out": out}, indent=1))
        else:
            print(f"task tier {tier.name}  |  {'checked by ' + check if check else 'no check'}\n")
            print(_table(options, out, max(1, a.limit)))
        return 0 if options else 1
    if not options:
        print("adder work: no model you can use has both a price and an Arena rating.",
              file=sys.stderr)
        for x in out[:5]:
            print(f"  {x}", file=sys.stderr)
        print("Try `adder models refresh`, or name some with --models.", file=sys.stderr)
        return 2

    with _ended_with_us():
        ok, tried = work(task, options, check=check, root=root, max_models=a.max_models,
                         allow_all=a.allow_all, timeout=a.timeout * 60, max_cost=a.max_cost,
                         say=lambda s: print(f"adder work: {s}", file=sys.stderr, flush=True))
    # One that never got going counts too, if it may have been billed.
    costs = [t.cost for t in tried if t.started or t.spoke or t.cost is not None]
    total = None if not costs or None in costs else sum(c or 0.0 for c in costs)
    if a.json:
        print(json.dumps({"ok": ok, "checked": bool(check), "cost": total, "attempts": [
            {**_json_option(t.option), "stopped": t.why, "cost": t.cost, "steps": t.steps,
             "started": t.started} for t in tried], "reply": tried[-1].said}, indent=1))
        return 0 if ok else 1
    if tried[-1].said:
        print(tried[-1].said[:REPLY_CHARS] + "\n")
    state = ((f"finished, and `{check}` passes" if check else "finished, not checked") if ok
             else "NOT DONE. Its edits are still in the files")
    print(f"[adder] {state}. {_dollars(total).capitalize()}.")
    for t in tried:
        print(f"  {t.option.model} ({t.option.agent}): {t.why or 'finished'}  {_dollars(t.cost)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
