"""What an agent session actually is: mostly speculation, and priced as such.

The framing this report takes seriously
---------------------------------------
Every other view here treats a session as a sequence of billable turns. That is
true and it is not useful, because it describes the *bill* rather than the
*behaviour* that produced it. An agent working on a task does not execute a
plan. It speculates: it fires a burst of probes at the codebase, most of which
are wrong or redundant, keeps what survives, and repeats. The turns are a
by-product of that search.

Reading a session that way turns four properties of the search into things you
can measure off local disk, and each one is a lever with a dollar sign:

* **Scale** -- how many probes per unit of progress, and how many run in
  parallel. High scale is not waste on its own; it is what makes the search
  work at all. It only becomes waste when the next three go wrong.
* **Heterogeneity** -- the mix of exploration, solution formulation, and
  validation. A session that is 90% exploration has not started; one that is
  90% validation is thrashing on a fix that does not hold.
* **Redundancy** -- the share of probes that repeat one already made. This is
  the expensive one, and it is invisible in every per-turn view: re-reading the
  same file for the sixth time costs almost nothing on the turn that does it
  and then gets re-read as prefix on every turn afterwards.
* **Steerability** -- how much a single human sentence collapses the search.
  If a hint cuts probe volume in half, the cheapest intervention available is
  not a smaller model, it is a better first message.

Why redundancy is the number to look at first
---------------------------------------------
It is measurable exactly (two probes with the same tool, the same target and the
same result are the same probe), and unlike the other three it has no upside:
that answer had already been paid for once.

The dollars attached to it use the same rule as `adder tools`: the measured
accumulated re-read pool from `debt.decompose_read_cost`, apportioned by share
of context growth. So the figure is bounded by money that was really spent and
can never exceed it. It is not a projection of what redundancy "could" cost.

What this does not measure
--------------------------
Whether a probe was *useful*. A read that returns nothing surprising still had
to happen; an agent cannot know the file was irrelevant until it looks. Nothing
here should be read as "this probe was waste" except in the redundancy section,
where the second probe brought back what the first one had.

Steerability is observational, not an experiment. It compares probe volume
before and after a human turn in sessions that had one. Sessions where a human
interrupts are not a random sample -- people interrupt when the agent is
visibly floundering, which is exactly when probe volume was about to fall
anyway. The report says so where it prints the number, and the honest version
of the experiment is `adder ab`.
"""

from __future__ import annotations

import argparse
import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

from adder.core.filters import root_of as _root_of
from adder.core.scan import COPY, Reader, read_records
from adder.core.shapes import segments
from adder.core.trace import DEFAULT_ROOT, as_prompt, load_sessions, queued_by, typed_record
from adder.measure.argtypes import positive_int
from adder.util import render
from adder.util.records import mapping
from adder.util.stats import bootstrap_ci, mean, median, quantile, share
from adder.util.text import est_tokens, flatten_text

# Which phase of the search a tool call belongs to. The split is coarse on
# purpose: finer categories would need to know what the call was *for*, which
# the transcript does not record, and a confident wrong phase label is worse
# than a coarse right one.
EXPLORE = "explore"
FORMULATE = "formulate"
VALIDATE = "validate"
OTHER = "other commands"
PHASES = (EXPLORE, FORMULATE, VALIDATE, OTHER)

PHASE_OF: dict[str, str] = {
    "Read": EXPLORE,
    "Grep": EXPLORE,
    "Glob": EXPLORE,
    "WebFetch": EXPLORE,
    "WebSearch": EXPLORE,
    "NotebookRead": EXPLORE,
    "Task": EXPLORE,          # delegated exploration is still exploration
    "Edit": FORMULATE,
    "Write": FORMULATE,
    "NotebookEdit": FORMULATE,
    "MultiEdit": FORMULATE,
}

# A `Bash` call is the ambiguous one: it is validation when it runs tests and
# exploration when it lists a directory. Classified by the programs it runs. This looked
# for `test` or `build` anywhere in the text, a path included, and called whatever it did
# not know validation: 67% of all calls, on a history where it is 4%.
_CHECKERS = frozenset({"pytest", "ruff", "mypy", "pyright", "tsc", "tox", "eslint", "jest",
                       "vitest", "shellcheck", "unittest"})
_TARGETS = frozenset({"test", "tests", "t", "check", "lint", "build", "typecheck", "verify",
                      "vet", "clippy", "compile"})
_BUILDERS = frozenset({"npm", "yarn", "pnpm", "bun", "go", "cargo", "make", "just", "mvn", "mvnw",
                       "gradle", "gradlew", "swift", "dotnet"})
# These run the program named after them.
_LAUNCHERS = frozenset({"uv", "uvx", "poetry", "npx", "bunx", "timeout", "nice", "env",
                        "coverage"})
_TEST_FILE = re.compile(r"(?:.*/)?(?:test_[^/]*|[^/]*_test|run_tests?)\.py")
_LOOKERS = frozenset({"ls", "cat", "head", "tail", "find", "grep", "rg", "wc", "tree", "pwd",
                      "which", "sed", "awk", "jq", "stat", "du", "diff"})
_GIT_LOOKS = frozenset({"log", "status", "diff", "show", "blame", "branch", "ls-files"})
_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")
_TO_FILE = re.compile(r"(?:[^0-9>&=-]|[^\s0-9>][0-9]+|(?:^|\s)[1&]|^)>{1,2}\s*(?!/dev/null|[&>])\S")
_VALUED = frozenset({"-C", "-c", "-f", "-n", "-p", "--prefix", "--with", "--directory",
                     "--project", "--cwd", "--extra", "--group",
                     "--source"})
_BRANCH_LISTS = ("--list", "-l", "--merged", "--no-merged", "--contains", "--no-contains",
                  "--sort", "--format")


def _bare(args: list[str]) -> list[str]:
    """`args` from the subcommand on: `-C dir` and other options before it dropped."""
    while args and args[0].startswith(("-", "+")):
        args = args[2 if args[0] in _VALUED else 1:]
    return args


def _launched(prog: str, args: list[str]) -> tuple[str, list[str]]:
    """The program a launcher such as `uv run` or `timeout 60` runs, or this one."""
    while prog in _LAUNCHERS or prog[:1].isdigit() or "=" in prog:
        while prog == "timeout" and args[:1] in (
                ["-s"], ["-k"], ["--signal"], ["--kill-after"]):
            args = args[2:]
        args = _bare(args)
        args = _bare(args[1:]) if args[:1] == ["run"] else args
        if not args:
            return "", []
        prog, args = args[0].rsplit("/", 1)[-1], args[1:]
    return prog, args


def _checks(prog: str, args: list[str]) -> bool:
    """Does this program check work?"""
    if re.fullmatch(r"python[\d.]*", prog):
        if _TEST_FILE.fullmatch("".join(_bare(args)[:1])) and "-m" not in args:
            return True
        at = args.index("-m") if "-m" in args else 0
        # Not one after a script's name or `-c`, which is that program's own.
        return (at or args[:1] == ["-m"]) and args[0].startswith("-") and (
            "-c" not in args[:at] and "".join(args[at + 1:at + 2]) in _CHECKERS)
    if prog in _BUILDERS:
        args = _bare(args)
        if prog in ("make", "just", "mvn", "mvnw", "gradle", "gradlew"):
            named = args
        else:
            named = args[1:2] if args[:1] in (["run"], ["exec"]) else args[:1]
        return any(re.split("[:-]", a)[0] in _TARGETS or a in _CHECKERS for a in named)
    return prog in _CHECKERS or (prog == "node" and args[:1] == ["--test"])


def _looks(prog: str, args: list[str]) -> bool:
    if _TO_FILE.search(_QUOTED.sub("_", " ".join(args))):
        return False
    if prog == "git":
        args = _bare(args)
        # `git branch NAME`, and anything it is told to delete or rename, is a change.
        return args[:1] != [] and args[0] in _GIT_LOOKS and (args[0] != "branch" or all(
            a in ("-a", "-r", "-v", "-vv", "--all", "--show-current") for a in args[1:])
            or (any(a.startswith(_BRANCH_LISTS) for a in args[1:])
                and not any(re.match(r"-[dDmMcCf]|--(delete|move|copy|force)", a)
                            for a in args[1:])))
    if prog == "sed":
        return not any(re.match(r"-[nErsuz]*i|--in-place", a) for a in args)
    if prog == "find":
        return "-delete" not in args and all(
            run in _LOOKERS for a, run in pairwise(args) if a in ("-exec", "-execdir"))
    return prog in _LOOKERS


def _phase_of_command(command: str) -> str:
    found = OTHER
    for prog, args in segments(command):
        prog, args = _launched(prog.strip("()"), [a.rstrip(")") for a in args])
        if _checks(prog, args):
            return VALIDATE
        found = EXPLORE if _looks(prog, args) else found
    return found


def phase_of(tool: str, target: str) -> str:
    """Which phase this probe belongs to. Unknown tools count as exploration."""
    return _phase_of_command(target) if tool == "Bash" else PHASE_OF.get(tool, EXPLORE)


def _aim(inp: dict) -> str:
    if isinstance(inp, dict):
        for key in ("file_path", "notebook_path", "path", "url", "command",
                    "pattern", "query", "description", "prompt"):
            v = inp.get(key)
            if isinstance(v, str) and v.strip():
                return " ".join(v.split())
    return ""


def target_of(tool: str, inp: dict) -> str:
    """The thing a probe was aimed at, normalised so repeats compare equal.

    Two `Read`s of the same path are the same probe even if one passed an
    offset, because the expensive part -- the result landing in context and
    being re-read on every later turn -- happened both times. A `Bash` is
    identified by its whole command line: `pytest -x tests/test_a.py` and
    `pytest -x tests/test_b.py` are genuinely different probes.

    This is the head of it, to show. `Probe.asked` tells two apart: commands that open
    with the same long `cd` were taken for one, asked a thousand times.
    """
    return _aim(inp)[:200]


@dataclass
class Probe:
    """One tool call, with what it aimed at and what it dragged back."""

    session: str
    tool: str
    target: str
    phase: str
    turn_index: int
    sidechain: bool
    result_tokens: int = 0
    asked: int = 0      # a hash of the whole question
    answer: int = 0     # and of what came back


@dataclass
class Scan:
    """Every probe in the window, plus the human turns that steered them."""

    probes: list[Probe] = field(default_factory=list)
    files: int = 0
    unsaid: int = 0     # messages sent mid-run with no record of who sent them
    # session -> sorted turn indices at which a human said something that was
    # not a tool result. The steer points.
    steers: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    assistant_turns: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    # The ordinals of the conversation's own turns, which share a count with its subagents'.
    main_turns: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))

    @property
    def n(self) -> int:
        return len(self.probes)

    @property
    def result_tokens(self) -> int:
        return sum(p.result_tokens for p in self.probes)


def scan(root: Path | str = DEFAULT_ROOT, *, window=None) -> Scan:
    """Walk the transcripts once, pulling probes, their results, and steers.

    A separate pass from `trace.iter_file` on purpose: that one deduplicates by
    `message.id` because it is pricing turns, and deduplication is exactly wrong
    for the **probes**. Two content blocks in one message are two probes fired
    in parallel, and collapsing them would erase the fan-out this report is
    trying to measure.

    The **turn count** is the opposite case, and conflating the two was a bug.
    Claude Code writes one record per content block, so counting a turn per
    record inflated `assistant_turns` 1.74x here -- 50,145 records against
    28,784 real turns, almost exactly the 1.78x that `trace.iter_file` exists to
    undo. `fan_out` divides probes by that number, so probes-per-turn came out
    42% low. The turn ordinal was per-*file* as well, so two files sharing a
    session id collided and `max_in_one_turn` reported 103 parallel probes that
    were never in the same turn.

    So: probes are deduplicated only by their own **block id**, which keeps the
    fan-out (two blocks in one message are two ids, and two probes) while
    dropping a replay (the same block id restated in a resumed session's new
    transcript is one probe seen twice). Turns are counted per `message.id`,
    per session -- and both of those sets, and the pending map, live for the
    whole scan rather than per file, because a resumed session is two files and
    a sidechain answers a call issued in another one.

    A **steer** is a prompt somebody typed. This had its own rule, which also took a
    script's prompt, a notification and a compaction's summary for one.
    """
    return read_records(root, [_reader()], window=window)[0]


def _reader() -> Reader:
    sift = _Sift()
    while (got := (yield False)) is not None:
        path, rec = got
        if rec is None:
            sift.out.files += 1
        elif not rec[COPY]:
            if queued_by(rec) == "":
                sift.unsaid.add(str(rec["attachment"].get("source_uuid") or rec.get("uuid") or ""))
            sift.record(as_prompt(rec), path)
    sift.out.unsaid = len(sift.unsaid - sift.on_record)
    return sift.out


class _Sift:
    """The probes, turns and steers in the records, one at a time."""

    def __init__(self) -> None:
        self.out = Scan()
        self.pending: dict[str, Probe] = {}
        self.seen_msg: set[tuple[str, str]] = set()
        self.seen_probe: set[str] = set()
        self.said: set[str] = set()
        self.on_record: set[str] = set()    # every `user` record, typed or not
        self.unsaid: set[str] = set()       # messages sent mid-run, by nobody they name

    def record(self, rec: dict, path: Path) -> None:
        session = str(rec.get("sessionId") or path.stem)
        msg = mapping(rec, "message")
        content = msg.get("content")
        blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []
        if rec.get("type") == "assistant":
            turn = self.turn(session, str(msg.get("id") or ""), bool(rec.get("isSidechain")))
            for b in blocks:
                if b.get("type") == "tool_use":
                    self.probe(b, session, turn, bool(rec.get("isSidechain")))
        elif rec.get("type") == "user":
            uid = str(rec.get("uuid") or "")
            self.on_record.add(uid)
            if typed_record(rec, unlabelled=True) and not (uid and uid in self.said):
                self.said.add(uid)
                # The turn this steer follows, in the same per-session
                # ordinal the probes carry.
                self.out.steers[session].append(self.out.assistant_turns.get(session, 0))
            for b in blocks:
                if b.get("type") == "tool_result":
                    self.answer(b)

    def turn(self, session: str, mid: str, sidechain: bool) -> int:
        """The ordinal of the turn this record belongs to.

        One turn per message, however many records carry it. The ordinal is the
        session's running turn count, so every probe fired in the same message shares it
        and `max_in_one_turn` measures fan-out rather than record layout.
        """
        turns = self.out.assistant_turns
        if not mid or (session, mid) not in self.seen_msg:
            self.seen_msg.add((session, mid))
            turns[session] += 1
            if not sidechain:
                self.out.main_turns[session].append(turns[session])
        return turns[session]

    def probe(self, b: dict, session: str, turn: int, sidechain: bool) -> None:
        tool, uid = str(b.get("name") or ""), str(b.get("id") or "")
        if not tool or (uid and uid in self.seen_probe):
            return                      # a replay, not a second probe
        self.seen_probe.add(uid)
        inp = b.get("input") if isinstance(b.get("input"), dict) else {}
        probe = Probe(
            session=session, tool=tool, target=target_of(tool, inp),
            phase=phase_of(tool, str(inp.get("command") or "")),
            turn_index=turn, sidechain=sidechain,
            # Six edits of one file are six questions, and so are two patterns
            # searched for in it. A `Bash` description is only a remark.
            asked=hash(_aim(inp) if tool in ("Read", "Bash")
                       else json.dumps(inp, sort_keys=True)))
        self.out.probes.append(probe)
        if uid:
            self.pending[uid] = probe

    def answer(self, b: dict) -> None:
        probe = self.pending.pop(str(b.get("tool_use_id") or ""), None)
        if probe is not None:
            text = flatten_text(b.get("content"))
            probe.result_tokens, probe.answer = est_tokens(text), hash(text)


# --- the four properties ---------------------------------------------------

@dataclass
class Redundancy:
    """Repeats, and what fraction of the re-read bill they account for.

    `repeats` were asked before. `repeat_tokens` are only those that got an answer already
    given: tests run again after an edit, or a file read again once it has changed, are
    the same question and not a waste. Pricing every repeat put $2,425 on one history.
    """

    probes: int = 0
    distinct: int = 0
    repeats: int = 0
    same: int = 0                # of `repeats`, those with an answer already given
    repeat_tokens: int = 0
    total_tokens: int = 0
    worst: list[tuple[str, int, int]] = field(default_factory=list)

    @property
    def rate(self) -> float:
        return share(self.repeats, self.probes)

    @property
    def token_rate(self) -> float:
        return share(self.repeat_tokens, self.total_tokens)


def redundancy(sc: Scan, *, top: int = 8) -> Redundancy:
    """How much of the search was a probe already made.

    Scoped per session. The same file read in two different sessions is not a
    repeat -- the second session has its own context and genuinely has to look.
    Only a repeat *within* one context is paying twice for one answer.
    """
    seen: set[tuple[str, str, int]] = set()
    given: set[tuple[str, str, int, int]] = set()
    name: dict[tuple[str, str, int], str] = {}
    counts: Counter[tuple[str, str, int]] = Counter()
    tokens: Counter[tuple[str, str, int]] = Counter()
    rep = Redundancy(probes=sc.n, total_tokens=sc.result_tokens)
    for p in sc.probes:
        if not p.target:
            continue
        key = (p.session, p.tool, p.asked)
        # A command can hold terminal escapes, or half a character that will not print.
        name[key] = "".join(c if c.isprintable() else " " for c in f"{p.tool} {p.target}")
        rep.repeats += key in seen
        seen.add(key)
        if p.result_tokens:
            if (*key, p.answer) in given:
                rep.same += 1
                rep.repeat_tokens += p.result_tokens
                counts[key] += 1
                tokens[key] += p.result_tokens
            given.add((*key, p.answer))
    rep.distinct = len(seen)
    worst = sorted(
        ((k, c, tokens[k]) for k, c in counts.items()),
        key=lambda kv: -kv[2],
    )[:top]
    rep.worst = [(name[k], c, t) for k, c, t in worst]
    return rep


def phase_mix(sc: Scan) -> dict[str, float]:
    """Share of probes in each phase. Sums to 1.0, or is empty."""
    counts = Counter(p.phase for p in sc.probes)
    total = sum(counts.values())
    return {ph: share(counts.get(ph, 0), total) for ph in PHASES} if total else {}


def phase_interleaving(sc: Scan) -> float:
    """How much the phases overlap rather than run in sequence, 0 to 1.

    Measured as the rate at which consecutive probes in a session change phase.
    A session that explored, then wrote, then tested scores near 0. One that
    interleaves all three -- which is what agent traces actually look like --
    scores high. It matters because a serialised trace can be cached and
    batched, and an interleaved one cannot.
    """
    by_session: dict[str, list[str]] = defaultdict(list)
    for p in sc.probes:
        by_session[p.session].append(p.phase)
    switches = comparisons = 0
    for phases in by_session.values():
        for a, b in pairwise(phases):
            comparisons += 1
            switches += a != b
    return share(switches, comparisons)


def fan_out(sc: Scan) -> dict[str, float]:
    """Probes per assistant turn, and the share that ran inside a subagent."""
    per_turn: list[float] = []
    by_session: Counter[str] = Counter(p.session for p in sc.probes)
    for session, count in by_session.items():
        turns = sc.assistant_turns.get(session, 0)
        if turns:
            per_turn.append(count / turns)
    parallel = Counter((p.session, p.turn_index) for p in sc.probes)
    return {
        "per_turn_median": median(per_turn),
        "per_turn_p90": quantile(per_turn, 0.9),
        "max_in_one_turn": float(max(parallel.values())) if parallel else 0.0,
        "sidechain_share": share(sum(1 for p in sc.probes if p.sidechain), sc.n),
        "sessions": float(len(by_session)),
    }


# Steers that did nothing were given an effect 11% of the time at ten sessions, 8% at
# twenty and 4% at sixty, where a 95% interval should be wrong 5% of the time.
MIN_STEERED = 30


@dataclass
class Steer:
    """Probe volume either side of a human interjection."""

    before: float = 0.0
    after: float = 0.0
    usual: float = 0.0      # the fall in the same sessions where nobody spoke
    net: float = 0.0        # the fall beyond that, a session counting once
    n: int = 0
    sessions: int = 0
    ci: tuple[float, float] = (0.0, 0.0)

    @property
    def reduction(self) -> float:
        return (self.before - self.after) / self.before if self.before > 0 else 0.0

    @property
    def measured(self) -> bool:
        """False when there were too few steered sessions to say anything."""
        return self.sessions >= MIN_STEERED


def steerability(sc: Scan, *, span: int = 3) -> Steer:
    """Probes per turn in the `span` turns before a steer, versus after.

    Only a prompt that came while the agent was working, with `span` of the
    conversation's own turns on each side. Any other follows a turn that ended without a
    call, or opens the session, so what came after it was always busier.

    That condition makes a change by itself: the turn before is known to be busy, and the
    one after is not. So each steer is set against the gaps around it that meet it with
    no prompt in them, and `ci` is over what is left. Without that, probes drawn
    at random came out as a steer cutting them.

    `ci` is over sessions, since the steers in one share its comparison. Taken over
    steers, eight that did nothing in one short session looked real one time in six.
    """
    by_session: dict[str, Counter[int]] = defaultdict(Counter)
    for p in sc.probes:
        by_session[p.session][p.turn_index] += 1

    befores: list[float] = []
    afters: list[float] = []
    usual: list[float] = []
    net: list[float] = []
    for session, turns in sc.steers.items():
        main = sc.main_turns.get(session, [])
        n = [by_session[session][i] for i in main]
        # Messages typed one after another, with no turn between, are one steer.
        steered = {bisect_right(main, t) for t in turns}
        gaps = {at: (mean(n[at - span:at]), mean(n[at:at + span]))
                for at in range(span, len(n) - span + 1) if n[at - 1]}
        alone = {at: was - then for at, (was, then) in gaps.items()
                 if not any(abs(at - s) < span for s in steered)}
        beyond: list[float] = []
        for at in sorted(steered & gaps.keys()):
            # Only the gaps nearby: an agent calls less, or more, as a session goes on.
            near = [alone[i] for i in range(at - 5 * span, at + 5 * span + 1) if i in alone]
            if not near:
                continue
            was, then = gaps[at]
            befores.append(was)
            afters.append(then)
            usual.append(mean(near))
            beyond.append(was - then - usual[-1])
        if beyond:
            net.append(mean(beyond))
    st = Steer(before=mean(befores), after=mean(afters), usual=mean(usual), net=mean(net),
               n=len(befores), sessions=len(net))
    if net:
        st.ci = bootstrap_ci(net)
    return st


def redundancy_cost(rep: Redundancy, sessions, on=None) -> float:
    """USD of measured re-read spend attributable to duplicate probe results.

    Bounded by the same accumulated pool `adder tools` apportions, and scaled by
    the duplicate share of *all* context growth -- assistant output included.
    Leaving output out of that denominator is the arithmetic error that once
    tripled every attributed figure in the tools report; it is not repeated
    here.
    """
    if not sessions or not rep.repeat_tokens:
        return 0.0
    from adder.measure.spend.debt import decompose_read_cost
    from adder.measure.window.tools import billed_output

    _, _, accumulated = decompose_read_cost(sessions, on)
    growth = rep.total_tokens + billed_output(sessions)
    return accumulated * share(rep.repeat_tokens, growth)


# --- report ----------------------------------------------------------------

def report(root: Path | str = DEFAULT_ROOT, *, window=None, sessions=None,
           top: int = 8, on=None) -> str:
    sc = scan(root, window=window)
    if not sc.n:
        return "  No tool calls found. Nothing to characterise."
    # See `Window.ignores_model`: a probe is a tool_use block and carries no
    # model, so a model filter cannot reach this scan.
    note = ("  note: --model-filter is not applied here — a tool call carries "
            "no model"
            if window is not None and getattr(window, "ignores_model", False)
            else "")

    rep = redundancy(sc, top=top)
    mix = phase_mix(sc)
    fan = fan_out(sc)
    st = steerability(sc)
    if sessions is None:
        sessions = load_sessions(root)
    dollars = redundancy_cost(rep, sessions, on)

    out: list[str] = []
    out += render.heading("agentic speculation — what the search cost", rule="=")
    out.append(f"  {sc.n:,} probes across {int(fan['sessions']):,} sessions "
               f"({sc.files:,} transcripts)")
    if note:
        out.append(note)
    out.append("")

    out += render.heading("scale")
    out.append(render.kv("probes per turn",
                         f"median {fan['per_turn_median']:.1f}, "
                         f"p90 {fan['per_turn_p90']:.1f}"))
    out.append(render.kv("widest single turn", f"{int(fan['max_in_one_turn'])} probes"))
    out.append(render.kv("run in a subagent", render.pct(fan["sidechain_share"])))

    out.append("")
    out += render.heading("heterogeneity")
    for ph in PHASES:
        out.append(render.kv(ph, render.bar(mix.get(ph, 0.0), 24) + " " +
                             render.pct(mix.get(ph, 0.0))))
    interleave = phase_interleaving(sc)
    out.append(render.kv("phase switches", render.pct(interleave) +
                         " of consecutive probes"))
    if interleave > 0.5:
        out += render.wrap(
            "The phases interleave rather than run in sequence, which is the "
            "normal shape and the reason a session's context never settles: "
            "every switch pulls in a different kind of content.")

    out.append("")
    out += render.heading("redundancy")
    out.append(render.kv("repeated probes",
                         f"{rep.repeats:,} of {rep.probes:,}  "
                         f"({render.pct(rep.rate)})"))
    out.append(render.kv("distinct targets", f"{rep.distinct:,}"))
    out.append(render.kv("same answer again", f"{rep.same:,} of those"))
    out.append(render.kv("duplicate volume",
                         f"{render.tokens(rep.repeat_tokens)} "
                         f"({render.pct(rep.token_rate)} of all results)"))
    if dollars > 0:
        out.append(render.kv("cost of repeats", f"{render.money(dollars)}, estimated"))
        out += render.wrap(
            "Estimated by its share of what grew the context. It includes what a subagent asked again, and what was asked again after a "
            "compaction dropped it. `adder savings` prices only what was still in context.")
    if rep.worst:
        out.append("")
        out += render.table(
            [[name[:56], f"{count}x", render.tokens(tok)] for name, count, tok in rep.worst],
            ["same answer again", "times", "tokens"],
            align="<>>",
        )

    out.append("")
    out += render.heading("steerability")
    if st.measured:
        lo, hi = st.ci
        out.append(render.kv("probes/turn before", f"{st.before:.2f}"))
        out.append(render.kv("probes/turn after", f"{st.after:.2f}"))
        out.append(render.kv("fall with no steer", f"{st.usual:+.2f}"))
        out.append(render.kv("fall beyond that", f"{st.net:+.2f} [{lo:+.2f}, {hi:+.2f}] over "
                                                 f"{st.n} steers in {st.sessions} sessions"))
        if lo > 0:
            out += render.wrap(
                "A human sentence measurably collapses the search. That is the "
                "cheapest lever in this report and it needs no configuration.")
        else:
            out += render.wrap(
                "Agents made more calls after a steer, not fewer." if hi < 0 else
                "No measured change in probe volume around a steer: the "
                "interval spans zero.")
    else:
        out.append(f"  Only {st.n} steers, in {st.sessions} sessions — too few to measure.")
    if sc.unsaid:
        out.append(f"  Left out: {sc.unsaid:,} message{'s' * (sc.unsaid != 1)} sent mid-run "
                   "with no record of who sent it.")
    out += render.wrap(
        "OBSERVATIONAL: people interrupt when an agent is visibly floundering, "
        "which is when probe volume was likely to fall anyway. Each is set against "
        "the turns near it, which allows for a session slowing down, but only partly. "
        "This is a correlation. `adder ab` is the controlled version.")
    return "\n".join(out)


def to_json(root: Path | str = DEFAULT_ROOT, *, window=None, sessions=None,
            on=None) -> dict:
    sc = scan(root, window=window)
    rep = redundancy(sc)
    fan = fan_out(sc)
    st = steerability(sc)
    if sessions is None:
        sessions = load_sessions(root)
    return {
        "probes": sc.n,
        "transcripts": sc.files,
        "scale": fan,
        "heterogeneity": {
            "mix": phase_mix(sc),
            "phase_switch_rate": phase_interleaving(sc),
        },
        "redundancy": {
            "repeats": rep.repeats,
            "same_answer": rep.same,
            "distinct": rep.distinct,
            "rate": rep.rate,
            "duplicate_tokens": rep.repeat_tokens,
            "token_rate": rep.token_rate,
            "measured_cost_usd": redundancy_cost(rep, sessions, on),
        },
        "steerability": {
            "before": st.before,
            "after": st.after,
            "fall_without_a_steer": st.usual,
            "beyond_that": st.net,
            "steers": st.n,
            "messages_of_unknown_sender": sc.unsaid,
            "sessions": st.sessions,
            "ci95": list(st.ci),
            "measured": st.measured,
            "observational": True,
        },
    }


def main(argv: list[str] | None = None) -> int:
    from adder.core import filters

    ap = argparse.ArgumentParser(
        prog="adder spec",
        description="Characterise agent sessions as search: scale, mix, "
                    "redundancy, and how much a hint is worth.",
    )
    ap.add_argument("--top", type=positive_int, default=8,
                    help="how many repeated probes to name (default 8)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    filters.add_arguments(ap)
    args = ap.parse_args(argv)
    # `root_of`: the argument if one was given, else the `root`
    # setting. Resolved here so two commands cannot disagree
    # about which transcript directory `adder config` names.
    args.root = str(_root_of(args))
    window = filters.Window.from_args(args)

    if args.json:
        print(json.dumps(to_json(args.root, window=window), indent=2, sort_keys=True))
        return 0
    print(report(args.root, window=window, top=args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
