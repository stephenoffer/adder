"""Performance proxies, so a cost cut can be caught degrading the agent.

Every lever in this repo trades tokens for something. Terseness can drop the
detail a later turn needed. A cheaper tier can fail and force a retry. Delegation
can lose context and produce a wrong answer. Splitting sessions can throw away
state the next session has to rediscover.

None of that shows up in a cost report -- a degraded agent often looks *cheaper*
per turn while taking more turns to finish. So cost numbers alone cannot tell
you whether an intervention worked, and a router that only reports savings is
measuring the wrong half.

These are proxies read straight out of the transcripts, not a benchmark:

    tool error rate     tool_result blocks flagged `is_error`
    interruption rate   turns the operator aborted
    correction rate     user messages that read as "no, that's wrong"
    turns per prompt    assistant turns spent per human instruction
    rework ratio        repeated edits to the same file in one session

Each is noisy alone. Together, and compared before/after a cutover, they are
enough to falsify "we cut cost and nothing got worse".
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from adder.core.filters import day_of as _day
from adder.core.filters import root_of as _root_of
from adder.core.scan import COPY, Copies, Reader, read_records
from adder.core.trace import as_prompt, queued_by, typed_record
from adder.pricing.prices import is_synthetic
from adder.util.records import mapping

# Phrases that mark the operator correcting or redirecting the agent.
_CORRECTION = re.compile(
    r"\bno,|\b(nope\b|that'?s (wrong|not right|incorrect)|not what i|"
    r"you (broke|missed|forgot)|still (failing|broken|wrong)|"
    r"undo|revert|try again|doesn'?t work|didn'?t work)\b", re.I)

_INTERRUPT = re.compile(r"\[Request interrupted", re.I)


@dataclass
class QualityStats:
    turns: int = 0
    api_errors: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    user_prompts: int = 0       # typed by a person
    unattended_turns: int = 0   # in sessions where nobody typed one
    unsaid: int = 0             # messages sent mid-run that do not say who sent them
    corrections: int = 0
    interrupts: int = 0
    edits: int = 0
    edited_files: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    sessions: int = 0

    @property
    def tool_error_rate(self) -> float:
        return self.tool_errors / self.tool_calls if self.tool_calls else 0.0

    @property
    def correction_rate(self) -> float:
        return self.corrections / self.user_prompts if self.user_prompts else 0.0

    @property
    def interrupt_rate(self) -> float:
        return self.interrupts / self.user_prompts if self.user_prompts else 0.0

    @property
    def turns_per_prompt(self) -> float:
        """Turns each request took, in the sessions somebody was asking in."""
        attended = self.turns - self.unattended_turns
        return attended / self.user_prompts if self.user_prompts else 0.0

    @property
    def api_error_rate(self) -> float:
        """Client-side failure records per assistant turn.

        Claude Code writes an assistant record with model `<synthetic>` when the
        *client* produced the message rather than the API: a dropped
        connection, a stream that ended early, a context that would not fit.
        Those are not billed, so no cost report sees them -- but they are a
        real quality signal, and the last of the three is caused by exactly the
        context growth this tool measures.

        Deliberately excluded from the before/after regression check: most of
        these are network flakiness, and failing a cost change because someone
        was on hotel wifi is a false positive that teaches people to ignore the
        check.
        """
        return self.api_errors / self.turns if self.turns else 0.0

    @property
    def rework_ratio(self) -> float:
        """Edits per distinct file touched. 1.0 = every file edited once."""
        n = len(self.edited_files)
        return self.edits / n if n else 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "tool_error_rate": self.tool_error_rate,
            "correction_rate": self.correction_rate,
            "interrupt_rate": self.interrupt_rate,
            "turns_per_prompt": self.turns_per_prompt,
            "rework_ratio": self.rework_ratio,
        }


# Which direction is bad for each metric. All of these are "higher is worse".
WORSE_IF_HIGHER = ("tool_error_rate", "correction_rate", "interrupt_rate",
                   "turns_per_prompt", "rework_ratio")


def _flat_text(content) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for b in content:
        if isinstance(b, dict) and isinstance(b.get("text"), str):
            parts.append(b["text"])
    return "\n".join(parts)


def scan(root: Path | str, *, since: date | None = None,
         until: date | None = None, window=None,
         sessions: set[str] | None = None) -> QualityStats:
    """Read quality proxies from transcripts, windowed by date or by `window`.

    `window` is a `filters.Window` and supersedes `since`/`until` when given,
    so a caller can scope these proxies to one project or one session the same
    way every other report does. `sessions`, when given, replaces the date
    bounds with a set of session ids to keep whole; `compare()` uses it.
    """
    if window is not None:
        since = until = sessions = None
    return read_records(root, [reader(since=since, until=until, sessions=sessions)],
                        window=window)[0]


def reader(*, since: date | None = None, until: date | None = None,
           sessions: set[str] | None = None) -> Reader:
    """`scan`, for a caller that is reading the transcripts for something else too."""
    count = _Count()
    counted = True
    # Every record until the file has counted as a session; after that only its
    # turns and its prompts matter.
    while (item := (yield not counted)) is not None:
        path, d = item
        if d is None:
            counted = False
            continue
        session = str(d.get("sessionId") or path.stem)
        if d.get(COPY) or not _kept(d, session, since, until, sessions):
            continue
        counted = True
        count.record(d, session)
    return count.done()


def _kept(d: dict, session: str, since: date | None, until: date | None,
          sessions: set[str] | None) -> bool:
    if sessions is not None:
        return session in sessions
    day = _day(d.get("timestamp"))
    return not ((since and (day is None or day < since))
                or (until and (day is None or day >= until)))


class _Count:
    """The proxies, counted a record at a time.

    Deduplication is scan-wide, not per file, and it is by the id of the thing being
    counted. Two mechanisms replay records here: Claude Code writes one record per
    content block repeating the message envelope on each, and a resumed session writes a
    new `.jsonl` that restates earlier turns. `trace.load_sessions`, `tools.scan`,
    `reread.scan` and `shapes.iter_results` all dedup for this reason; this scan did not,
    so every rate it reports -- tool errors, corrections, turns per prompt -- was
    computed over a population that counts a resumed session twice.
    """

    def __init__(self) -> None:
        self.q = QualityStats()
        self.seen_msg: set[tuple[str, str]] = set()
        self.seen_use: set[str] = set()
        self.answered: set[str] = set()
        self.said: set[str] = set()             # prompts, which a resumed file repeats
        # By conversation, not by file: a resumed session is two transcripts, and
        # counting both made `sessions` disagree with every other report here.
        self.turns_in: dict[str, int] = {}
        self.unsaid: set[str] = set()           # sent mid-run, by nobody it names
        self.asked: set[str] = set()            # sessions with a prompt somebody typed

    def record(self, d: dict, session: str) -> None:
        self.turns_in.setdefault(session, 0)
        if queued_by(d) == "":
            self.unsaid.add(str(d["attachment"].get("source_uuid") or d.get("uuid") or ""))
        d = as_prompt(d)
        msg = mapping(d, "message")
        content = msg.get("content")
        blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []
        if d.get("type") == "assistant":
            self.turn(msg, blocks, session)
        elif d.get("type") == "user":
            results = [b for b in blocks if b.get("type") == "tool_result"]
            for b in results:
                self.result(b)
            self.prompt(d, _flat_text(content), session, is_tool_reply=bool(results))

    def turn(self, msg: dict, blocks: list[dict], session: str) -> None:
        if is_synthetic(str(msg.get("model") or "")):
            self.q.api_errors += 1
            return
        for b in blocks:
            if b.get("type") == "tool_use":
                self.call(b)
        mid = str(msg.get("id") or "")
        if mid and (session, mid) in self.seen_msg:
            return
        self.seen_msg.add((session, mid))
        self.q.turns += 1
        self.turns_in[session] += 1

    def call(self, b: dict) -> None:
        use_id = str(b.get("id") or "")
        if use_id and use_id in self.seen_use:
            return
        self.seen_use.add(use_id)
        self.q.tool_calls += 1
        inp = b.get("input")
        if b.get("name") in ("Edit", "Write", "NotebookEdit") and isinstance(inp, dict):
            fp = inp.get("file_path") or inp.get("notebook_path")
            if fp:
                self.q.edits += 1
                self.q.edited_files[str(fp)] += 1

    def result(self, b: dict) -> None:
        use_id = str(b.get("tool_use_id") or "")
        if use_id and use_id in self.answered:
            return
        self.answered.add(use_id)
        self.q.tool_errors += bool(b.get("is_error"))

    def prompt(self, d: dict, text: str, session: str, *, is_tool_reply: bool) -> None:
        uid = "" if is_tool_reply else str(d.get("uuid") or "")
        if uid and uid in self.said:
            return
        self.said.add(uid)
        if not d.get("isSidechain") and _INTERRUPT.search(text):
            self.q.interrupts += 1
        # Counting every other `user` record as a person's took in scripts, prompts to
        # subagents, Stop hooks and task notifications: 59,574 of them here for about
        # 2,000 somebody typed, and a correction rate of 14% that was mostly skill text
        # matching the pattern above.
        if not is_tool_reply and typed_record(d, unlabelled=True):
            self.asked.add(session)
            self.q.user_prompts += 1
            self.q.corrections += bool(_CORRECTION.search(text))

    def done(self) -> QualityStats:
        self.q.sessions = len(self.turns_in)
        # Some are also there as a `user` record, which says who and has been counted.
        self.q.unsaid = len(self.unsaid - self.said)
        self.q.unattended_turns = sum(n for s, n in self.turns_in.items() if s not in self.asked)
        return self.q


def session_starts(root: Path | str) -> dict[str, date]:
    """The day each session began: its earliest timestamp across every file.

    Every record is read, not only a file's head: one file can hold several
    sessions, and a resumed session spans several files.
    """
    from adder.core.trace import transcripts

    starts: dict[str, date] = {}
    copies = Copies(transcripts(root))
    for path in copies.paths:
        try:
            fh = path.open(encoding="utf-8", errors="replace")
        except OSError:
            continue
        with fh:
            for line in fh:
                try:
                    d = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if not isinstance(d, dict) or copies.has(d, path):
                    continue
                day = _day(d.get("timestamp"))
                if day is None:
                    continue
                sid = str(d.get("sessionId") or path.stem)
                if sid not in starts or day < starts[sid]:
                    starts[sid] = day
    return starts


def compare(root: Path | str, cutover: date) -> tuple[QualityStats, QualityStats]:
    """Proxies before and after `cutover`, each session counted whole where it began.

    Splitting by record put the first half of a session that ran past the
    cutover in one window and the second in the other, so `turns_per_prompt`
    moved 22% between two identical sessions and `verify` called it a
    regression.
    """
    starts = session_starts(root)
    before = {s for s, d in starts.items() if d < cutover}
    after = set(starts) - before
    return scan(root, sessions=before), scan(root, sessions=after)


def regressions(before: QualityStats, after: QualityStats, *,
                tolerance: float = 0.10) -> list[str]:
    """Metrics that got materially worse. Empty list means nothing regressed.

    `tolerance` is the relative move treated as noise. These proxies are noisy
    and the comparison is uncontrolled, so small moves mean nothing.
    """
    out = []
    b, a = before.as_dict(), after.as_dict()
    for k in WORSE_IF_HIGHER:
        if not b[k]:
            # A metric that was zero and is not any more. `continue` here meant
            # the check was blind to the clearest regression it could ever see:
            # a tool error rate going 0 -> 30%, a correction rate going 0 -> 50%,
            # and this function returning "nothing regressed". The relative move
            # is undefined against a zero baseline, not zero, and the two were
            # being treated as the same thing -- in a function whose whole job
            # is to falsify "we cut cost and nothing got worse".
            if a[k] > 0:
                out.append(f"{k} appeared: 0.000 -> {a[k]:.3f} "
                           f"(no baseline to compare against)")
            continue
        rel = (a[k] - b[k]) / b[k]
        if rel > tolerance:
            out.append(f"{k} rose {rel:+.0%} ({b[k]:.3f} -> {a[k]:.3f})")
    return out


def report(root: Path | str, cutover: date | None = None, *, window=None) -> str:
    if cutover is None:
        q = scan(root, window=window)
        lines = ["  Agent performance proxies", ""]
        # See `Window.ignores_model`: a raw-record scan cannot honour a model
        # filter, and accepting one silently widens every rate below.
        if window is not None and getattr(window, "ignores_model", False):
            lines.append("  note: --model-filter is not applied here — a tool "
                         "result carries no model")
            lines.append("")
        lines.append(f"  {q.sessions:,} transcripts · {q.turns:,} turns · "
                     f"{q.user_prompts:,} prompts typed by a person")
        if q.unsaid:
            lines.append(f"  Left out: {q.unsaid:,} message{'s' * (q.unsaid != 1)} sent mid-run "
                         "with no record of who sent it.")
        lines.append("")
        lines.append(f"  tool error rate    {q.tool_error_rate:>8.2%}   "
                     f"({q.tool_errors:,} of {q.tool_calls:,} tool calls)")
        if not q.user_prompts:
            lines.append("  Nobody typed a prompt here, so the next three have nothing to measure.")
        lines.append(f"  correction rate    {q.correction_rate:>8.2%}   "
                     f"({q.corrections:,} prompts read as a correction)")
        lines.append(f"  interrupt rate     {q.interrupt_rate:>8.2%}   "
                     f"({q.interrupts:,} aborted turns)")
        lines.append(f"  turns per prompt   {q.turns_per_prompt:>8.1f}   "
                     f"({q.unattended_turns:,} turns in scripted sessions left out)")
        lines.append(f"  rework ratio       {q.rework_ratio:>8.2f}   "
                     f"(edits per distinct file)")
        if q.api_errors:
            lines.append(f"  api error rate     {q.api_error_rate:>8.2%}   "
                         f"({q.api_errors:,} client-side failure records)")
        lines.append("")
        lines.append("  These are proxies, not a benchmark. Use them as a before/after")
        lines.append("  guard: `adder quality --since YYYY-MM-DD` after changing anything.")
        return "\n".join(lines)

    b, a = compare(root, cutover)
    if not b.turns or not a.turns:
        return (f"  Not enough data around {cutover} to compare "
                f"(before={b.turns:,} turns, after={a.turns:,} turns).")
    lines = [f"  Agent performance across {cutover}", ""]
    lines.append(f"  {'metric':<20}{'before':>10}{'after':>10}{'change':>10}")
    bd, ad = b.as_dict(), a.as_dict()
    for k in WORSE_IF_HIGHER:
        chg = "     n/a" if not bd[k] else f"{100*(ad[k]-bd[k])/bd[k]:+9.0f}%"
        fmt = "{:.3f}" if k != "turns_per_prompt" else "{:.1f}"
        lines.append(f"  {k:<20}{fmt.format(bd[k]):>10}{fmt.format(ad[k]):>10}{chg:>10}")
    regs = regressions(b, a)
    lines.append("")
    if regs:
        lines.append("  REGRESSED — the cost change may have cost you capability:")
        for r in regs:
            lines.append(f"    - {r}")
        lines.append("")
        lines.append("  Do not claim a clean saving. A cheaper agent that needs more")
        lines.append("  turns or more corrections is not cheaper.")
    else:
        lines.append("  No metric regressed beyond noise. The cost change looks clean.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse


    ap = argparse.ArgumentParser(
        prog="adder quality",
        description="Measure agent-performance proxies, before/after a change.")
    ap.add_argument("root", nargs="?", default=None,
                    help="transcript directory (default: the `root` setting)")
    ap.add_argument("--since", help="cutover date: YYYY-MM-DD, 7d, 2w, today")
    ap.add_argument("--until", help="upper bound, exclusive (same formats)")
    ap.add_argument("--json", action="store_true", help="machine-readable")
    a = ap.parse_args(argv)
    # `root_of`: the argument if one was given, else the `root`
    # setting. Resolved here so two commands cannot disagree
    # about which transcript directory `adder config` names.
    a.root = str(_root_of(a))

    from adder.core.filters import parse_date

    cut = parse_date(a.since) if a.since else None
    until = parse_date(a.until) if a.until else None

    if a.json:
        if cut and not until:
            b, aft = compare(a.root, cut)
            print(json.dumps({
                "cutover": cut.isoformat(),
                "before": {**b.as_dict(), "turns": b.turns, "prompts": b.user_prompts},
                "after": {**aft.as_dict(), "turns": aft.turns,
                          "prompts": aft.user_prompts},
                "regressions": regressions(b, aft),
            }))
            return 0
        q = scan(a.root, since=cut, until=until)
        print(json.dumps({
            **q.as_dict(),
            "turns": q.turns, "sessions": q.sessions,
            "api_errors": q.api_errors,
            "api_error_rate": q.api_error_rate,
            "tool_calls": q.tool_calls, "tool_errors": q.tool_errors,
            "user_prompts": q.user_prompts, "prompts_of_unknown_sender": q.unsaid,
            "corrections": q.corrections,
            "interrupts": q.interrupts, "edits": q.edits,
            "distinct_files_edited": len(q.edited_files),
        }))
        return 0

    print()
    print(report(a.root, cut))
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
