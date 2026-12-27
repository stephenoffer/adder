"""Content admitted to the context twice: the cache the agent already had.

The cheapest token is the one already in the window
---------------------------------------------------
Every other report here asks what a token costs. This one asks a narrower
question with a much better answer: **was it already there?**

An agent that reads `pyproject.toml` on turn 8 and reads it again on turn 140
has not paid twice for one file. It has paid once for the file, once for the
second copy, and then it re-reads *both* copies on every turn after that. The
second copy buys nothing -- the first was still sitting in the prefix, served
at the cache rate -- so its entire lifetime cost is waste.

Two kinds of repeat, and only one of them is a mistake
-----------------------------------------------------
    redundant   the result is byte-identical to a copy already in context, and no
                edit of the file is recorded since. The
                agent re-derived something it was still holding. Recoverable in
                full: not making the call costs nothing.
    refresh     the result changed (a file was edited, a test re-run). The call
                was justified. But the superseded copy is *still resident* and
                is still being re-read every turn, so a refresh has a cost too --
                it is just not one you fix by skipping the call.

Reporting them together would be dishonest in the expensive direction: it would
tell someone that re-running their test suite is waste. It is not. Only the
first bucket is offered as a saving.

The same file, read a different way, is still the same file
-----------------------------------------------------------
Both buckets above key on the *call*. That is enough only while a file arrives
through `Read`. Under `bypassPermissions` -- how agent harnesses run unattended
-- the guidance routes file access to the shell, so one file arrives as `cat
f`, then `sed -n '1,80p' f`, then `grep -n x f`: three identities, three
different results, and a report that says nothing was admitted twice. On an
8-session corpus that hid 314,771 tokens, 25.8% of every Bash result token in
it, printed as $0.00.

`PathReads` keys on the file instead and asks the weaker question that survives
the harness's choice of tool: was this content admitted after the session
already had it. It overlaps the identity view on purpose -- `recoverable`
unions the two on `seq` rather than adding them, because the calls both views
agree about are the ones a total must not count twice.

Held means these lines, in this context, now
--------------------------------------------
"The session already had the file" was the test, and it was wrong three ways: the
next slice of a long file counted as a repeat of the first, a subagent's read
counted as a repeat of its parent's, and a read after a compaction counted as a
repeat of a copy the compaction had dropped. Each was then carried for every turn
the session had, subagents' included, which on one session here is 54,278 against
the 2,998 its own context saw. Together they reported $8,998 where a line-by-line
count finds hundreds. So the comparison is by line, inside one context, between
compactions.

An edit then turned out to excuse only the very next read of the file, so a `grep`
in between made a repeat of the read the edit had called for. Each line now carries
when it was last read, and an edit since then excuses that line.

Recurring reads are a memory problem, not a context problem
-----------------------------------------------------------
The same identity read in forty *different* sessions is not a re-read at all --
each session started empty and had to learn it. That is the one case where the
fix is `CLAUDE.md` or a memory note, and it is a fix with a price: a resident
token is re-read on every turn of every session forever (`memory` prices it),
while a repeated read is paid only in the sessions that make it. This module
computes both sides and names the break-even, because "write it down" is
excellent advice right up to the point where the note costs more than the reads
it replaces.

What is measured, and what is estimated
---------------------------------------
Result sizes are estimated from characters (`util.text.est_tokens`); token
counts here are inputs to a *comparison* between two options, never reported as
billed quantities. The carry multiplier and the residency decay are the
measured ones from `carry`, so a re-read late in a session is priced lower than
one early in it -- which is the whole reason the ranking is by dollars and not
by count.
"""

from __future__ import annotations

import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import date
from itertools import pairwise
from pathlib import Path

from adder.core import settings as _settings
from adder.core.filters import root_of as _root_of
from adder.core.reads import resolve as _resolve_path
from adder.core.reads import tool_targets
from adder.core.scan import COPY, Reader, read_records
from adder.core.trace import DEFAULT_ROOT
from adder.measure.argtypes import positive_int
from adder.util.records import mapping
from adder.util.text import est_tokens, flatten_text

# Results below this are not worth a line in a report: a 200-token `ls` re-run
# ten times is 2,000 tokens, and chasing it costs more attention than it saves.
MIN_RESULT_TOKENS = 400

# Commands whose whole purpose is to report changing state. Re-running these is
# not a re-read, it is the point, and a report that flags them teaches the
# reader to ignore the report.
VOLATILE_PREFIXES = (
    "git status", "git diff", "git log", "ls", "date", "ps ", "top",
    "pytest", "npm test", "make test", "cargo test", "go test", "tail -f",
    "curl", "docker ps", "kubectl get",
)

# Sessions in which an identity must appear before it is a memory candidate.
# Two is coincidence.
RECURRING_SESSIONS = 3

# Tools that change a file, and therefore make a later read of it correct
# rather than wasteful. Kept apart from the read tools deliberately: an edit
# is the one event that justifies admitting the same path twice.
WRITE_TOOLS: tuple[str, ...] = ("Edit", "MultiEdit", "Write", "NotebookEdit")


def digest(text: str) -> str:
    """Hash of the whitespace-normalised result.

    Normalised because a trailing newline or a re-wrapped line is not a
    different answer, and hashed because this module must never hold transcript
    content: the report is published, the content is not.
    """
    return hashlib.sha1(" ".join(text.split()).encode("utf-8", "surrogatepass"),
                        usedforsecurity=False).hexdigest()[:16]


# `Read` and `grep -n` number their lines; `cat` does not.
_LINE_NO = re.compile(r"^\s*(\d{1,9})(?:→|\t|:|-)")
# A shorter line (`}`, `else:`, blank) says nothing about where it came from, and
# fewer than this many together are a coincidence rather than a slice.
_TELLING = 8
_RUN = 3
_END = object()


def _unnumbered(lines: list[str]) -> list[str]:
    """`lines` without the numbers a tool put in front of them.

    Only where most lines have one and they climb: a log's `2026-12-01` starts
    with a number too, and it is content.
    """
    found = [_LINE_NO.match(line) for line in lines]
    numbers = [int(m[1]) for m in found if m]
    if (len(numbers) < 0.8 * sum(1 for line in lines if line.strip())
            or any(b <= a for a, b in pairwise(numbers))):
        return lines
    return [line[m.end():] if m else line for line, m in zip(lines, found, strict=True)]


# Where a line was last admitted: (scan position, timestamp). An edit is one too.
Moment = tuple[int, str]


def held_share(text: str, held: dict[int, Moment], now: Moment) -> dict[Moment, float]:
    """How much of `text` is lines in `held`, by characters and by when each came.

    Lines count in runs of `_RUN`, or when every telling line is held, which is
    how a short file is recognised. Every line of `text` is then held as of `now`.
    """
    lines = [line.strip() for line in _unnumbered(text.split("\n"))]
    keys = [hash(line) if len(line) > _TELLING else None for line in lines]
    telling = {k for k in keys if k is not None}
    need = 1 if telling and telling <= held.keys() else _RUN
    kept: dict[Moment, int] = defaultdict(int)
    run = lead = 0
    part: dict[Moment, int] = defaultdict(int)
    source: Moment | None = None
    for line, k in [*zip(lines, keys, strict=True), ("", _END)]:
        if k is None or k in held:
            if k is not None:
                run, source = run + 1, held[k]
            # A short line goes with the telling one before it, or the first.
            if source is None:
                lead += len(line)
            else:
                part[source] += len(line) + lead
                lead = 0
            continue
        if run >= need:
            for at, chars in part.items():
                kept[at] += chars
        run = lead = 0
        part, source = defaultdict(int), None
    held.update(dict.fromkeys(telling, now))
    total = sum(map(len, lines))
    return {at: chars / total for at, chars in kept.items() if chars}


def identity(tool: str, inp) -> str:
    """A stable name for "the same call again".

    Deliberately coarse for `Read`: a file read at two different offsets is one
    identity, because the question the report answers is "which *file* keeps
    coming back", and the digest comparison downstream is what separates a true
    duplicate from a different slice.
    """
    if not isinstance(inp, dict):
        return tool
    if tool == "Read":
        return f"Read:{inp.get('file_path') or inp.get('path') or '?'}"
    if tool in ("Grep", "Glob"):
        return f"{tool}:{inp.get('pattern', '?')}|{inp.get('path', '')}"
    if tool == "Bash":
        return "Bash:" + " ".join(str(inp.get("command", "?")).split())
    if tool in ("Edit", "Write", "NotebookEdit"):
        return f"{tool}:{inp.get('file_path', '?')}"
    # Everything else is identified by a **hash** of its input, never by the
    # input itself. A tool this module has no shape for can carry anything --
    # a prompt, a plan, a question written for the user -- and identities are
    # printed in reports and injected into contexts by the hooks. Hashing keeps
    # "was this the same call?" answerable without ever restating what it said.
    try:
        return f"{tool}#{digest(json.dumps(inp, sort_keys=True))[:8]}"
    except (TypeError, ValueError):
        return tool


def _safe_targets(tool: str, inp, cwd) -> list:
    """`reads.tool_targets`, but a transcript may contain anything.

    `records.mapping` exists in this repo because `reread` once ended in a
    traceback on one malformed line. A tool input is whatever a model emitted,
    so the parser gets the same treatment as the record reader: it may return
    nothing, it may not raise.
    """
    if not isinstance(inp, dict):
        return []
    try:
        return tool_targets(tool, inp, cwd=str(cwd) if cwd else None)
    except (TypeError, ValueError, OSError):
        return []


def _written_path(inp, cwd) -> str:
    """The file an edit tool changed, absolute, or ""."""
    if not isinstance(inp, dict):
        return ""
    fp = inp.get("file_path") or inp.get("notebook_path")
    try:
        return _resolve_path(str(fp), str(cwd) if cwd else None) if fp else ""
    except (TypeError, ValueError):
        return ""


def _path_group(rep: RereadReport, session: str, project: str, path: str) -> PathReads:
    key = (session, path)
    group = rep.paths.get(key)
    if group is None:
        group = rep.paths[key] = PathReads(path, session, project)
    return group


def shorten(ident: str, width: int = 52) -> str:
    """Trim an identity to `width`, keeping the end.

    The informative half of `Read:/Users/me/very/long/path/to/thing.py` is the
    filename, and a left-anchored truncation prints five rows of the same
    directory prefix and no filenames at all.
    """
    if len(ident) <= width:
        return ident
    head, _, tail = ident.partition(":")
    keep = width - len(head) - 2
    return f"{head}:…{tail[-keep:]}" if keep > 4 else "…" + ident[-(width - 1):]


def is_volatile(ident: str) -> bool:
    """True when re-running this is expected to return something new."""
    if not ident.startswith("Bash:"):
        return False
    cmd = ident[5:].lstrip()
    return any(cmd.startswith(p) for p in VOLATILE_PREFIXES)


@dataclass(frozen=True)
class Admission:
    """One tool result entering one context."""

    session: str
    project: str
    ident: str
    tool: str
    tokens: int
    sha: str
    turn: int           # assistant turns seen in this session before it landed
    path: str = ""      # the one file this call read, when it read exactly one
    seq: int = 0        # scan order, so the two views below can be unioned exactly
    agent: str = ""     # the subagent whose context it entered; "" is the main one
    part: str = ""      # compactions that context had been through, and which run
    # Share of it already in that context from the same file, by when that came.
    held: dict[Moment, float] = field(default_factory=dict, compare=False)
    call: str = ""      # id of the message that asked for it
    ts: str = ""
    # When this exact result last came to that context from the same call.
    same: Moment | None = None

    @property
    def key(self) -> str:
        """This context in `_session_shape`."""
        return f"{self.session}:{self.agent}" if self.agent else self.session

    @property
    def context(self) -> tuple[str, str]:
        return (self.agent, self.part)

    @property
    def at(self) -> Moment:
        return (self.seq, self.ts)


class Edits:
    """Every edit of one file, by scan position and by time.

    Both, because a subagent's file is scanned before its parent's whenever its
    edits were made. Sorted once, or a file read and edited thousands of times
    would be compared with itself that many times over.
    """

    def __init__(self) -> None:
        self._seqs: list[int] = []
        self._times: list[str] = []
        self._sorted = True

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, Edits) and sorted(self._seqs) == sorted(other._seqs)
                and sorted(self._times) == sorted(other._times))

    __hash__ = None  # type: ignore[assignment]

    def add(self, seq: int, ts: str) -> None:
        self._seqs.append(seq)
        if ts:
            self._times.append(ts)
        self._sorted = False

    def between(self, a: Moment, b: Moment) -> bool:
        if not self._sorted:
            self._seqs.sort()
            self._times.sort()
            self._sorted = True
        return (bisect_right(self._seqs, a[0]) < bisect_left(self._seqs, b[0])
                or (bool(a[1] and b[1]) and bisect_left(self._times, a[1])
                < bisect_right(self._times, b[1])))


@dataclass
class Repeat:
    """Every admission of one identity within one session."""

    ident: str
    tool: str
    session: str
    project: str
    admissions: list[Admission] = field(default_factory=list)
    # By the path read; "" is any file, for a call that names none or several.
    edits: dict[str, Edits] = field(default_factory=dict)

    @property
    def calls(self) -> int:
        return len(self.admissions)

    @property
    def redundant(self) -> list[Admission]:
        """Admissions whose content was already verbatim in the context.

        Not after an edit, even one that left this part alone: the agent could not
        know that. And two edits confirmed in the same words are two edits.
        """
        if self.tool in WRITE_TOOLS:
            return []
        return [a for a in self.admissions if a.same is not None
                and not (a.path in self.edits and self.edits[a.path].between(a.same, a.at))]

    @property
    def refreshes(self) -> list[Admission]:
        """Admissions that brought something new, superseding an older copy."""
        if self.tool in WRITE_TOOLS:
            return []
        seen: dict[tuple, set[str]] = {}
        out = []
        for a in self.admissions:
            mine = seen.setdefault(a.context, set())
            if a.sha not in mine and mine:
                out.append(a)
            mine.add(a.sha)
        return out

    @property
    def redundant_tokens(self) -> int:
        return sum(a.tokens for a in self.redundant)

    @property
    def superseded_tokens(self) -> int:
        """Tokens of copies that a later refresh made obsolete but did not evict."""
        refreshed = {a.context for a in self.refreshes}
        last = {a.context: a.seq for a in self.admissions}
        return sum(a.tokens for a in self.admissions
                   if a.context in refreshed and a.seq != last[a.context])


@dataclass
class PathReads:
    """Every admission of one file's content into one session, however it was read.

    `Repeat` above asks whether the same *call* was made twice. That question
    has a blind spot the harness decides the size of: under `bypassPermissions`
    the guidance routes file access to the shell, so one file arrives as `cat
    f`, then `sed -n '1,80p' f`, then `grep -n x f` -- three identities, three
    different results, no repeat anywhere, and the report says $0.00. On an
    8-session corpus that hid 314,771 tokens, a quarter of every Bash result
    token in it.

    So this view keys on the *file* and asks the weaker, honest question: was
    this file's content admitted again while the context already had it. A
    slice of a file already held is still content already held; the next slice
    of a file read in pieces is not.

    Changed or not, and how well we can tell
    ----------------------------------------
    A re-read after an edit is the correct call, so the two are never summed.
    `unchanged` uses the only evidence a transcript carries: an `Edit`, `Write`
    or `NotebookEdit` of the same path since each held line was last read. That misses an
    edit made by a concurrent process and it misses `sed -i`, both of which
    push admissions into `unchanged` that a live `mtime` check would have let
    through -- which is why this measures and the guard, which can stat the
    file, is the thing that refuses.
    """

    path: str
    session: str
    project: str
    admissions: list[Admission] = field(default_factory=list)
    edits: Edits = field(default_factory=Edits)

    @property
    def calls(self) -> int:
        return len(self.admissions)

    @property
    def repeats(self) -> list[Admission]:
        """Reads of a file this context had already read some of."""
        seen: set[tuple] = set()
        out = []
        for a in self.admissions:
            if a.context in seen:
                out.append(a)
            seen.add(a.context)
        return out

    @property
    def unchanged(self) -> list[Admission]:
        """Repeats of lines with no edit of the file recorded since they were read.

        `tokens` on these is the part that was already held, not the whole result.
        Asking only about the read before let a one-line `grep` after an edit
        turn the re-read that the edit called for into a repeat.
        """
        out = []
        for a in self.admissions:
            share = sum(x for at, x in a.held.items() if not self.edits.between(at, a.at))
            if n := int(a.tokens * share + 1e-6):
                out.append(replace(a, tokens=n))
        return out

    @property
    def repeat_tokens(self) -> int:
        return sum(a.tokens for a in self.repeats)

    @property
    def unchanged_tokens(self) -> int:
        return sum(a.tokens for a in self.unchanged)

    @property
    def tools(self) -> list[str]:
        return sorted({a.tool for a in self.admissions})


@dataclass
class Recurring:
    """One identity, across the sessions that each had to learn it."""

    ident: str
    tool: str
    sessions: set[str] = field(default_factory=set)
    contexts: list[str] = field(default_factory=list)   # where each first read it
    tokens: int = 0          # summed over first admissions, one per session
    shas: set[str] = field(default_factory=set)

    @property
    def n_sessions(self) -> int:
        return len(self.sessions)

    @property
    def mean_tokens(self) -> float:
        return self.tokens / max(1, self.n_sessions)

    @property
    def stable(self) -> bool:
        """The answer was the same every time — the case a note can replace."""
        return len(self.shas) == 1


@dataclass
class RereadReport:
    repeats: dict[tuple[str, str], Repeat] = field(default_factory=dict)
    paths: dict[tuple[str, str], PathReads] = field(default_factory=dict)
    recurring: dict[str, Recurring] = field(default_factory=dict)
    files: int = 0
    admissions: int = 0
    total_tokens: int = 0
    # Bash results, and the subset whose command named a file. The pair is the
    # difference between "no shell re-reads happened" and "the shell reads on
    # this machine are not in a shape this parser can name", and printing the
    # first when the second is true is what this whole section exists to stop.
    shell_results: int = 0
    shell_read_results: int = 0

    def with_repeats(self, *, min_tokens: int = MIN_RESULT_TOKENS,
                     include_volatile: bool = False) -> list[Repeat]:
        out = [r for r in self.repeats.values()
               if r.redundant and r.redundant_tokens >= min_tokens
               and (include_volatile or not is_volatile(r.ident))]
        return sorted(out, key=lambda r: -r.redundant_tokens)

    def with_path_repeats(self, *, min_tokens: int = MIN_RESULT_TOKENS) -> list[PathReads]:
        out = [p for p in self.paths.values()
               if p.unchanged and p.unchanged_tokens >= min_tokens]
        return sorted(out, key=lambda p: -p.unchanged_tokens)

    def unpriced_shell(self) -> bool:
        """True when the shell did the reading and this parser could not follow.

        The state the report must never print as a zero. It is not a claim that
        nothing was re-read; it is the admission that the question was not
        asked on this corpus.
        """
        return self.shell_results >= 50 and not self.shell_read_results

    def memory_candidates(self, *, min_sessions: int = RECURRING_SESSIONS,
                          min_tokens: int = MIN_RESULT_TOKENS,
                          stable_only: bool = True) -> list[Recurring]:
        out = [r for r in self.recurring.values()
               if r.n_sessions >= min_sessions and r.mean_tokens >= min_tokens
               and not is_volatile(r.ident) and (r.stable or not stable_only)]
        return sorted(out, key=lambda r: -(r.tokens))

    @property
    def redundant_tokens(self) -> int:
        return sum(r.redundant_tokens for r in self.repeats.values())


def scan(root: Path | str = DEFAULT_ROOT, *, window=None,
         min_tokens: int = 1) -> RereadReport:
    """Every tool result on record, keyed by what was asked for and what came back."""
    return read_records(root, [reader(min_tokens=min_tokens)], window=window)[0]


def reader(*, min_tokens: int = 1) -> Reader:
    """`scan`, for a caller that is reading the transcripts for something else too.

    The `tool_use` -> `tool_result` mapping is kept across files for the same
    reason `tools.scan` keeps it: a sidechain answers a call issued in another
    transcript, and dropping those attributes the result to no tool at all.
    """
    rep = RereadReport()
    pending: dict[str, tuple[str, str, str]] = {}   # use_id -> (tool, identity, path)
    seen_use: set[str] = set()
    answered: set[str] = set()
    seq = 0
    edited: dict[str, Edits] = defaultdict(Edits)       # of any file, by session
    # Turns of each context so far, a message counting once and for the first file
    # that has it, as `load_sessions` counts them. A fork's copies of its parent's
    # turns otherwise put its own reads past the end of the fork.
    turns: dict[tuple[str, str], int] = defaultdict(int)
    taken: set[tuple[str, str]] = set()
    parts: dict[tuple[str, str], int] = defaultdict(int)
    # A resumed session's file can repeat them, and so can a fork's.
    boundaries: set[tuple[str, str, str]] = set()

    while (item := (yield False)) is not None:
        path, d = item
        if d is None:
            rep.files += 1
            # Lines each context holds of each file. Dropped with the transcript,
            # or a year of history would sit in memory at once.
            held: dict[tuple, dict] = defaultdict(lambda: defaultdict(dict))
            came: dict[tuple, dict] = defaultdict(dict)  # whole results, likewise
            landed: set[tuple] = set()                  # answers, by context
            cuts: set[tuple] = set()                    # compactions in this file
            runs: dict[str, str] = {}                   # record -> unnamed run
            calls: dict[tuple[str, str], str] = {}      # each context's latest message
            continue
        msg = mapping(d, "message")
        content = msg.get("content")
        blocks = content if isinstance(content, list) else []
        session = str(d.get("sessionId") or path.stem)
        project = path.parent.name
        agent = str(d.get("agentId") or "")
        lane = ""
        if d.get("isSidechain") and not agent:
            # Two of these can run side by side; the first record of each has no
            # parent. Where the link is lost, a run ends when the main chain speaks.
            uid, up = str(d.get("uuid") or ""), d.get("parentUuid")
            agent = _unnamed(turns[(session, "")])
            lane = runs.get(str(up)) or (
                uid if uid and up is None and "parentUuid" in d else f"{path.name} {agent}")
            runs[uid] = lane
        if d.get("subtype") == "compact_boundary":
            uid = str(d.get("uuid") or "")
            if uid and (session, agent, uid) in cuts:
                continue
            cuts.add((session, agent, uid))
            held.pop((session, agent, lane), None)
            came.pop((session, agent, lane), None)
            if not uid or (session, agent, uid) not in boundaries:
                boundaries.add((session, agent, uid))
                parts[(session, agent)] += 1
            continue
        # The directory a relative path in a shell command was relative
        # to. Taken from the record rather than from the process, which
        # is somewhere else entirely by the time a report runs.
        cwd = d.get("cwd")
        if d.get("type") == "assistant":
            mid = str(msg.get("id") or "")
            if mid and msg.get("model") != "<synthetic>":
                calls[(session, agent)] = mid
                if (session, mid) not in taken and not d.get(COPY):
                    taken.add((session, mid))
                    turns[(session, agent)] += 1
            for b in blocks:
                if not isinstance(b, dict) or b.get("type") != "tool_use":
                    continue
                use_id = str(b.get("id") or "")
                if use_id:
                    if use_id in seen_use:
                        continue
                    seen_use.add(use_id)
                name = str(b.get("name") or "?")
                inp = b.get("input")
                if use_id:
                    # Only a call that reads exactly one file is
                    # attributed to that file. `grep pat a.py b.py`
                    # returns one result for two paths, and splitting
                    # its tokens between them, or counting them twice,
                    # would both be inventions.
                    targets = _safe_targets(name, inp, cwd)
                    one = (_written_path(inp, cwd) if name in WRITE_TOOLS
                           else targets[0].path if len(targets) == 1 else "")
                    pending[use_id] = (name, identity(name, inp), one)
        elif d.get("type") == "user":
            for b in blocks:
                if not isinstance(b, dict) or b.get("type") != "tool_result":
                    continue
                use_id = str(b.get("tool_use_id") or "")
                where = (session, agent, lane)
                if use_id and (where, use_id) in landed:
                    continue
                tool, ident, read = pending.get(use_id, ("?", "?", ""))
                if ident == "?":
                    continue
                landed.add((where, use_id))
                # A copy of an answer already counted still puts its lines in this
                # context: a fork's file repeats its parent's, and is read first.
                copy = use_id in answered
                # Only now: a subagent's file can hold a copy of an answer
                # whose call is in a file not read yet.
                answered.add(use_id)
                text = flatten_text(b.get("content"))
                n = est_tokens(text)
                ts = str(d.get("timestamp") or "")
                if tool in WRITE_TOOLS:
                    # Noted, not skipped. An edit is what makes the next read of
                    # the same file correct -- once it has happened, so not at the
                    # call, and not if it failed -- and it is still an admission
                    # in its own right, which `handoff` ranks on.
                    if read and not b.get("is_error"):
                        seq += 1
                        _path_group(rep, session, project, read).edits.add(seq, ts)
                        edited[session].add(seq, ts)
                    read = ""
                if not copy:
                    rep.admissions += 1
                    rep.total_tokens += n
                    if tool == "Bash":
                        rep.shell_results += 1
                        rep.shell_read_results += 1 if read else 0
                if n < min_tokens:
                    continue
                # One counter over edits and admissions alike, bumped
                # per event rather than per record: two tool results
                # can share a line, and a shared `seq` would collapse
                # them into one when the two views are unioned.
                seq += 1
                already = (held_share(text, held[where][read], (seq, ts)) if read else {})
                sha = digest(text)
                same = came[where].get((ident, sha))
                came[where][(ident, sha)] = (seq, ts)
                if copy:
                    continue
                a = Admission(session, project, ident, tool, n, sha,
                              turns[(session, agent)], read, seq,
                              agent, f"{parts[(session, agent)]} {lane}", already,
                              calls.get((session, agent), ""), ts, same)
                key = (session, ident)
                r = rep.repeats.get(key)
                if r is None:
                    r = rep.repeats[key] = Repeat(ident, tool, session, project)
                    if tool in ("Bash", "Grep", "Glob"):
                        # Which files it read is not known, so any edit might have
                        # been what it was run again for.
                        r.edits[""] = edited[session]
                r.admissions.append(a)
                if read:
                    group = _path_group(rep, session, project, read)
                    group.admissions.append(a)
                    r.edits[read] = group.edits
                rc = rep.recurring.get(ident)
                if rc is None:
                    rc = rep.recurring[ident] = Recurring(ident, tool)
                if session not in rc.sessions:
                    rc.sessions.add(session)
                    rc.contexts.append(a.key)
                    rc.tokens += n
                    rc.shas.add(a.sha)
    return rep


def avoidable_admissions(rep: RereadReport, *, min_tokens: int = MIN_RESULT_TOKENS,
                         whole: bool = False) -> list[Admission]:
    """Every admission both views agree was avoidable, counted once.

    The set `recoverable` prices. Exposed separately because a replay needs the
    admissions themselves rather than their dollars: `evaluate.replay.plan`
    subtracts them from what each turn admitted and re-prices the whole
    session, which is a different question from "what did they cost" and the
    only one that answers "what would installing the guard have been worth".

    `whole` leaves out a result that brought anything new: a narrower read would
    have saved the rest of it, and refusing the call would not.
    """
    seen: set[int] = set()
    out: list[Admission] = []
    groups = [r.redundant for r in rep.with_repeats(min_tokens=min_tokens)]
    for p in rep.with_path_repeats(min_tokens=min_tokens):
        full = {a.seq: a.tokens for a in p.admissions}
        groups.append([a for a in p.unchanged
                       if not whole or a.tokens >= 0.95 * full[a.seq]])
    for admissions in groups:
        for a in admissions:
            if a.seq not in seen:
                seen.add(a.seq)
                out.append(a)
    return out


def avoidable_by_turn(rep: RereadReport, *,
                      min_tokens: int = MIN_RESULT_TOKENS) -> dict[tuple[str, str], int]:
    """`(context, message id) -> tokens` a guard refusing duplicates would not admit.

    The message is the one that made the call, so the tokens land in the next
    turn of that context: `plan.prepare` adds the one. By id, not by counting
    turns. The replay's turns leave out what has no price and what another file
    already held, and each one skipped moved every later repeat along by one.
    """
    out: dict[tuple[str, str], int] = defaultdict(int)
    for a in avoidable_admissions(rep, min_tokens=min_tokens, whole=True):
        out[(a.key, a.call)] += a.tokens
    return dict(out)


def _carry(sessions):
    from adder.measure.window.carry import Carry

    return Carry.measure(sessions) if sessions else Carry.default()


def _unnamed(block: int) -> str:
    """A subagent run recorded with no `agentId`: one, until the main chain speaks.

    Named as `replay.plan` names it, so the two find each other's.
    """
    return f"(unnamed {block})"


def _session_shape(sessions) -> dict[str, tuple[str, int]]:
    """context -> (model it mostly ran on, how many turns it ended up with).

    Keyed by session id for the conversation itself and `<session>:<agent>` for
    each subagent. One entry for the whole session carried every token for the
    subagents' turns as well.
    """
    out: dict[str, tuple[str, int]] = {}
    for sid, s in sessions.items():
        spent: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        turns: dict[str, int] = defaultdict(int)
        for t in s.turns:
            key = f"{sid}:{t.agent_id or _unnamed(turns[sid])}" if t.sidechain else sid
            spent[key][t.model] += t.cost()
            turns[key] += 1
        for key, by_model in spent.items():
            out[key] = (max(by_model, key=by_model.__getitem__), turns[key])
        out.setdefault(sid, (_settings.session_model(), 0))
    return out


def price_admissions(session: str, admissions, shape, carry, *,
                     on: date | None = None) -> float:
    """USD these copies cost: one write each, plus their carry."""
    total = 0.0
    for a in admissions:
        model, n_turns = shape.get(a.key) or (_settings.session_model(), 0)
        remaining = max(0, n_turns - a.turn)
        # `on` was accepted and dropped. A caller pricing a past window got
        # today's rates back with no sign that its argument had been ignored,
        # which is worse than not offering the parameter.
        total += carry.token_cost(a.tokens, model, remaining, on=on)
    return total


def price_repeat(r: Repeat, shape, carry, *, on: date | None = None) -> float:
    """USD the redundant copies cost: one write each, plus their carry."""
    return price_admissions(r.session, r.redundant, shape, carry, on=on)


def price_path(p: PathReads, shape, carry, *, on: date | None = None) -> float:
    """USD the re-reads of one file cost, edits excluded."""
    return price_admissions(p.session, p.unchanged, shape, carry, on=on)


def recoverable(rep: RereadReport, shape, carry, *,
                min_tokens: int = MIN_RESULT_TOKENS,
                on: date | None = None) -> tuple[float, int]:
    """(USD, admissions) both views agree were avoidable, counted once.

    The two overlap by construction: a `cat f` repeated verbatim is a redundant
    identity *and* a re-read of a path the session already held. Summing them
    would double-price exactly the calls the report is most confident about, so
    the admissions are unioned on `seq` first and priced afterwards.
    """
    rows: dict[str, list[Admission]] = defaultdict(list)
    avoidable = avoidable_admissions(rep, min_tokens=min_tokens)
    for a in avoidable:
        rows[a.session].append(a)
    total = sum(price_admissions(s, aa, shape, carry, on=on) for s, aa in rows.items())
    return total, len(avoidable)


def price_recurring(rc: Recurring, shape, carry, *, on: date | None = None) -> float:
    """USD the first admission of this identity costs, summed over sessions."""
    per = rc.mean_tokens
    total = 0.0
    for key in rc.contexts or rc.sessions:
        model, n_turns = shape.get(key) or (_settings.session_model(), 0)
        # A recurring read is learned early; charge it against most of the
        # session rather than assuming it lands at the end, which would make
        # every note look profitable.
        total += carry.token_cost(int(per), model, max(0, n_turns - 1), on=on)
    return total


def note_cost(tokens: int, sessions, *, model: str | None = None) -> float:
    """USD to hold a `tokens`-long note resident in every session instead."""
    from adder.measure.window.memory import Pricing

    return Pricing.measure(sessions, model=model).window_cost(tokens)


def breakeven_note_tokens(rc: Recurring, shape, carry, sessions, *,
                          model: str | None = None) -> int:
    """The largest note that is still cheaper than re-reading this every time.

    Below this many resident tokens, writing it down wins. Above it, the note
    is more expensive than the reads it replaces -- which is the case nobody
    checks, and the reason "just put it in CLAUDE.md" is not free advice.
    """
    from adder.measure.window.memory import Pricing

    p = Pricing.measure(sessions, model=model)
    per_token = p.window_cost(1_000) / 1_000.0
    if per_token <= 0:
        return 0
    return int(price_recurring(rc, shape, carry, on=None) / per_token)


def report(rep: RereadReport, sessions, *, top: int = 10,
           min_tokens: int = MIN_RESULT_TOKENS,
           min_sessions: int = RECURRING_SESSIONS, on: date | None = None) -> str:
    from adder.util.render import money, table, tokens, warn

    carry = _carry(sessions)
    shape = _session_shape(sessions)
    lines = [(f"  {rep.admissions:,} tool results across {rep.files:,} transcripts "
              f"· {tokens(rep.total_tokens)} admitted")]

    repeats = rep.with_repeats(min_tokens=min_tokens)
    priced = sorted(((r, price_repeat(r, shape, carry, on=on)) for r in repeats),
                    key=lambda kv: -kv[1])
    waste = sum(c for _, c in priced)

    files = rep.with_path_repeats(min_tokens=min_tokens)
    priced_files = sorted(((p, price_path(p, shape, carry, on=on)) for p in files),
                          key=lambda kv: -kv[1])
    file_waste = sum(c for _, c in priced_files)

    lines.append("")
    if not priced and not priced_files:
        if rep.unpriced_shell():
            # The state this section exists to stop printing as a zero. On a
            # corpus that reads through the shell, "0 identities" and "these
            # reads are not in a shape this parser can name" are the same
            # sentence, and the first is the one that gets believed.
            lines.append(f"  {rep.shell_results:,} shell results are on record and "
                         "none of them named a file this parser could follow — so "
                         "this is\n  'not observed here', not 'nothing was "
                         "re-read'. `adder doctor --json` carries the same flag.")
        else:
            lines.append("  No content was admitted twice. Nothing to recover here.")
    elif not priced:
        lines.append("  No identity was admitted twice — but files were; see below.")
    else:
        lines.append(f"  Re-read: identical content admitted again — "
                     f"{money(waste)} across {len(priced)} identities")
        lines.append("")
        body = [[shorten(r.ident), r.calls, len(r.redundant),
                 tokens(r.redundant_tokens), money(c), r.session[:8]]
                for r, c in priced[:top]]
        lines += table(body, ["what was read again", "calls", "dup", "dup tok",
                              "cost", "session"], align="<>>>><")
        if len(priced) > top:
            rest = sum(c for _, c in priced[top:])
            lines.append(f"    … {len(priced) - top} more, {money(rest)}")

    if priced_files:
        lines += ["", (f"  Read again: lines of a file the context already held — "
                       f"{money(file_waste)} across {len(priced_files)} files"), ""]
        body = [[shorten(f"file:{p.path}"), "+".join(p.tools)[:12], p.calls,
                 len(p.unchanged), tokens(p.unchanged_tokens), money(c),
                 p.session[:8]]
                for p, c in priced_files[:top]]
        lines += table(body, ["file read again", "how", "reads", "extra",
                              "extra tok", "cost", "session"], align="<<>>>><")
        if len(priced_files) > top:
            rest = sum(c for _, c in priced_files[top:])
            lines.append(f"    … {len(priced_files) - top} more, {money(rest)}")
        lines.append("")
        lines.append("    `extra tok` is only the lines already held; new lines "
                     "from the same file are not counted.")
        lines.append("    Reads that followed an `Edit` or `Write` of the same "
                     "file are excluded — those were correct. An edit made\n"
                     "    outside the session, or by `sed -i`, is not visible "
                     "here, so treat this as the upper bound of the two.")
        if priced:
            # The two tables overlap wherever one command repeated verbatim.
            # Printing two figures a reader would naturally add is the kind of
            # wrong number this project treats as worse than no number.
            lines.append("    The two tables overlap: a command repeated "
                         "verbatim is in both. They are unioned, not summed —\n"
                         "    `--json` reports the union as `recoverable`.")

    cands = rep.memory_candidates(min_tokens=min_tokens,
                                  min_sessions=min_sessions)
    if cands:
        lines += ["", ("  Recurring across sessions — each session paid to learn "
                       "the same thing:"), ""]
        body = []
        for rc in cands[:top]:
            cost = price_recurring(rc, shape, carry, on=on)
            be = breakeven_note_tokens(rc, shape, carry, sessions)
            body.append([shorten(rc.ident, 46), rc.n_sessions, tokens(int(rc.mean_tokens)),
                         money(cost), f"{be:,} tok"])
        lines += table(body, ["what is re-learned", "sessions", "tok each",
                              "cost", "note budget"], align="<>>><")
        lines.append("")
        lines.append("    `note budget` is the largest resident note that still "
                     "beats re-reading it (`adder memory --what-if`).")

    stale = sum(r.superseded_tokens for r in rep.repeats.values())
    if stale:
        lines += ["", (f"  {tokens(stale)} of superseded copies are still resident: "
                       "content a later call replaced but nothing evicted. Not "
                       "recoverable by skipping a call — only by compacting or "
                       "restarting.")]
    # The union, not the sum: a `cat` repeated verbatim appears in both tables.
    total, _ = recoverable(rep, shape, carry, min_tokens=min_tokens, on=on)
    if total > 1.0:
        lines += ["", warn(f"  {money(total)} was spent admitting content the "
                           "context already held.")]
    return "\n".join(lines)


def _json(rep: RereadReport, sessions, *, top: int, min_tokens: int,
          min_sessions: int = RECURRING_SESSIONS) -> str:
    carry = _carry(sessions)
    shape = _session_shape(sessions)
    repeats = rep.with_repeats(min_tokens=min_tokens)
    priced = sorted(((r, price_repeat(r, shape, carry)) for r in repeats),
                    key=lambda kv: -kv[1])
    cands = rep.memory_candidates(min_tokens=min_tokens,
                                  min_sessions=min_sessions)
    files = rep.with_path_repeats(min_tokens=min_tokens)
    total, n_admissions = recoverable(rep, shape, carry, min_tokens=min_tokens)
    return json.dumps({
        "files": rep.files,
        "admissions": rep.admissions,
        "admitted_tokens": rep.total_tokens,
        "redundant_tokens": rep.redundant_tokens,
        "recoverable": round(total, 4),
        "recoverable_admissions": n_admissions,
        # `recoverable` is the union of the two views below, so the two
        # sections do not sum to it and are not meant to.
        "recoverable_identities": round(sum(c for _, c in priced), 4),
        "shell_results": rep.shell_results,
        "shell_results_naming_a_file": rep.shell_read_results,
        "shell_reads_unobservable": rep.unpriced_shell(),
        "files_read_again": [
            {"path": p.path, "session": p.session, "project": p.project,
             "tools": p.tools, "reads": p.calls,
             "repeat_calls": len(p.repeats),
             "repeat_tokens": p.repeat_tokens,
             "unchanged_calls": len(p.unchanged),
             "unchanged_tokens": p.unchanged_tokens,
             "cost": round(price_path(p, shape, carry), 4)}
            for p in files[:top]
        ],
        "repeats": [
            {"identity": r.ident, "tool": r.tool, "session": r.session,
             "project": r.project, "calls": r.calls,
             "duplicate_calls": len(r.redundant),
             "duplicate_tokens": r.redundant_tokens,
             "superseded_tokens": r.superseded_tokens,
             "cost": round(c, 4)}
            for r, c in priced[:top]
        ],
        "recurring": [
            {"identity": rc.ident, "tool": rc.tool, "sessions": rc.n_sessions,
             "tokens_each": int(rc.mean_tokens), "stable": rc.stable,
             "cost": round(price_recurring(rc, shape, carry), 4),
             "note_budget_tokens": breakeven_note_tokens(rc, shape, carry, sessions)}
            for rc in cands[:top]
        ],
    })


def main(argv: list[str] | None = None) -> int:
    import argparse

    from adder.core.filters import add_arguments as add_window
    from adder.core.filters import load as load_window

    ap = argparse.ArgumentParser(
        prog="adder.reread",
        description="Content the agent admitted to context more than once, and "
                    "the reads that recur across sessions a note could replace.")
    add_window(ap)
    ap.add_argument("--top", type=positive_int, default=10, metavar="N",
                    help="rows per section (default: %(default)s)")
    ap.add_argument("--min-tokens", type=int, default=MIN_RESULT_TOKENS,
                    metavar="TOK",
                    help="ignore results smaller than this (default: %(default)s)")
    ap.add_argument("--min-sessions", type=int, default=RECURRING_SESSIONS,
                    metavar="N",
                    help="sessions an identity must appear in to count as "
                         "recurring (default: %(default)s)")
    ap.add_argument("--json", action="store_true", help="machine-readable")
    a = ap.parse_args(argv)
    # `root_of`: the argument if one was given, else the `root`
    # setting. Resolved here so two commands cannot disagree
    # about which transcript directory `adder config` names.
    a.root = str(_root_of(a))

    sessions, window = load_window(a)
    rep = scan(a.root, window=window if window.active else None)
    # See `Window.ignores_model`: a `tool_result` block carries no model, so a
    # model filter cannot reach this scan. Said out loud rather than silently
    # widening the report.
    note = ("  note: --model-filter is not applied here — a tool result carries "
            "no model" if window.ignores_model else "")
    if a.json:
        print(_json(rep, sessions, top=a.top, min_tokens=a.min_tokens,
                    min_sessions=a.min_sessions))
        return 0
    print()
    if note:
        print(note)
    print(report(rep, sessions, top=a.top, min_tokens=a.min_tokens,
                 min_sessions=a.min_sessions))
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
