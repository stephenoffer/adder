"""Parse Claude Code transcripts into per-turn cost records.

Transcripts live at ~/.claude/projects/<slug>/<session-uuid>.jsonl, one JSON
object per line. Assistant records carry `message.usage` with the exact token
accounting we need, so cost here is measured, not estimated.

Three correctness details that change the totals
------------------------------------------------
* **Deduplication.** A transcript can replay the same assistant record -- retries,
  resumed sessions, sidechain files that restate parent turns. Counting them
  twice inflates every downstream figure. Records are keyed by message id.
* **Cache TTL.** `usage.cache_creation` breaks writes into 5m and 1h buckets,
  priced at 1.25x and 2.00x. Assuming 5m everywhere understates any session
  using the 1h cache by up to 60% of its write cost.
* **Fast mode.** Opus 5 fast mode bills at $10/$50, double standard. A
  transcript recorded under `/fast` is twice as expensive as the price table
  says unless the tier is read off the record.

Parsing is cached by (path, mtime, size) so the prompt hook can re-read 169
transcripts without a measurable pause.
"""

from __future__ import annotations

import contextlib
import json
import os
import pickle
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

from adder.core.filters import day_of
from adder.pricing.cost import Rates
from adder.pricing.prices import US_RESIDENCY_MULT, UnsupportedSpeedError, is_synthetic
from adder.pricing.registry import (
    FAST_MODE_ON,
    UnknownModelError,
    context_limit,
    is_priced,
    resolve,
)
from adder.util.homepath import HomeDefault
from adder.util.when import parse_iso

# Import-time values, kept because tests repoint them by assignment. Read them
# through `default_root()` and `cache_path()`, which follow `HOME`; see
# `util.homepath`.
_ROOT = HomeDefault(".claude", "projects")
DEFAULT_ROOT = _ROOT.at_import
_CACHE = HomeDefault(".claude", ".adder-trace-cache")
# The built-in location. `cache_path()` is what the read/write pair uses: it
# lets an explicitly-configured `trace_cache` setting win, which this constant
# alone cannot, because it is read once at import -- so `adder config` reported
# a path the code never opened.
CACHE_PATH = Path(os.environ.get("ADDER_TRACE_CACHE", _CACHE.at_import))


def default_root() -> Path:
    """Claude Code's transcript directory under the home directory as of now."""
    return _ROOT.live(DEFAULT_ROOT)


def cache_path() -> Path:
    """Where the parse cache lives, resolved per call."""
    try:
        from adder.core.settings import configured_path

        return configured_path("trace_cache", _CACHE.live(CACHE_PATH))
    except Exception:
        return _CACHE.live(CACHE_PATH)
CACHE_VERSION = 28  # 28: Copilot, Cline, Goose, Kilo Code and Pi are read, and traces in the current OpenTelemetry spelling; 27: a compaction summary is not a typed prompt; 26: so do skipped turns; 25: turns name the conversation they were forked from; 24: skipped turns keep their token counts; 23: an unanswered prompt is replaced by a later one; 22: turns say when a person typed what they answer; 21: two compactions around a skipped turn are one; 20: turns name the compaction before them; 19: a compaction before a turn that is not kept is kept; 18: turns say when their subagent took the default model; 17: turns say when a compaction preceded them; 16: Codex turns name their provider, OpenCode output holds its reasoning; 15: `Skipped` to the quarter hour, fast mode with no rate is skipped; 14: turns carry `agent_type`; 13: skipped turns are `Skipped` groups, turns carry `geo`; 12: turns carry `cache_write_1h`; 11: `final`; bumped when Codex, Gemini CLI and OpenCode transcripts became readable


# Directories people keep repositories in. `project_name` drops one of these
# from the front of a label, because in a list of forty projects under
# ~/Desktop the word "Desktop" is on every row and tells the reader nothing.
_CONTAINERS = ("Desktop", "Documents", "Downloads", "Projects", "projects", "Code",
               "code", "src", "dev", "repos", "git", "github", "GitHub", "workspace",
               "work")


def project_slug(path: Path) -> str:
    """The `~/.claude/projects/<slug>` directory a transcript belongs to.

    A subagent's transcript is not a child of the slug: it sits at
    `<slug>/<session>/subagents/agent-*.jsonl`. Taking `path.parent.name`
    for every file labelled all of those turns project "subagents", and since
    a subagent turn carries its parent's session id, a session whose subagent
    file happened to be read first was labelled "subagents" as a whole -- the
    second most expensive "project" on the machine this was found on.
    """
    parent = path.parent
    if parent.name == "subagents" and len(path.parents) >= 3:
        return path.parents[2].name
    return parent.name


def project_name(slug: str) -> str:
    """A project slug as a person would name it, for display only.

    Claude Code names the directory after the working directory with every
    non-alphanumeric character turned into `-`, so `~/Desktop/wolfgang-v2`
    becomes `-Users-jo-smith-Desktop-wolfgang-v2`. Reports that truncated that
    to fit a column showed `phen-offer-Desktop-wolfgang-v2`: the left end of
    the name cut off and the part that identifies the project buried at the end.

    The encoding is lossy (a `/` and a `-` both become `-`), so this does not
    try to recover the path. It drops the home prefix and then one container
    directory, and only when that directory exists -- and not when the whole
    remainder is itself a directory in home, which is `~/code-review` and not
    `review` under `~/code`. Keys, filters and JSON keep the slug unchanged;
    this is for what a person reads.
    """
    home = Path.home()
    home_slug = "".join(ch if ch.isalnum() else "-" for ch in str(home))
    if slug == home_slug:
        return "~"
    if not slug.startswith(home_slug + "-"):
        return slug.lstrip("-") or slug
    rest = slug[len(home_slug) + 1:]
    if not rest or (home / rest).exists():
        return rest or slug
    for c in _CONTAINERS:
        if rest.startswith(c + "-") and len(rest) > len(c) + 1 and (home / c).is_dir():
            return rest[len(c) + 1:]
    return rest


# What counts as a compaction rather than a wobble.
#
# Any turn whose context is smaller than the previous turn's is a candidate, and
# most candidates are not compactions: measured here, 122 turns out of 20,524
# show a context drop and only 7 are auto-compactions. The rest are small dips
# from branch resumption and sidechain accounting, clustered between 0.65x and
# 0.98x of the previous context.
#
# Auto-compaction is triggered by the context limit, so the detector keys on
# that: the context has to have been near the model's ceiling AND have lost most
# of itself. The 7 real events all sit at 999.5K-999.9K dropping to 4-6%.
#
# Defined here rather than in `measure.window.carry`, where it was written,
# because `Session.compactions` needs it and `core` may not import `measure`.
# `carry` and `compact` import it from here, so there is one definition: a
# second implementation of "was that a compaction" is exactly the disagreement
# this repo has already paid for.
COMPACT_TRIGGER_FRACTION = 0.60          # of the model's context limit
COMPACT_MAX_SURVIVAL = 0.50              # a compaction loses at least half


def is_compaction(prev_ctx: int, ctx: int, model: str) -> bool:
    """A context drop that is an auto-compaction rather than a wobble.

    False where the model's window is not known. Some models have a price and no
    published window, Grok 4 for one, and one drop in context there raised a
    `TypeError` through every report that counts compactions.
    """
    if prev_ctx <= 0 or ctx >= prev_ctx:
        return False
    try:
        limit = context_limit(model)
    except UnknownModelError:
        return False
    return (limit is not None and prev_ctx >= COMPACT_TRIGGER_FRACTION * limit
            and ctx / prev_ctx <= COMPACT_MAX_SURVIVAL)


# A context back at this share of its old size within this many turns was never
# compacted: refilling 700K tokens takes hundreds of turns. It is a short side
# request recorded in the main chain between two turns of the long one. 15 of
# 198 drops here, 10 in one session, and each was priced as a compaction whose
# rebuild bought nothing.
REBOUND_SHARE = 0.9
REBOUND_TURNS = 5


def compaction_turns(turns: list[Turn]) -> list[int]:
    """Indices in one chain of turns whose context a compaction had just cut.

    The one definition of "this session compacted". Claude Code's own record of
    it, where the chain has one. The rest is for transcripts that do not:
    `is_compaction` sees two turns and cannot tell a compaction from a detour;
    this sees what followed.

    The shape alone was used for every transcript, and looks for a context past
    60% of the model's limit. On a 1M window Claude Code compacts half of them
    below 370K, so 185 were found where 739 are on record.
    """
    if any(t.compacted for t in turns):
        # Once each. A resumed session's file can repeat the record, and there it
        # comes before a different turn.
        seen: set[str] = set()
        out = []
        for i, t in enumerate(turns):
            if (i and t.compacted and t.compacted not in seen
                    and t.context < turns[i - 1].context):
                seen.add(t.compacted)
                out.append(i)
        return out
    return [i for i in range(1, len(turns))
            if is_compaction(turns[i - 1].context, turns[i].context, turns[i].model)
            and not any(t.context >= REBOUND_SHARE * turns[i - 1].context
                        for t in turns[i + 1:i + 1 + REBOUND_TURNS])]


@dataclass
class Turn:
    session: str
    project: str
    model: str
    uncached_in: int
    cache_read: int
    cache_write: int
    out: int
    thinking: int
    sidechain: bool
    ts: str | None = None
    ttl: str = "5m"              # dominant cache-write TTL for this turn
    speed: str = "standard"      # "fast" bills at 2x on Opus 5
    msg_id: str = ""             # dedup key
    tools: tuple[str, ...] = ()  # tool names invoked this turn
    effort: str = ""             # reasoning effort the record was produced at
    # Which subagent produced this turn. Present on every sidechain record and
    # empty on main-chain ones. It is the only field that separates one
    # subagent run from the next: they share the parent's session id, so
    # grouping them any other way merges them.
    agent_id: str = ""
    # What kind of subagent it was ("Explore", "general-purpose"), from the
    # `agent-*.meta.json` Claude Code writes beside the transcript. Empty on the
    # main chain and where there is no such file.
    agent_type: str = ""
    # Whether that file shows the subagent running on whatever model is the
    # default: none was named for it, and it is not a kind that ignores the
    # default. These are the runs `CLAUDE_CODE_SUBAGENT_MODEL` can move.
    agent_default: bool = False
    # Whether any record of this message carried a `stop_reason`. Claude Code
    # writes one when the stream completes, and from mid-September 2026 it
    # stopped writing that record for most subagent messages: 95% of them on
    # the author's machine end at the stream-start record, whose output count
    # is ~10 tokens. Input and cache fields there are already final; output is
    # not, and nothing in the transcript says what it was. So the turn is kept,
    # and flagged, and the reports say their subagent output is a lower bound.
    final: bool = True
    # Of `cache_write`, how many tokens went to the 1h TTL, when the record
    # breaks writes down by TTL; None when it does not, and then the whole
    # write is priced at `ttl`. A turn that wrote both was priced entirely at
    # whichever bucket was larger: 22% off on 100K at 5m plus 90K at 1h, in a
    # direction that flipped with which bucket won.
    cache_write_1h: int | None = None
    # "us" when the request was pinned to US inference, which bills at 1.1x.
    geo: str = ""
    # The compaction Claude Code recorded in this context since its last turn: the
    # record's id, or this turn's where it has none. "" for no compaction.
    compacted: str = ""
    # The first reply to something a person typed, in a session a person was at. Not
    # a tool result, a task reporting back, a command, or a `claude -p` job.
    typed: bool = False
    # The conversation this turn was copied from. `/branch` writes the parent's
    # records again under a new session id, and nothing was billed for them.
    forked: str = ""

    @property
    def context(self) -> int:
        """Tokens the model had to read this turn."""
        return self.uncached_in + self.cache_read + self.cache_write

    @property
    def total_tokens(self) -> int:
        """Everything billed this turn, both directions."""
        return self.context + self.out

    def admitted_since(self, prev: Turn) -> int:
        """Tokens this turn brought in that its context did not have at `prev`.

        Growth, but no more than was sent as new. Two streams can share a chain,
        one at 719K tokens and one at 60K, and every step back to the larger was
        read as 658K tokens admitted at once when 317 were and the rest came from
        the cache. A turn that says nothing was new has not said, and is taken at
        its growth.
        """
        grew = max(0, self.context - prev.context)
        return min(grew, (self.cache_write + self.uncached_in) or grew)

    @property
    def rebuilt(self) -> int:
        """Tokens this turn wrote into the cache, however the provider reports it.

        Explicit caching (Anthropic) reports the write as `cache_write`.
        Automatic caching (OpenAI, Google) reports none: the prefix that missed
        is billed as plain input, and that is where the cache gets rebuilt.
        Reading only `cache_write` made every rebuild on those providers
        invisible, so `adder cache` on a Codex history found no misses and a
        100% hit rate on sessions that had re-sent their prefix at full price.
        """
        if self.cache_write:
            return self.cache_write
        from adder.pricing.providers import AUTOMATIC
        from adder.pricing.registry import provider_for

        return self.uncached_in if provider_for(self.model).cache_style == AUTOMATIC else 0

    @property
    def cache_hit_rate(self) -> float:
        """Share of this turn's input that was read from cache rather than paid for.

        The per-turn version of the number `adder cache` reports in aggregate.
        A turn with no input at all is 0.0, not a division error.
        """
        return self.cache_read / self.context if self.context else 0.0

    def pricing_date(self, on: date | None = None) -> date | None:
        """The date to price this turn at: the caller's, or the turn's own.

        A recorded turn was billed on the day it ran, so that is the day it has
        to be priced on. Resolving `None` to *today* -- which is what every rate
        lookup does by default -- makes a measurement of the past change when
        the price list does: had Sonnet 5's introductory $2/$10 reverted to
        $3/$15 after 2026-08-31 as announced, every Sonnet turn already on disk
        would have reported 1.5x what it actually cost from 1 September, with
        nothing in the repo having changed. Passing `on` explicitly still overrides this, which
        is what `cost_on` is for -- "what would this history cost at today's
        rates" is a different and legitimate question.

        Undated turns fall back to the old behaviour; there is nothing better
        to use, and `filters.Window` already reports how many it dropped.
        """
        if on is not None:
            return on
        w = self.when
        return w.date() if w is not None else None

    def rates(self, on: date | None = None, *, ttl: str | None = None) -> Rates:
        """This turn's provider rates, resolved on the date the turn ran.

        The canonical accessor. Every module that prices a recorded turn should
        come through here rather than calling `Rates.for_model(t.model, ...)`
        with an `on` of None, which silently means *today*: `cost()` below
        resolves the turn's own date, so a direct call would price the same turn
        differently from the same turn's `cost()` the day an introductory rate
        expires. They agree only while every rate in the table is stable, which
        is exactly the assumption `prices.py` exists to refuse.

        `ttl` overrides the turn's recorded TTL, for the cache simulator, which
        asks what this turn *would* have cost under a different setting. The
        date and the speed still come from the turn: those are facts about what
        ran, not parameters of the question.
        """
        r = Rates.for_model(self.model, ttl=ttl or self.ttl,
                            on=self.pricing_date(on), speed=self.speed,
                            prompt=self.context)
        # Only on the vendor's own price: a regional cloud id already carries it.
        if self.geo == "us" and resolve(self.model).first_party:
            return r.scaled(US_RESIDENCY_MULT)
        return r

    def write_split(self) -> tuple[int, int]:
        """(5m tokens, 1h tokens) of this turn's cache write, when recorded."""
        hour = min(self.cache_write, max(0, self.cache_write_1h or 0))
        return self.cache_write - hour, hour

    # The three below take the turn's `rates(on)` when the caller already has
    # them. A lookup per figure was eight a turn, and `savings` over 400K turns
    # spent 40% of its time looking up rates it had just looked up.

    def cache_write_cost(self, on: date | None = None, *, at: Rates | None = None) -> float:
        """The cache write, each TTL bucket at its own rate."""
        if not self.cache_write:
            return 0.0
        at = at or self.rates(on)
        if self.cache_write_1h is None:
            return self.cache_write * at.cache_write / 1_000_000
        return sum(n * (at if ttl == self.ttl else self.rates(on, ttl=ttl)).cache_write
                   for n, ttl in zip(self.write_split(), ("5m", "1h"), strict=True)
                   if n) / 1_000_000

    def cost(self, on: date | None = None) -> float:
        """The two halves below, and nothing else.

        It used to be a third expression of the same arithmetic. One premium
        added to one of the three -- a long prompt, a residency rate -- was
        enough to make a total disagree with its own breakdown.
        """
        at = self.rates(on)
        return self.input_cost(on, at=at) + self.output_cost(on, at=at)

    def input_cost(self, on: date | None = None, *, at: Rates | None = None) -> float:
        """Everything this turn paid on the input side, at its provider's rates.

        The three input terms are priced separately because on most providers
        they are three different prices, and on some they are the same price.
        Under automatic caching a cache write is billed as plain input, so a
        report that applied Anthropic's 1.25x premium to an OpenAI transcript
        invented 25% of spend that was never charged.
        """
        r = at or self.rates(on)
        return (
            self.uncached_in * r.inp
            + self.cache_read * r.cache_read
        ) / 1_000_000 + self.cache_write_cost(on, at=r)

    def rewrite_waste(self, on: date | None = None) -> float:
        """USD paid above a cache read, had this turn's write been a hit."""
        at = self.rates(on)
        return (self.cache_write_cost(on, at=at)
                - self.cache_write * at.cache_read / 1_000_000)

    def output_cost(self, on: date | None = None, *, at: Rates | None = None) -> float:
        return self.out * (at or self.rates(on)).out / 1_000_000

    def thinking_cost(self, on: date | None = None) -> float:
        """Output spend on reasoning tokens. The part `effort` controls."""
        return self.thinking * self.rates(on).out / 1_000_000

    @property
    def when(self) -> datetime | None:
        return _parse_ts(self.ts)


def _parse_ts(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return parse_iso(str(ts))
    except (ValueError, TypeError, AttributeError):
        return None


def _ordered(dt: datetime) -> datetime:
    """`dt` made comparable with every other turn's timestamp.

    Claude Code stamps UTC with a `Z`, so within one transcript every turn is
    offset-aware and ordering them is trivial. It stops being trivial the
    moment a foreign log is read: `ingest` accepts OpenAI and OTel exports
    whose timestamps carry no offset at all, and one session assembled from
    both shapes made `sorted()`, `min()` and `max()` raise *"can't compare
    offset-naive and offset-aware datetimes"* -- from `gaps()`, which decides
    the cache TTL, and from `started`/`ended`, which every report prints.

    A naive stamp is read as local, the same reading `filters.day_of` already
    gives it, so the two cannot disagree about which day a turn is from.
    """
    return dt if dt.tzinfo is not None else dt.astimezone()


@dataclass
class Session:
    id: str
    project: str
    turns: list[Turn] = field(default_factory=list)
    # How a forked conversation really opened: its parent's first turn, which is billed
    # to the parent. Its own first turn carries the history it was forked with, and that
    # was taken for a system prompt nobody could shrink.
    opened: Turn | None = None

    @property
    def cost(self) -> float:
        return sum(t.cost() for t in self.turns)

    def cost_on(self, on: date | None = None) -> float:
        """Priced at a specific date, so intro-rate expiry is visible."""
        return sum(t.cost(on) for t in self.turns)

    @property
    def n_turns(self) -> int:
        return len(self.turns)

    @property
    def main_turns(self) -> list[Turn]:
        """The turns of the conversation itself, with subagent turns removed.

        A sidechain turn belongs to a different context: it has its own, much
        smaller prefix, its own model, and its own opening. Five separate
        reports had each grown their own `[t for t in s.turns if not
        t.sidechain]`, and the ones that had not were each wrong in a different
        way -- a subagent's prompt reported as the session's irreducible floor,
        a subagent's opening measured as the session's restart cost, the step
        down into a subagent counted as a compaction of the parent.

        Falls back to every turn when a session is nothing but sidechain
        records, so a caller always has something to describe.
        """
        main = [t for t in self.turns if not t.sidechain]
        return main or list(self.turns)

    @property
    def chains(self) -> list[list[Turn]]:
        """The turns of each context window: the conversation, then each subagent.

        A session's subagents were taken together as one chain. Each opens a
        window of its own and writes all of it, so every one after the first
        read as a cache lost and rebuilt. Those with no `agent_id` are one run
        until the conversation speaks again.
        """
        main: list[Turn] = []
        side: dict[str, list[Turn]] = {}
        for t in self.turns:
            if t.sidechain:
                side.setdefault(t.agent_id or f"(unnamed {len(main)})", []).append(t)
            else:
                main.append(t)
        return [c for c in (main, *side.values()) if c]

    @property
    def peak_context(self) -> int:
        return max((t.context for t in self.turns), default=0)

    @property
    def avg_context(self) -> int:
        return sum(t.context for t in self.turns) // max(1, len(self.turns))

    @property
    def base_context(self) -> int:
        """Smallest main-chain context: system prompt, tools, CLAUDE.md. Irreducible.

        Main chain only. A subagent starts with its own, much smaller prompt, so
        a session with any delegation reported that subagent's floor as the
        floor of the main conversation -- a number no main-chain turn ever had.
        On this corpus it affects 4 of 105 sessions and halves the figure in
        each. It is not cosmetic: `debt.decompose_read_cost` multiplies this by
        the turn count to get the irreducible baseline, and everything it does
        not claim as irreducible becomes the "addressable pool" that every
        verbosity saving is scaled by. Understating the floor overstates the
        pool.

        A session that is nothing but sidechain turns falls back to those, since
        there is no main chain to describe.
        """
        was = [self.opened.context] if self.opened else []
        return min(was + [t.context for t in self.main_turns], default=0)

    @property
    def models(self) -> set[str]:
        return {t.model for t in self.turns}

    @property
    def out_tokens(self) -> int:
        return sum(t.out for t in self.turns)

    @property
    def thinking_tokens(self) -> int:
        return sum(t.thinking for t in self.turns)

    @property
    def started(self) -> datetime | None:
        times = [_ordered(t.when) for t in self.turns if t.when]
        return min(times) if times else None

    @property
    def ended(self) -> datetime | None:
        times = [_ordered(t.when) for t in self.turns if t.when]
        return max(times) if times else None

    @property
    def wall_seconds(self) -> float:
        """Wall-clock span of the session. 0.0 when the turns carry no timestamps.

        Not the same as time spent computing: most of a long session is a human
        reading. It is the denominator for burn rate, and the thing that decides
        whether a 5m cache TTL could ever have survived between turns.
        """
        a, b = self.started, self.ended
        return (b - a).total_seconds() if a and b else 0.0

    def cost_by_model(self, on: date | None = None) -> dict[str, float]:
        out: dict[str, float] = defaultdict(float)
        for t in self.turns:
            out[t.model] += t.cost(on)
        return dict(out)

    def gaps(self) -> list[float]:
        """Seconds between consecutive turns of each context, in time order.

        Drives the TTL decision. A cache belongs to one context: a subagent at
        work does not keep its parent's warm.

        Sorted, not filtered. A session's turns are not guaranteed monotonic on
        disk -- a resumed conversation is assembled from two transcript files
        and sidechain records interleave with the parent's -- and the previous
        version dropped any pair that went backwards instead of ordering them.
        Dropping a pair does not remove a gap, it *merges* two: turns at 0, 10,
        5, 15 minutes reported two 600s gaps where the real sequence has three
        of 300s. That lands on the wrong side of the 300s 5m TTL boundary, which
        is the single thing this number is used to decide.
        """
        return [(b - a).total_seconds() for chain in self.chains
                for a, b in pairwise(sorted(_ordered(t.when) for t in chain if t.when))]

    def median_gap(self) -> float:
        g = self.gaps()
        return statistics.median(g) if g else 0.0

    def cache_misses(self) -> list[Turn]:
        """Turns that rewrote more than they read: an expired or invalidated cache.

        The first turn of a session legitimately writes everything. After that, a
        write-dominant turn means the prefix was rebuilt at 1.25x instead of
        being read at 0.10x.

        Each chain is skipped past its own first turn, not just the session's. A
        subagent opens a fresh context and writes all of it, by construction and
        for the same reason -- and that turn sits at some index past zero in the
        combined list, so it was being reported as a rebuild of a cache that had
        never existed.
        """
        out: list[Turn] = []
        for chain in self.chains:
            for t in chain[1:]:
                if t.rebuilt > t.cache_read and t.rebuilt > 10_000:
                    out.append(t)
        return out

    def compactions(self) -> int:
        """Auto-compactions observed on this session's main chain.

        Uses the same detector as `carry` and `compact` rather than a private
        "context dropped by 40%" rule. That rule is the one `is_compaction`
        exists to replace: it counts branch-resumption dips, which outnumber
        real compactions 15 to 1, and it counted the step down from a parent
        turn to a subagent turn as a compaction of the parent's context. On this
        machine it reported 13 events where there were 9, one of them nothing
        but a main-to-sidechain boundary.

        Walked on the main chain only, for the same reason: a subagent's context
        is not this session's context, and the drop into one is not a loss.
        """
        return len(compaction_turns(self.main_turns))


def _count(v) -> int:
    """A non-negative token count from a usage field, whatever it holds.

    `x or 0` handles a missing or null field and nothing else. These records
    come from `~/.claude/projects`, which this tool reads and does not write,
    and a single field holding a string or a dict propagated into `Turn` and
    raised a `TypeError` from inside `cost()` -- taking down the read of the
    whole transcript, not just its own record. `ingest._int` already hardened
    the same coercion for foreign logs; a Claude Code record deserves the same
    treatment for the same reason.
    """
    if v is None or isinstance(v, bool):
        return 0
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return 0
    if f != f or f in (float("inf"), float("-inf")):
        return 0
    try:
        n = int(f)
    except (TypeError, ValueError, OverflowError):
        return 0
    return n if n > 0 else 0


def _dominant_ttl(usage: dict) -> str:
    """Which cache TTL this turn mostly used.

    `usage.cache_creation` splits writes into ephemeral_5m/1h buckets. Absent
    that breakdown, 5m is the Claude Code default.
    """
    cc = usage.get("cache_creation") or {}
    if not isinstance(cc, dict):
        return "5m"
    # `_count`, not `or 0`. The bucket values come off the same untrusted
    # record every other usage field does, and a string or a dict in one of
    # them raised a TypeError from the `>` below -- which is raised while
    # building the Turn, so it took down the read of the whole transcript
    # rather than the one record that was malformed.
    five = _count(cc.get("ephemeral_5m_input_tokens"))
    hour = _count(cc.get("ephemeral_1h_input_tokens"))
    return "1h" if hour > five else "5m"


def _hour_bucket(usage: dict) -> int | None:
    """Tokens written at the 1h TTL, or None when the record has no breakdown."""
    cc = usage.get("cache_creation")
    if not isinstance(cc, dict) or not any(
            k in cc for k in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")):
        return None
    return _count(cc.get("ephemeral_1h_input_tokens"))


def _speed(msg: dict, usage: dict) -> str:
    s = usage.get("speed") or msg.get("speed")
    return "fast" if s == "fast" else "standard"


def _tools(msg: dict) -> tuple[str, ...]:
    content = msg.get("content")
    if not isinstance(content, list):
        return ()
    # `str()`, not the raw field. A tool name is a group key in `group_by` and
    # a member of the tuple `iter_file` dedups with `dict.fromkeys`, so a
    # record carrying a dict or a list there raised `unhashable type` from two
    # places that are nowhere near the record that caused it.
    return tuple(
        str(b.get("name", "")) for b in content
        if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name")
    )


# What an unpriced turn moved. It has no dollars to report, and a count of turns
# alone said nothing about how much work a report was missing.
VOLUME = ("uncached_in", "cache_read", "cache_write", "out")


class Skipped(NamedTuple):
    """Turns left out of the totals, grouped as finely as a window can ask.

    Named like a `Turn` where the two overlap, so `Window.keeps_turn` filters
    both. Without that, `trace --since 7d` reported every unpriced turn on
    disk as missing from seven days of spend.
    """

    model: str
    session: str
    project: str
    sidechain: bool
    # To the quarter hour. Every UTC offset is a multiple of that, so the local
    # day survives; to the hour, Indian time lost the first half hour of one.
    ts: str | None
    forked: str = ""

    @property
    def when(self) -> datetime | None:
        return _parse_ts(self.ts)

    @classmethod
    def of(cls, t: Turn) -> Skipped:
        when = t.when
        return cls(_unpriced_as(t) or t.model, t.session, t.project, t.sidechain,
                   when.replace(minute=when.minute // 15 * 15, second=0,
                                microsecond=0).isoformat() if when else None, t.forked)


def _unpriced_as(t: Turn) -> str:
    """What to call this turn in the tally of turns with no price; "" if it has one."""
    # `is_priced`, not `is_known`: the catalog knows ~70 models it has no price
    # for, and a turn kept on one raised from `cost()` and took the whole
    # `adder trace` down with it.
    if is_synthetic(t.model) or not is_priced(t.model):
        return t.model
    if t.speed == "fast":
        try:
            t.rates()
        except UnsupportedSpeedError:
            return f"{FAST_MODE_ON}{t.model}"
    return ""


def _turn_from_record(d: dict, path_stem: str, project: str) -> Turn | None:
    """The turn a record describes, whether or not its model has a price."""
    if d.get("type") != "assistant":
        return None
    msg = d.get("message")
    if not isinstance(msg, dict):
        return None
    usage = msg.get("usage")
    model = msg.get("model")
    # Both have to be the shape they claim to be, not merely truthy. A record
    # whose `usage` is a string or whose `model` is a number is not a turn this
    # tool can price, and reaching for `.get`/`.startswith` on one raised out
    # of `iter_file`, which has no handler -- so a single malformed record
    # silently ended the read of every turn after it in that transcript.
    if not isinstance(usage, dict) or not usage:
        return None
    if not isinstance(model, str) or not model:
        return None
    details = usage.get("output_tokens_details")
    if not isinstance(details, dict):
        details = {}
    return Turn(
        session=str(d.get("sessionId") or path_stem),
        project=project,
        model=model,
        uncached_in=_count(usage.get("input_tokens")),
        cache_read=_count(usage.get("cache_read_input_tokens")),
        cache_write=_count(usage.get("cache_creation_input_tokens")),
        out=_count(usage.get("output_tokens")),
        thinking=_count(details.get("thinking_tokens")),
        sidechain=bool(d.get("isSidechain")),
        ts=d.get("timestamp") if isinstance(d.get("timestamp"), str) else None,
        ttl=_dominant_ttl(usage),
        cache_write_1h=_hour_bucket(usage),
        speed=_speed(msg, usage),
        geo="us" if usage.get("inference_geo") == "us" else "",
        msg_id=str(msg.get("id") or d.get("requestId") or d.get("uuid") or ""),
        tools=_tools(msg),
        # Top-level on the record, not inside `message`. It is the only
        # transcript field that says how hard the model was told to think, and
        # `adder effort` re-fits the output-volume priors from it.
        effort=str(d.get("effort") or ""),
        agent_id=str(d.get("agentId") or ""),
        final=bool(msg.get("stop_reason")),
        forked=forked_from(d),
    )


def iter_file(path: Path, *, skip_unknown: bool = True,
              unknown: dict[str, int] | None = None) -> Iterator[Turn]:
    """Yield priced assistant turns from one transcript, deduplicated.

    A model with no price is counted into `unknown`, not just dropped. A launch
    newer than `prices.py` makes every total here quietly too small, which is
    the failure this project exists to avoid; `adder trace` prints the tally
    and `--strict` refuses to pass. The client's `<synthetic>` placeholders are
    counted the same way and are never turns.

    Counted after deduplication. Counting records reported one unpriced turn
    once per content block, the 1.78x mistake below made a second time.
    """
    for t in _all_turns(path):
        name = _unpriced_as(t)
        if not name:
            yield t
            continue
        if unknown is not None:
            unknown[name] = unknown.get(name, 0) + 1
        if not is_synthetic(t.model) and not skip_unknown:
            yield t


def forked_from(d: object) -> str:
    """The conversation this record was copied out of by a fork, or ""."""
    link = d.get("forkedFrom") if isinstance(d, dict) else None
    return str(link.get("sessionId") or "") if isinstance(link, dict) else ""


def _context_of(agent, sidechain) -> str:
    """Which context in one file a record belongs to; "" is the conversation."""
    return str(agent or "") or ("?" if sidechain else "")


# What Claude Code calls itself where a person is there to answer. `claude -p` and
# the SDKs are `sdk-cli` and `sdk-py`.
INTERACTIVE = ("cli", "claude-vscode")


def is_typed(prompt: object) -> bool:
    """Does this read as a person's prompt, not a command or a message Claude Code sends?"""
    s = prompt.lstrip() if isinstance(prompt, str) else ""
    return bool(s) and s[0] not in "/<[" and not s.startswith("Another Claude session")


def queued_by(d: dict) -> str | None:
    """Who sent this message while the agent was working: "" if it does not say.

    None if it is not such a message.
    """
    a = d.get("attachment")
    if (d.get("type") != "attachment" or not isinstance(a, dict)
            or a.get("type") != "queued_command" or a.get("commandMode") != "prompt"):
        return None
    origin = a.get("origin")
    return str(origin.get("kind") or "") if isinstance(origin, dict) else ""


def as_prompt(d: dict) -> dict:
    """A message typed while the agent was working, as the `user` record it would have been.

    Claude Code keeps those as attachments, and nothing here read one: 211 on one
    history. Only those marked as a person's. The same record carries other sessions'
    messages and task notifications, thousands of them, and some that do not say.
    """
    if queued_by(d) != "human":
        return d
    a = d["attachment"]
    return {**d, "type": "user", "origin": a["origin"],
            "uuid": a.get("source_uuid") or d.get("uuid"),
            "message": {"role": "user", "content": a.get("prompt")}}


def typed_record(d: object, *, unlabelled: bool = False) -> bool | None:
    """Is this `user` record a prompt somebody typed? None if it is no prompt at all.

    A compaction's summary is a `user` record too, and reads like one: 660 of the
    2,409 prompts this found on one history were summaries. `unlabelled` is the answer
    where the record does not say what started the session, as older ones do not.
    """
    if (not isinstance(d, dict) or d.get("type") != "user" or d.get("isSidechain")
            or d.get("isCompactSummary") or (d.get("isMeta") and not d.get("origin"))):
        return None
    started = d.get("entrypoint") or (INTERACTIVE[0] if unlabelled else None)
    if d.get("isMeta") or started not in INTERACTIVE:
        return False
    origin, msg = d.get("origin"), d.get("message")
    if isinstance(origin, dict) and origin.get("kind") != "human":
        return False
    said = msg.get("content") if isinstance(msg, dict) else None
    if isinstance(said, list):
        said = next((b.get("text") for b in said
                     if isinstance(b, dict) and b.get("type") == "text"), None)
    return is_typed(said)


def _same_message(prev: Turn, t: Turn) -> Turn:
    """Two records of one message as one turn: the fuller count, every tool call."""
    # The later record completed the stream if it counts more output. Keep the full
    # accounting, but merge the tool calls seen across every block record.
    keep = t if t.out > prev.out else prev
    keep.tools = tuple(dict.fromkeys(prev.tools + t.tools))
    keep.final = t.final or prev.final
    keep.compacted, keep.typed = prev.compacted, prev.typed
    return keep


def _carry_compactions(turns: list[Turn], path: Path) -> Iterator[Turn]:
    """One file's turns in order, with what only the whole file can say about each."""
    kind, default = _agent_kind(path)
    cut: dict[tuple[str, str], str] = {}
    for t in turns:
        # A turn with no price is dropped by every caller, and would take the
        # compaction before it along.
        where = t.session, _context_of(t.agent_id, t.sidechain)
        before = cut.pop(where, "")
        t.compacted = t.compacted or before
        if t.compacted and _unpriced_as(t):
            cut[where] = t.compacted
        if t.sidechain:
            t.agent_type, t.agent_default = kind, default
        yield t


class _Grouped:
    """One transcript's records, grouped into turns as they are read."""

    def __init__(self, path: Path, project: str) -> None:
        self.path, self.project = path, project
        self.best: dict[str, Turn] = {}
        # Position of each message's FIRST record, in the same counter space the
        # anonymous records use. An earlier version kept a separate `order` list and
        # looked positions up with `order.index()`, which was both quadratic and
        # wrong: the index into `order` is not comparable with the global counter,
        # so a record with no message id sorted next to an unrelated turn.
        self.pos: dict[str, int] = {}
        self.anonymous: list[tuple[int, Turn]] = []
        self.idx = 0
        self.cut: dict[tuple[str, str], str] = {}  # contexts compacted since their last turn
        self.boundaries: set[str] = set()   # a resumed session's file can repeat them
        self.typed = False                  # a person's prompt, not yet replied to

    def prompt(self, line: str) -> None:
        with contextlib.suppress(ValueError, RecursionError):
            said = typed_record(json.loads(line))
            # A later prompt replaces an unanswered one: interrupted, and
            # then woken hours on by a task, nobody had come back.
            self.typed = self.typed if said is None else said

    def record(self, line: str) -> None:
        try:
            d = json.loads(line)
        except (ValueError, RecursionError):
            return
        if isinstance(d, dict) and d.get("subtype") == "compact_boundary":
            self.boundary(d)
            return
        try:
            t = _turn_from_record(d, self.path.stem, self.project)
        except Exception:
            # A record this reader cannot make sense of costs one turn, not
            # the rest of the file. There is no handler above this: the
            # generator is consumed inside `load_sessions`, so an exception
            # here ends the read of every later turn in the transcript and
            # reports the shortfall as a smaller bill. The named coercions
            # in `_turn_from_record` cover the shapes seen so far; this
            # covers the ones nobody has seen yet.
            return
        if t is not None:
            self.turn(t)

    def boundary(self, d: dict) -> None:
        uid = str(d.get("uuid") or "")
        if not uid or uid not in self.boundaries:
            self.boundaries.add(uid)
            # With its session: one file can hold two, taking turns.
            self.cut[str(d.get("sessionId") or ""),
                     _context_of(d.get("agentId"), d.get("isSidechain"))] = uid

    def turn(self, t: Turn) -> None:
        prev = self.best.get(t.msg_id) if t.msg_id else None
        where = t.session, _context_of(t.agent_id, t.sidechain)
        where = where if where in self.cut else ("", where[1])
        if where in self.cut and t.context and prev is None:
            t.compacted = self.cut.pop(where) or t.msg_id or f"{self.path.name}:{self.idx}"
        if self.typed and not t.sidechain and prev is None:
            t.typed, self.typed = True, False
        if prev is not None:
            self.best[t.msg_id] = _same_message(prev, t)
            return
        if t.msg_id:
            self.best[t.msg_id] = t
            self.pos[t.msg_id] = self.idx
        else:
            self.anonymous.append((self.idx, t))
        self.idx += 1

    def merged(self) -> list[Turn]:
        """The turns, in the order their first records came."""
        rows = [(self.pos[m], t) for m, t in self.best.items()] + self.anonymous
        return [t for _, t in sorted(rows, key=lambda kv: kv[0])]


def _all_turns(path: Path) -> Iterator[Turn]:
    """Every assistant turn in one transcript, priced or not, deduplicated.

    Claude Code writes **one JSONL record per content block**, and every record
    repeats the whole message's `usage`. A turn with a thinking block and two
    tool calls is three records, each reporting the same token counts. Summing
    lines therefore multi-counts most turns: on this machine's 50 transcripts it
    inflates 18,144 real turns to 32,251 and $4,442 of spend to $7,507.

    Records are grouped by `message.id` and the one with the **highest**
    `output_tokens` wins. Partially-streamed records carry a running count that
    only the final record completes -- keeping the first instead of the max
    undercounts output by 2.6% here.
    """
    if path.suffix == ".db":
        # An agent's database. Never line-delimited, and it can be gigabytes.
        from adder.core.ingest import iter_turns as _iter_foreign

        yield from _iter_foreign(path, skip_unknown=False)
        return
    project = project_slug(path)
    try:
        # Explicit UTF-8. Claude Code writes transcripts as UTF-8 regardless of
        # locale; opening with the platform default decoded them as cp1252 on a
        # Windows checkout and as ASCII under `LC_ALL=C`, which silently
        # mangles every non-Latin path and prompt the reports quote back.
        fh = path.open(encoding="utf-8", errors="replace")
    except OSError:
        return
    found = _Grouped(path, project)
    with fh:
        for line in fh:
            # Cheap prefilter: most lines are not assistant records.
            if '"assistant"' in line or '"compact_boundary"' in line:
                found.record(line)
            # Most of the rest are tool results, which can be megabytes.
            elif '"user"' in line and '"tool_result"' not in line:
                found.prompt(line)
    merged = found.merged()
    if not merged:
        # Nothing here looked like a Claude Code assistant record. Before
        # reporting an empty file, try the foreign-format adapters: an OpenAI
        # agent loop, a Gemini session, a LiteLLM proxy log and an OTel export
        # all carry the same usage numbers under different names, and this
        # parser was the only thing stopping adder from analysing them.
        #
        # Tried second rather than first so the Claude Code path -- which also
        # does the per-content-block deduplication the adapters have no view of
        # -- always wins on a file that is genuinely Claude Code.
        from adder.core.ingest import iter_turns as _iter_foreign

        yield from _iter_foreign(path, skip_unknown=False)
        return
    yield from _carry_compactions(merged, path)


# Forks run on their parent's model, and the default does not reach these two.
_IGNORES_DEFAULT_MODEL = frozenset({"fork", "Explore", "Plan"})


def _agent_kind(path: Path) -> tuple[str, bool]:
    """A subagent transcript's type, or "", and whether it took the default model."""
    if not path.name.startswith("agent-"):
        return "", False
    try:
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "", False
    kind = meta.get("agentType") if isinstance(meta, dict) else None
    if not isinstance(kind, str):
        return "", False
    return kind, not (meta.get("model") or meta.get("isFork")
                      or kind in _IGNORES_DEFAULT_MODEL)


def unread_count(root: Path | str = DEFAULT_ROOT) -> tuple[int, str]:
    """How many candidate files are there, and one of them by name.

    For the empty-report path. A caller that loaded no sessions cannot tell
    "this directory is empty" from "this directory is full of logs I could not
    parse", and those two want opposite advice: wait, versus check the format.
    Counting the files costs a glob, which is what the caller was about to
    print a paragraph of guesswork instead of.
    """
    try:
        found = transcripts(root)
    except Exception:
        return 0, ""
    return len(found), (str(found[0]) if found else "")


def iter_turns(root: Path | str = DEFAULT_ROOT, *,
               skip_unknown: bool = True,
               unknown: dict[str, int] | None = None) -> Iterator[Turn]:
    """Yield every priced assistant turn under `root`."""
    for path in transcripts(root):
        yield from iter_file(path, skip_unknown=skip_unknown, unknown=unknown)


def transcripts(root: Path | str = DEFAULT_ROOT, *, window=None) -> list[Path]:
    """Every transcript under `root`, or `root` itself if it is one file.

    One definition, because four call sites had written this three ways and one
    of them forgot that a caller may point at a single `.jsonl`.

    `window` drops files that cannot hold a turn it keeps. A transcript is
    appended to, so one last written before the window opened ends before it
    too. A day of slack covers a clock that was off. The scans that read whole
    records spent minutes a run on this: `tools --since 7d` parsed 25 GB.
    """
    found = _transcripts(root)
    since = getattr(window, "since", None)
    if since is None:
        return found
    floor = datetime(since.year, since.month, since.day).timestamp() - 86_400

    def recent(p: Path) -> bool:
        # Only append-only logs: a database is written through its `-wal`.
        try:
            return p.suffix != ".jsonl" or p.stat().st_mtime >= floor
        except OSError:
            return True

    return [p for p in found if recent(p)]


# What `_transcripts` found, by root, while `listed_once` is in force.
_LISTED: ContextVar[dict[Path, list[Path]] | None] = ContextVar("listed", default=None)


@contextlib.contextmanager
def listed_once() -> Iterator[None]:
    """Search each directory for transcripts once, however many reports ask, until done.

    `doctor` searched 7,000 directories six times. Also so its checks agree: one that
    looks later finds files the first did not.
    """
    token = _LISTED.set({})
    try:
        yield
    finally:
        _LISTED.reset(token)


def _transcripts(root: Path | str) -> list[Path]:
    root = Path(root).expanduser()
    if root == _ROOT.at_import:
        root = default_root()           # the default argument, as of now
    if not root.exists():
        # The commands that bypass `filters.root_of` still take an agent name.
        from adder.core.native import root_for

        root = root_for(str(root)) or root
    if root.is_file():
        return [root]
    listed = _LISTED.get()
    if listed is None:
        return _search(root)
    if root not in listed:
        listed[root] = _search(root)
    return list(listed[root])


def _search(root: Path) -> list[Path]:
    try:
        found = list(root.rglob("*.jsonl"))
        # Foreign logs are not all named `.jsonl`: an OpenAI or OTel export is
        # commonly a `.json` array. Only picked up when the caller pointed
        # somewhere other than the Claude Code transcript directory, because
        # under that directory a `.json` file is configuration rather than a
        # transcript and reading it as one would invent turns.
        if not _ROOT.is_default(root):
            found += list(root.rglob("*.json"))
            for name in ("opencode*.db", "kilo*.db", "sessions.db"):
                found += list(root.glob(name))
        # Conversations before subagents. A fork's file repeats what its parent had
        # done, and read first it took those turns for its own.
        return sorted(found, key=lambda p: ("subagents" in p.parts, p.with_suffix("").parts))
    except OSError:
        return []


# --------------------------------------------------------------------------
# Parse cache. The prompt hook runs on every keystroke-to-submit; re-parsing
# 169 transcripts each time is the difference between 20ms and 3s.
# --------------------------------------------------------------------------

class _CacheUnpickler(pickle.Unpickler):
    """Loads the two types the cache holds and nothing else.

    A plain `pickle.load` runs whatever the file names, and the prompt hook opens
    this one on every submit: anything able to write it could run code as you.
    """

    def find_class(self, module: str, name: str) -> type:
        for kind in (Turn, Skipped):
            if (module, name) == (kind.__module__, kind.__qualname__):
                return kind
        raise pickle.UnpicklingError(f"{module}.{name} does not belong in the parse cache")


def _cache_load() -> dict:
    try:
        with cache_path().open("rb") as fh:
            blob = _CacheUnpickler(fh).load()
        if blob.get("v") == CACHE_VERSION:
            # An entry of another shape is dropped here, where it only costs a
            # re-parse. Handed on, it raised out of every report.
            return {k: v for k, v in blob["files"].items()
                    if type(v) is tuple and [type(x) for x in v] == [tuple, list, dict]
                    and all(type(t) is Turn for t in v[1])
                    and all(type(s) is Skipped and type(n) is tuple and len(n) == 1 + len(VOLUME)
                            for s, n in v[2].items())}
    except Exception:
        # Deliberately broad. The cache is an optimisation and never an input to
        # a number, so no failure to read it may fail the tool. The case that
        # forced this: pickled `Turn` objects name the module they came from, so
        # moving this module made every existing cache unloadable with a
        # `ModuleNotFoundError` -- an exception no narrower clause listed.
        pass
    return {}


def _cache_store(files: dict) -> None:
    """Write the parse cache atomically.

    The temp name carries the pid: several Claude Code sessions share one
    machine, and a fixed `.tmp` path lets two of them clobber each other's
    partial write. `replace` is atomic, so the loser is simply overwritten
    rather than producing a torn file.
    """
    try:
        target = cache_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        try:
            with tmp.open("wb") as fh:
                pickle.dump({"v": CACHE_VERSION, "files": files}, fh, protocol=4)
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    except (OSError, pickle.PicklingError, RecursionError):
        pass


def _prices_unchanged(turns: list[Turn], skipped: dict[Skipped, tuple[int, ...]]) -> bool:
    """Are the admission decisions a cached file carries still the right ones?

    A file is cached after its unpriced turns were dropped, keyed on its mtime
    and size alone. So once a model became priceable -- `adder models refresh`,
    or the `.adder/catalog.json` the unknown-model error itself tells you to
    write -- its turns stayed missing until the transcript happened to change:
    a cached run reported 0 turns and $0 where a cold one found $6. The reverse
    is worse, a cached turn on a model that has lost its price raising out of
    `cost()`. `is_priced` is memoised, so this is a handful of lookups a file.
    """
    return (not any(is_priced(m) for m in {k.model for k in skipped})
            and all(is_priced(m) for m in {t.model for t in turns}))


def _stamp(path: Path) -> tuple[int, int]:
    """What a cached parse of this file is keyed on."""
    st = path.stat()
    stamp = (st.st_mtime_ns, st.st_size)
    if path.suffix == ".db" and (wal := Path(f"{path}-wal")).exists():
        # Recent rows live in the write-ahead log and leave the database
        # file's own time and size alone until a checkpoint.
        w = wal.stat()
        stamp = (max(stamp[0], w.st_mtime_ns), stamp[1] + w.st_size)
    return stamp


def _priced(path: Path) -> tuple[list[Turn], dict[Skipped, tuple[int, ...]]]:
    """One file's priced turns, and a count and token volume of the others."""
    turns: list[Turn] = []
    skipped: dict[Skipped, tuple[int, ...]] = {}
    for t in _all_turns(path):
        if not _unpriced_as(t):
            turns.append(t)
            continue
        k = Skipped.of(t)
        skipped[k] = tuple(map(sum, zip(
            skipped.get(k, (0,) * (1 + len(VOLUME))),
            (1, *(getattr(t, f) for f in VOLUME)), strict=True)))
    return turns, skipped


def _admit(t: Turn, sessions: dict[str, Session],
           seen: dict[tuple[str, str], tuple[Session, int]]) -> None:
    """Add a turn to its session, or merge it with the copy already there.

    `seen` is where each message's kept copy sits, so a later file holding a more
    complete record of it can replace it. Forked subagents replay a shared
    prefix into sibling files, and the first file in sort order held the
    streaming partial for 104 of 137 such messages here: keeping the first
    broke the same max-`output_tokens` rule `iter_file` applies in-file.
    """
    # A Pi call's id holds its time and is the same in every fork that copied it,
    # including when the fork in between is gone and nothing says whose call it was.
    mark = (("" if t.msg_id.startswith("pi:") else t.session, t.msg_id)
            if t.msg_id else None)
    if mark is not None and mark in seen:
        owner, at = seen[mark]
        kept = owner.turns[at]
        # A subagent's fork copies finished messages, so the record that
        # stopped mid-stream is the one the turn was written to.
        first = (t if kept.sidechain and (not t.sidechain or kept.final > t.final)
                 else kept)
        owner.turns[at] = _with_counts(first, t if first is kept else kept)
        return
    s = sessions.get(t.session)
    if s is None:
        s = sessions[t.session] = Session(t.session, t.project)
    s.turns.append(t)
    if mark is not None:
        seen[mark] = (s, len(s.turns) - 1)


def _tally_unpriced(unpriced: list[tuple[Skipped, tuple[int, ...]]], read: set[str],
                    unknown: dict[str, int], keep: Callable[[Skipped], bool] | None,
                    volume: dict[str, dict[str, int]] | None) -> None:
    """Add the turns left out for want of a price to `unknown`, by model.

    `read` is the conversations with a priced turn on disk; the unpriced ones join it.
    """
    read = read | {k.session for k, _ in unpriced}
    for k, (n, *tokens) in unpriced:
        # A group has no message ids, so a fork's copies go by its parent being here.
        if k.forked in read or (keep is not None and not keep(k)):
            continue
        unknown[k.model] = unknown.get(k.model, 0) + n
        if volume is not None:
            was = volume.get(k.model, dict.fromkeys(VOLUME, 0))
            volume[k.model] = {f: was[f] + x for f, x in zip(VOLUME, tokens, strict=True)}


def load_sessions(root: Path | str = DEFAULT_ROOT, *,
                  use_cache: bool | None = None,
                  unknown: dict[str, int] | None = None,
                  keep: Callable[[Skipped], bool] | None = None,
                  volume: dict[str, dict[str, int]] | None = None) -> dict[str, Session]:
    """Group every priced turn into sessions, deduplicated across files.

    The cache memoizes per-file parses by (mtime, size), so only files that
    changed are re-read. Measured on 222 local transcripts that is **2,339ms
    cold against 81ms warm** -- 29x, and the difference between a hook that is
    invisible and one that is uninstalled.

    `use_cache` defaults to the `cache` setting rather than to `False`, and
    that is a correction rather than a preference. The parameter defaulted to
    off while the setting defaulted to on, so caching only happened where a
    caller had remembered to ask for it -- and the paths that most needed it
    had not. `horizon.load` is the one that mattered: it is reached from
    `live.analyse`, which both hooks call, so every prompt submission and every
    guarded read was paying a full 2.3-second re-parse of every transcript on
    the machine to fit a distribution that changes by one session a day.

    Pass `use_cache=False` to force a cold parse; the tests that assert on
    parsing itself do.

    Deduplication happens twice and both passes are load-bearing. `iter_file`
    removes the one-record-per-content-block repetition inside a single
    transcript. This function removes the *cross-file* repetition: a resumed
    session writes a new `.jsonl` that replays earlier turns, and a sidechain
    file restates the parent turn it branched from. Both carry the original
    `message.id`, so both were being counted a second time -- with the same
    inflation mechanism, and in the same direction, as the per-block bug that
    cost 1.78x.

    A message id is only compared within its own session id, because ids are
    only unique per conversation.

    `unknown` collects the turns left out for want of a price, by model. `keep`
    says which of them count, so a caller showing one week passes
    `Window.keeps_turn` and is told about that week.
    """
    paths = transcripts(root)

    if use_cache is None:
        try:
            from adder.core.settings import get as _setting

            use_cache = bool(_setting("cache"))
        except Exception:
            use_cache = True
    cache = _cache_load() if use_cache else {}
    dirty = False
    sessions: dict[str, Session] = {}
    seen: dict[tuple[str, str], tuple[Session, int]] = {}
    unpriced: list[tuple[Skipped, tuple[int, ...]]] = []
    for path in paths:
        key = str(path)
        try:
            stamp = _stamp(path)
        except OSError:
            continue
        hit = cache.get(key)
        if hit and hit[0] == stamp and _prices_unchanged(hit[1], hit[2]):
            turns, skipped = hit[1], hit[2]
        else:
            turns, skipped = _priced(path)
            if use_cache:
                cache[key] = (stamp, turns, skipped)
                dirty = True
        unpriced += skipped.items()
        for t in turns:
            _admit(t, sessions, seen)

    if use_cache and dirty:
        live = {str(p) for p in paths}
        _cache_store({k: v for k, v in cache.items() if k in live})
    if unknown is not None:
        _tally_unpriced(unpriced, set(sessions), unknown, keep, volume)
    _drop_forked_copies(sessions)
    return sessions


def _with_counts(owner: Turn, copy: Turn) -> Turn:
    """`owner`'s turn, as the fuller of the two records has it.

    A new object. These come out of the parse cache and go back into it, and
    merging in place wrote what one file said into another file's entry.
    """
    more = copy if copy.out > owner.out else owner
    return replace(more, session=owner.session, project=owner.project, ts=owner.ts,
                   sidechain=owner.sidechain, agent_id=owner.agent_id,
                   agent_type=owner.agent_type, agent_default=owner.agent_default,
                   typed=owner.typed, forked=owner.forked,
                   tools=tuple(dict.fromkeys(owner.tools + copy.tools)),
                   final=owner.final or copy.final,
                   compacted=owner.compacted or copy.compacted)


def _drop_forked_copies(sessions: dict[str, Session]) -> None:
    """Bill a turn to the conversation it happened in, and not again to each fork of it.

    `(session, message id)` took a fork's copy for a turn of its own: 5,170 messages
    here, $1,206 of $51,894. A copy belongs to the end of its chain of links, because a
    fork can be forked. Where a transcript in between is gone it belongs to the original
    with its timestamp, which is copied too; and with no original, one copy stands for it.
    """
    parent = {(s.id, t.msg_id): t.forked for s in sessions.values()
              for t in s.turns if t.forked and t.msg_id}
    if not parent:
        return
    ids = {m for _, m in parent}
    at = {(s.id, t.msg_id): i for s in sessions.values()
          for i, t in enumerate(s.turns) if t.msg_id in ids}
    turn = {(sid, mid): sessions[sid].turns[i] for (sid, mid), i in at.items()}
    written = {(mid, t.ts): sid for (sid, mid), t in turn.items() if not t.forked}
    copies: dict[tuple, list[tuple[int, str]]] = defaultdict(list)
    for sid, mid in parent:
        root, passed = sid, set()
        while (root, mid) in parent and root not in passed:
            passed.add(root)
            root = parent[root, mid]
        ts = turn[sid, mid].ts
        if (root, mid) not in at or (root, mid) in parent:
            root = written.get((mid, ts), "")
        # Nearest the original first, for when there is no original.
        copies[mid, root, "" if root else ts].append((len(passed), sid))
    gone: dict[str, set[int]] = defaultdict(set)
    for (mid, root, _), found in copies.items():
        owner = root or min(found)[1]
        for _, sid in found:
            if sid != owner:
                mine, i = sessions[owner].turns, at[owner, mid]
                mine[i] = _with_counts(mine[i], turn[sid, mid])
                gone[sid].add(at[sid, mid])
    for sid, dropped in gone.items():
        s = sessions[sid]
        opened = s.main_turns[:1]
        s.turns = [t for i, t in enumerate(s.turns) if i not in dropped]
        if not s.turns:
            del sessions[sid]
        elif opened and s.main_turns[:1] != opened:
            s.opened = opened[0]


@dataclass
class Summary:
    total: float = 0.0
    input_side: float = 0.0
    output_side: float = 0.0
    cache_read_cost: float = 0.0
    cache_write_cost: float = 0.0
    thinking_cost: float = 0.0
    by_model: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    turns_by_model: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    sidechain_cost: float = 0.0
    sidechain_turns: int = 0
    fast_cost: float = 0.0
    fast_turns: int = 0
    n_turns: int = 0
    n_sessions: int = 0
    out_tokens: int = 0
    thinking_tokens: int = 0
    in_tokens: int = 0
    unknown_models: dict[str, int] = field(default_factory=dict)
    unknown_tokens: dict[str, dict[str, int]] = field(default_factory=dict)
    synthetic_turns: int = 0
    # Turns whose output count stopped at a streaming partial; see `Turn.final`.
    partial_turns: int = 0

    @property
    def unknown_turns(self) -> int:
        return sum(self.unknown_models.values())

    @property
    def cost_per_turn(self) -> float:
        return self.total / self.n_turns if self.n_turns else 0.0

    @property
    def cost_per_session(self) -> float:
        return self.total / self.n_sessions if self.n_sessions else 0.0


def summarize(root: Path | str = DEFAULT_ROOT, *,
              use_cache: bool = False) -> tuple[Summary, dict[str, Session]]:
    unknown: dict[str, int] = {}
    sessions = load_sessions(root, use_cache=use_cache, unknown=unknown)
    return summarize_sessions(sessions, unknown=unknown), sessions


def summarize_sessions(sessions: dict[str, Session], *,
                       unknown: dict[str, int] | None = None,
                       volume: dict[str, dict[str, int]] | None = None) -> Summary:
    """Aggregate an already-loaded session map.

    Split out from `summarize` so a filtered view -- one project, one week --
    can be summed with exactly the same arithmetic as the whole corpus. When
    the two disagreed, it was always because a caller had reimplemented this
    loop.
    """
    # `unknown` arrives holding both genuinely unpriced models and the client's
    # own `<synthetic>` placeholders. They mean opposite things -- one says the
    # total is too small, the other says nothing at all -- so they are split
    # here rather than reported together.
    raw = dict(unknown or {})
    synthetic = sum(n for m, n in raw.items() if is_synthetic(m))
    s = Summary(
        n_sessions=len(sessions),
        unknown_models={m: n for m, n in raw.items() if not is_synthetic(m)},
        unknown_tokens={m: v for m, v in (volume or {}).items() if not is_synthetic(m)},
        synthetic_turns=synthetic,
    )
    for sess in sessions.values():
        for t in sess.turns:
            r = t.rates()
            into, outof = t.input_cost(at=r), t.output_cost(at=r)
            c = into + outof
            s.total += c
            s.input_side += into
            s.output_side += outof
            s.cache_read_cost += t.cache_read * r.cache_read / 1_000_000
            s.cache_write_cost += t.cache_write_cost(at=r)
            s.thinking_cost += t.thinking_cost()
            s.by_model[t.model] += c
            s.turns_by_model[t.model] += 1
            if not t.final:
                s.partial_turns += 1
            s.n_turns += 1
            s.out_tokens += t.out
            s.thinking_tokens += t.thinking
            if t.sidechain:
                s.sidechain_cost += c
                s.sidechain_turns += 1
            s.in_tokens += t.context
            if t.speed == "fast":
                s.fast_cost += c
                s.fast_turns += 1
    return s


# --------------------------------------------------------------------------
# Grouping. "Where did the money go" has four useful answers, and the answer
# that matters depends on what you are about to change: by model if you are
# picking one, by project if you are budgeting, by day if you are checking
# whether last week's change landed, by session if you are hunting an outlier.
# --------------------------------------------------------------------------

GROUPINGS = ("model", "project", "session", "day", "tool", "agent", "speed", "ttl")


def _turn_keys(t: Turn, by: str) -> tuple[str, ...]:
    if by == "model":
        return (t.model,)
    if by == "project":
        return (t.project,)
    if by == "session":
        return (t.session,)
    if by == "agent":
        return (t.agent_type or "(type not recorded)",) if t.sidechain else ("(main chain)",)
    if by == "speed":
        return (t.speed,)
    if by == "ttl":
        return (t.ttl,)
    if by == "day":
        w = t.when
        return (day_of(w).isoformat(),) if w else ("undated",)
    if by == "tool":
        # A turn that calls three tools is attributed to all three, so the
        # column sums above the total. Said in the report rather than hidden,
        # because splitting a turn's cost evenly between its tools would invent
        # an attribution the transcript does not support.
        return t.tools or ("(no tool call)",)
    raise ValueError(f"unknown grouping {by!r}; known: {', '.join(GROUPINGS)}")


@dataclass
class Group:
    key: str
    cost: float = 0.0
    turns: int = 0
    out_tokens: int = 0
    in_tokens: int = 0
    sessions: set[str] = field(default_factory=set)

    @property
    def cost_per_turn(self) -> float:
        return self.cost / self.turns if self.turns else 0.0


def group_by(sessions: dict[str, Session], by: str,
             on: date | None = None) -> list[Group]:
    """Cost broken down by one dimension, most expensive first."""
    out: dict[str, Group] = {}
    for sess in sessions.values():
        for t in sess.turns:
            c = t.cost(on)
            for key in _turn_keys(t, by):
                g = out.get(key)
                if g is None:
                    g = out[key] = Group(key)
                g.cost += c
                g.turns += 1
                g.out_tokens += t.out
                g.in_tokens += t.context
                g.sessions.add(t.session)
    return sorted(out.values(), key=lambda g: -g.cost)
