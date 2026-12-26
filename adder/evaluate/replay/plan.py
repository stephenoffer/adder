"""What the whole workload would cost if you actually followed the advice.

`adder savings` prices each lever on its own and then composes them
arithmetically. That answers "which lever is biggest". It does not answer the
question anyone actually has, which is "if I ran my work the way this tool
keeps telling me to, what would the bill be" -- and the two are not the same
number, because the levers interact through a context trajectory that a
per-lever estimate never simulates.

So this replays every recorded session turn by turn under a **regime**: a
concrete, followable operating configuration, priced end to end.

What this does that `simulate` does not
---------------------------------------
`adder simulate` exists to test whether the multiplicative composition
approximation holds, and for that purpose it prices only the context-read side.
It charges **nothing for the subagent**. That is fine for measuring a ratio and
badly wrong for quoting a total: a delegated read still has to be read, once, by
somebody, and that somebody still writes a summary. Here both sides are on the
books, along with the escalation term -- a cheap subagent that fails and gets
redone on Opus is not cheap.

Delegability is measured, not assumed
-------------------------------------
Every prior estimate in this repo used "assume 25% of turns are delegable",
which is a guess with a percent sign. It is also unfollowable: nobody can act on
"delegate a quarter of your turns". The regime here triggers on a quantity the
transcript records exactly -- how many tokens a turn admitted to context -- so
the rule is "delegate any step that would pull more than N tokens in", the
fraction that matches is a measurement, and the rule is one a person or a hook
can actually apply.

What it is still modelling, and therefore still assuming
--------------------------------------------------------
Three things, all of which move the answer and none of which the transcript can
settle:

  * that a delegated read compresses to `summary_ratio` without losing what the
    session needed from it,
  * that work is separable at a turn boundary, and that `handoff_tokens` is
    enough to re-establish the thread across the break,
  * that lower effort produces proportionally less output without failing more
    often, using the priors in `cost.EFFORT_OUTPUT_MULT`.

They are labelled MODELLED wherever they appear, and the residual line shows how
far the replay drifts from the measured total before any regime is applied. If
that residual is large, nothing below it is worth reading.

What changed when restarts stopped being free
---------------------------------------------
A split used to reset the context and charge nothing for it. That is a lever
with no cost term, and an optimiser handed one will push it to the end of its
range for free -- which is exactly what happened: the grid's answer to a 10x
target leaned on restarting every 50 turns, and the price of doing so appeared
nowhere in the total.

Restarting now costs what the transcripts say it costs. Every session records
what its own opening turn was billed, so a restart is charged that, plus the
handoff written in at the cache-write rate. `adder prefix` measures it: on this
machine an opening is 74% cache read, because the expensive part of the floor is
identical across sessions and still resident, so a restart is ~2.9x cheaper than
a rebuild and ~$0.10 rather than free.

Both corrections matter and they point in opposite directions. Charging for
restarts stops the optimiser from taking them for nothing; charging the
*measured* price rather than a rebuild is what makes a short cadence the right
answer instead of an expensive one.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field, replace
from datetime import date
from itertools import accumulate
from pathlib import Path

from adder.core import settings as _settings
from adder.core.filters import load_named
from adder.core.filters import root_of as _root_of
from adder.core.trace import DEFAULT_ROOT, Turn, compaction_turns
from adder.decide.route.classify import Tier
from adder.decide.route.classify import ladder as ladder_models
from adder.measure.session.effort import fit
from adder.measure.window.carry import (
    AUTO_COMPACT_AT,
    COLD_AFTER,
    COLD_MIN_WORTH,
    COMPACT_KEPT,
    compacts_early,
)
from adder.measure.window.prefix import DEFAULT_HANDOFF, Opening
from adder.pricing.cost import (
    EFFORT_OUTPUT_MULT,
    SUBAGENT_OPENING_TOKENS,
    Rates,
    subagent_run_cost,
)
from adder.pricing.prices import CURRENT, US_RESIDENCY_MULT
from adder.pricing.registry import context_window, fits, rate, resolve
from adder.util.stats import median

M = 1_000_000.0

# Tokens of task brief a delegated step has to be given. Small, but it is paid
# on every delegation and there are a lot of them.
BRIEF_TOKENS = 400

# How much more than usual a context reads back in over the 20 turns after a
# compaction, measured on the author's machine, and how long the summary is, which
# is an assumption. When it compacts and what it keeps are in `window.carry`.
COMPACT_REFILL = 27_000
COMPACT_SUMMARY = 8_000


# Fraction of context growth that is assistant output rather than tool results
# or user input. Measured per-run by `debt.output_share_of_growth`; this is the
# fallback for callers that have no sessions to measure.
DEFAULT_OUTPUT_SHARE = 0.50


@dataclass(frozen=True)
class Regime:
    """A followable operating configuration, not a wish list.

    Every field is something a person or a hook can actually enforce. That
    constraint is why delegation is expressed as a token threshold rather than
    a fraction of turns: you cannot act on "delegate 25% of turns", but you can
    act on "if this would pull in more than 5,000 tokens, send it out".
    """

    label: str = "as run"
    delegate_above: int | None = None     # admit-size trigger, in tokens
    summary_ratio: float = 0.10           # what a delegated step hands back
    split_turns: int | None = None        # start a fresh session every N turns
    handoff_tokens: int = DEFAULT_HANDOFF  # what a restart has to be told. MODELLED.
    effort: str | None = None             # turns recorded above this level come down to it
    # Context size Claude Code compacts at: `autoCompactWindow`, less its margin.
    compact_at: int = AUTO_COMPACT_AT
    terseness: float = 0.0                # fraction of assistant output not written
    tool_discipline: float = 0.0          # fraction of tool output not admitted
    right_size: bool = True               # pick the subagent tier by expected cost
    # Used only when `right_size` is False. A factory rather than a literal so a
    # non-Claude workload gets its own configured cheap tier.
    sub_model: str = field(default_factory=_settings.sub_model)
    p_fail: float = 0.15                  # chance a delegated step has to be redone
    session_model: str | None = None      # start the session here, not on Opus
    session_rework: float = 0.20          # share of it redone on the original model
    # The model the subagents already on record run on. They were 46% of spend on
    # one history and no regime here could touch them. `p_fail` of the work is
    # redone on the model it was recorded on.
    subagent_model: str | None = None
    # Move only the runs that named no model, which is all a default can do.
    subagent_default_only: bool = False
    # Refuse a read whose content the context already holds -- `guard_enforce`
    # at `certain`. Separate from `tool_discipline` on purpose: that one is a
    # fraction somebody has to keep achieving, and this is a measured set of
    # calls a hook declines with no judgement involved, so pricing them the
    # same way would put an uptake assumption behind the one saving that has
    # none.
    refuse_duplicates: bool = False
    # The always-loaded prefix -- system prompt, tool definitions, CLAUDE.md,
    # memory, the skill list -- trimmed to this many tokens. Every main-chain
    # turn carries it, so at a short restart cadence it is most of what is
    # left: here sessions open at ~49K, and a lean headless Claude Code opens
    # at ~21K. MODELLED: how far a given setup can actually be trimmed is a
    # property of what it loads, which the transcript does not itemise.
    prefix_tokens: int | None = None
    # Start fresh, rather than rebuild the cache, on coming back to a conversation
    # over this size whose cache has expired. What `auto on --pause-cold` offers.
    restart_cold: int | None = None


@dataclass
class Result:
    """Where the money went under one regime. Every field is a summed cost."""

    regime: Regime
    main_input: float = 0.0       # carrying the main context: reads, writes, misses
    main_out: float = 0.0         # the session's own output
    sub_run: float = 0.0          # delegated steps, priced on their own model
    sub_escalation: float = 0.0   # the modelled cost of redoing the ones that fail
    session_rework: float = 0.0   # the modelled cost of a cheaper session model failing
    agent_run: float = 0.0        # the subagents already on record, input and output
    agent_rework: float = 0.0     # the modelled cost of redoing the ones a cheaper model fails
    restart: float = 0.0          # re-opening a session: the prefix read back, plus a handoff
    # The main-context turn that dispatches a delegated step. The read is
    # refused, so the model has to issue the Agent call instead, and that turn
    # re-reads the whole context. It was charged only in the p_fail share of
    # cases, which let the replay delegate below the size where delegating can
    # pay at all.
    dispatch: float = 0.0
    turns: int = 0
    restarts: int = 0
    compactions: int = 0          # made by the replay, under `as_today`
    delegated: int = 0
    delegated_tokens: int = 0
    admitted_tokens: int = 0
    refused_tokens: int = 0       # admitted content the context already held
    reprised: int = 0             # turns a cheaper session model could have held
    by_tier: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> float:
        return (self.main_input + self.main_out + self.sub_run
                + self.sub_escalation + self.session_rework + self.restart
                + self.dispatch + self.agent_run + self.agent_rework)

    @property
    def delegated_share(self) -> float:
        """Share of admitted *tokens* that were delegated, not share of turns.

        Turns are the wrong denominator. A session is thousands of small steps
        and a handful of large reads, and the large reads are the entire bill;
        a rule that catches 4% of turns can still catch half the tokens.
        """
        return self.delegated_tokens / self.admitted_tokens if self.admitted_tokens else 0.0


def _chains(turns: list[Turn]) -> list[str]:
    """Which context window each turn ran in: "" for the conversation itself.

    A subagent's turns with no `agent_id` are one run until the main chain
    speaks again, which is how `agents.runs` splits them.
    """
    out, block = [], 0
    for t in turns:
        block += not t.sidechain
        out.append((t.agent_id or f"(unnamed {block})") if t.sidechain else "")
    return out


def _admissions(sess) -> tuple[int, int, list[int], list[int]]:
    """(starting context, restart floor, tokens admitted per turn, and per turn
    the output of the previous turn on the same chain).

    The last list is what lets a caller separate the two halves of an
    admission: the growth between two turns is the earlier turn's own output
    plus whatever its tool calls returned, and only the second half is
    something a hook could have sent elsewhere.

    A compaction shows up as a context that went down. Clamping admission at
    zero treats that turn as admitting nothing, which understates admission
    rather than inventing a negative one -- but it also means a naive replay
    keeps accumulating through a drop the real session took, and then prices
    every later turn against a context the session never had. The caller has to
    apply the drop too; `replay` does, proportionally.
    """
    if not sess.turns:
        return 0, 0, [], []
    # Each chain differenced against ITSELF, and the result aligned to
    # `sess.turns` so a caller can index it by turn. A subagent runs in its own
    # window: the step down into one and the climb back out are not admissions
    # to the main context, and the climb back reads as a single enormous one
    # that this replay then prices on every later turn.
    # `carry._context_dynamics`, `agents.missed` and `anomaly.scan` all split
    # the chains for the same reason and say so. Each subagent is a chain of its
    # own: differenced against the one before it, a new subagent's opening read
    # as growth or as a compaction.
    adm = [0] * len(sess.turns)
    prev_out = [0] * len(sess.turns)
    last: dict[str, Turn] = {}
    for i, (t, chain) in enumerate(zip(sess.turns, _chains(sess.turns), strict=True)):
        was = last.get(chain)
        if was is not None:
            adm[i] = max(0, t.context - was.context)
            prev_out[i] = int(was.out)
        last[chain] = t
    main = [t.context for t in sess.main_turns] or [0]
    return main[0], sess.base_context, adm, prev_out


@dataclass(frozen=True)
class Step:
    """One recorded turn, reduced to the numbers a replay needs.

    Built once and reused across every regime. `replay` is called hundreds of
    times by `solve`, and re-deriving a rate lookup and two cost calculations
    per turn per regime made the search take 37 seconds for an answer that is
    the same arithmetic either way.
    """

    read_cost: float      # of its input bill, the part driven by context carried
    write_cost: float     # of its input bill, the part driven by content admitted
    out_cost: float       # what its output actually cost
    real_ctx: int         # tokens it had to read
    adm: int              # tokens admitted since the previous turn
    inp: float            # $/MTok input, at this turn's model and speed
    out_rate: float       # $/MTok output, likewise
    model: str
    ttl: str = "5m"       # write multiplier this turn's cache writes were billed at
    # The day this turn was billed on. Every counterfactual in `replay` -- the
    # subagent's run, the escalation redo, the cheaper session model -- has to
    # be priced on the same day as the turn it is replacing, or the comparison
    # is between a recorded past and a hypothetical present. `ladder()` names
    # `claude-sonnet-5` as the cheap session model, and that is the one model
    # in the table with an introductory rate about to expire.
    on: date | None = None
    # Of `adm`, the part `reread` identifies as content the context already
    # held. Zero unless the caller supplied the map: this is the one quantity
    # here that cannot be derived from a turn's own accounting, because it is a
    # statement about a *previous* turn's tool results.
    dup: int = 0
    # A subagent's turn. It cannot delegate -- Claude Code subagents cannot
    # spawn subagents -- and 39% of the delegations the replay credited were
    # turns already running inside one.
    side: bool = False
    chain: str = ""       # which subagent; "" on the main chain
    pinned: bool = False  # a fork: it runs on its parent's model, whatever is asked
    default: bool = False  # a subagent nobody named a model for
    us: bool = False      # billed for US-only inference, which a swap keeps paying
    hour: float = 0.0     # share of the cache write billed at the 1h rate
    # Of `adm`, the part that was this chain's previous turn's own output: the
    # model's reasoning and edits, which no hook can move into a subagent. The
    # delegation gate fired on the whole admission and then re-priced that
    # output at the subagent's rate.
    own: int = 0
    # Of the cache writes, the part beyond what this turn admitted: a prefix
    # rebuilt after the cache expired or was invalidated. It rewrites the whole
    # context, so it scales with the context the regime leaves, as reads do.
    # Folded into `write_cost` and scaled by admission, it was untouched by a
    # restart -- $624 of $8,747 here, 7% of the bill, credited to no lever.
    rebuild_cost: float = 0.0
    # Of `read_cost`, the uncached input; the rest is cache reads. And this
    # turn's own cache-read and cache-write rates, $/MTok. A different session
    # model re-prices each part at its own rate. Scaling the whole input bill
    # by the ratio of input rates is right only between models that read cache
    # at the same fraction of input: Opus 5 -> Opus 5.5 reads go from 0.10x to
    # 0.05x, and the swap priced them at 0.8 of what they were instead of 0.4,
    # on the term that is four fifths of the bill.
    uncached_cost: float = 0.0
    read_rate: float = 0.0
    write_rate: float = 0.0
    compacted: int = 0        # what the context was before the compaction on record here
    # Share of this turn's output each effort level would leave. The cut was taken
    # from `high` for every turn, so one already at `medium` was cut to 60% again.
    effort_keep: dict = field(default_factory=dict)
    # On the first turn of a fork: what its parent opened with, in tokens and dollars. A
    # restart opens there, not with the history the fork was handed.
    opened: tuple[int, float] | None = None
    cold: bool = False        # the conversation's cache had expired before this turn

    @property
    def tool_part(self) -> int:
        """What the previous turn's tool calls brought in, net of refusals."""
        return max(0, self.adm - self.own - self.dup)

    @property
    def in_cost(self) -> float:
        return self.read_cost + self.write_cost + self.rebuild_cost


def prepare(sessions, on: date | None = None,
            dups: dict[tuple[str, str], int] | None = None
            ) -> list[tuple[int, int, list[Step]]]:
    """Flatten sessions into (start context, restart floor, steps) per session.

    `dups` is `reread.avoidable_by_turn`: tokens each turn admitted that the
    context already held. Optional because a caller replaying a hypothetical
    workload has no transcript to measure it from, and clamped to the turn's
    own admission because the two are counted by different methods -- context
    growth here, estimated result sizes there -- and a subtraction that could
    exceed its minuend is a negative admission waiting to happen.
    """
    out = []
    fitted = fit(sessions)
    keeps = {lv: {to: fitted.keep(lv, to) for to in EFFORT_OUTPUT_MULT}
             for lv in EFFORT_OUTPUT_MULT}
    for sess in sessions.values():
        start_ctx, floor_ctx, adm, prev_out = _admissions(sess)
        sid = str(getattr(sess, "id", "") or "")
        opened, first = getattr(sess, "opened", None), next(iter(sess.main_turns), None)
        steps = []
        before: dict = {}               # and that message itself
        last: dict[str, str] = {}       # each context's previous message
        chains = _chains(sess.turns)
        cut: dict[int, int] = {}        # each compaction, and the context it cut
        for c in set(chains):
            own = [i for i, x in enumerate(chains) if x == c]
            for k in compaction_turns([sess.turns[i] for i in own]):
                cut[own[k]] = sess.turns[own[k - 1]].context
        # A run that took the default is on its parent's model. One that is not
        # had a model named in its agent file, which the record does not say.
        parents = {t.model for t in sess.main_turns}
        for i, (t, chain) in enumerate(zip(sess.turns, chains, strict=True)):
            was, before[chain] = before.get(chain), t
            asked, last[chain] = last.get(chain, ""), t.msg_id
            r = t.rates(on)
            # Split the input bill by what drives each half. Reads and uncached
            # input are proportional to the context being carried; writes are
            # proportional to what the turn admitted. A regime that shrinks the
            # context does not shrink the writes, and scaling both by context --
            # which this used to do -- makes every split-heavy regime look
            # cheaper than it is. Measured here, cache writes run at 2.1x
            # admitted tokens, so they track admission, not context size.
            # Each TTL bucket at its own rate, then spread evenly over the
            # tokens written: which of them were the rebuild is not recorded.
            w_cost = t.cache_write_cost(on)
            w_rate = w_cost / t.cache_write if t.cache_write else 0.0
            # Written beyond what was admitted is a rebuild of what was already
            # there. Measured here, writes run at 2.1x admissions, so this is
            # about half of every write dollar.
            rebuilt = max(0, t.cache_write - adm[i]) * w_rate
            dup = min(adm[i], int((dups or {} if asked else {}).get(
                (f"{sid}:{chain}" if chain else sid, asked), 0)))
            # Growth beyond what was newly sent came from the cache: two streams
            # sharing a chain, and a step back to the larger. No hook could have
            # sent it elsewhere, so it counts with the session's own output.
            fresh = min(adm[i], (t.cache_write + t.uncached_in) or adm[i])
            steps.append(Step(t.input_cost(on) - w_cost, w_cost - rebuilt,
                              t.output_cost(on),
                              t.context, adm[i], r.inp, r.out, t.model, t.ttl,
                              t.pricing_date(on), dup, side=bool(t.sidechain),
                              chain=chain, pinned=t.agent_type == "fork",
                              default=t.agent_default and t.model in parents, us=t.geo == "us",
                              hour=(t.write_split()[1] / t.cache_write
                                    if t.cache_write and t.cache_write_1h is not None
                                    else float(t.ttl == "1h")),
                              own=max(min(adm[i], prev_out[i]), adm[i] - fresh),
                              rebuild_cost=rebuilt,
                              uncached_cost=t.uncached_in * r.inp / M,
                              compacted=cut.get(i, 0),
                              # What the hook would hold: a person came back after long
                              # enough, the cache really was gone, and Claude Code had not
                              # compacted it for them. Without the first, a build that ran
                              # for an hour counted as somebody free to start fresh.
                              cold=bool(was and t.typed and not t.compacted
                                        and was.when and t.when
                                        and (t.when - was.when).total_seconds() >= COLD_AFTER
                                        and t.cache_read < 0.5 * min(was.context, t.context)),
                              opened=((opened.context, opened.input_cost(on))
                                      if opened and t is first else None),
                              effort_keep=keeps.get(t.effort or "high", {}), read_rate=r.cache_read,
                              write_rate=w_rate * M if w_rate else r.cache_write))
        out.append((start_ctx, floor_ctx, steps))
    return out


class Today(list):
    """`prepare`'s output, to be replayed as today's Claude Code would run it.

    `kept` is what a context holds just after a compaction. The compactions are
    not fixed here: `replay` makes one when the context *that regime* carries
    reaches `AUTO_COMPACT_AT`. Placed once, on the unchanged history, they also
    shrank every slimmer regime, whose context had not filled, and credited a
    regime that halved admissions with 1.83x where 1.29x was right.
    """

    kept: int = COMPACT_KEPT


def as_today(prepared, sessions) -> Today:
    """The same turns, compacting where today's Claude Code would."""
    out = Today(prepared)
    after = [t.context for s in sessions.values() for t in s.turns if t.compacted]
    if len(after) >= 5:
        out.kept = int(median(after))
    return out


def sub_run_cost(model: str, read_tokens: int, summary_tokens: int,
                 on: date | None = None) -> float:
    """A delegated read, priced the way `placement_cost` prices it for the
    guard -- including the subagent's own opening, which the replay used to
    leave out and so priced every delegation at about $0.002."""
    return subagent_run_cost(model, read_tokens, summary_tokens, on=on)


def cheapest_tier(read_tokens: int, summary_tokens: int, *, p_fail: float,
                  overhead: float, on: date | None = None,
                  models: dict[str, str] | None = None) -> Tier:
    """Lowest expected-cost tier that can hold a delegated read.

    The same arithmetic `policy.right_size` uses, minus the classifier: here the
    task is known to be a read of a known size, so feasibility and escalation
    risk are the only things left to decide it.

    `models` is the ladder, tier name to model, when the caller already has it.
    `Tier.model` re-reads the settings on every access, and `replay` asks once
    per delegated turn per regime.
    """
    models = models or ladder_models()
    need = read_tokens + summary_tokens + SUBAGENT_OPENING_TOKENS
    t2m = models[Tier.T2.name]
    t2 = sub_run_cost(t2m, read_tokens, summary_tokens, on)
    best, best_cost = Tier.T2, t2 + p_fail * (t2 + overhead)
    for tier in Tier:
        if tier >= Tier.T2 or not fits(models[tier.name], need):
            continue
        run = sub_run_cost(models[tier.name], read_tokens, summary_tokens, on)
        cost = run + p_fail * (t2 + overhead)
        if cost < best_cost:
            best, best_cost = tier, cost
    return best


def _swapped_rates(st: Step, cheap: str, prompt: int = 0) -> Rates:
    """`cheap`'s rates for this turn: same day, same residency, same write split."""
    r = Rates.for_model(cheap, ttl="1h" if st.hour else "5m", on=st.on, prompt=prompt)
    if 0 < st.hour < 1:
        short = Rates.for_model(cheap, ttl="5m", on=st.on, prompt=prompt)
        r = replace(r, cache_write=st.hour * r.cache_write + (1 - st.hour) * short.cache_write)
    return r.scaled(US_RESIDENCY_MULT) if st.us and resolve(cheap).first_party else r


def swapped_input(st: Step, cr: Rates, *, context_scale: float, kept_frac: float) -> float:
    """This turn's input bill, as the regime leaves it, at the rates `cr`.

    Each part at its own rate: uncached input at the input rate, carried
    context at the cache-read rate, writes at the cache-write rate. A part
    whose recorded rate is zero -- a free endpoint, or a turn recorded
    before the rates were kept -- falls back to the input-rate ratio.
    """
    by_inp = cr.inp / st.inp if st.inp else 1.0

    def ratio(new: float, old: float) -> float:
        return new / old if old > 0 else by_inp

    cached = max(0.0, st.read_cost - st.uncached_cost)
    return (st.uncached_cost * context_scale * by_inp
            + cached * context_scale * ratio(cr.cache_read, st.read_rate)
            + (st.rebuild_cost * context_scale + st.write_cost * kept_frac)
            * ratio(cr.cache_write, st.write_rate))


@dataclass
class _Shared:
    """What every session of one replay has in common."""

    regime: Regime
    res: Result
    output_share: float
    floor: bool
    kept_now: int | None      # what a compaction leaves today; None replays as recorded
    models: dict[str, str]    # read once: it cannot change inside a replay
    early: dict[str, bool] = field(default_factory=dict)   # models that compact near 400K


class _Replayed:
    """One session under one regime, a turn at a time.

    `replay` was all of this in one function of 356 lines, where a name set for one stage
    was still there, stale, in the next.
    """

    def __init__(self, shared: _Shared, start_ctx: int, floor_ctx: int,
                 steps: list[Step]) -> None:
        self.shared, self.steps = shared, steps
        self.regime, self.res, self.floor = shared.regime, shared.res, shared.floor
        self.kept_now, self.models = shared.kept_now, shared.models
        self.t2m = shared.models[Tier.T2.name]
        # What trimming the prefix removes from every context this session
        # carries: the part of its smallest context above the target.
        # Of a session resumed at 400K, most of that is conversation.
        prefix = self.regime.prefix_tokens
        self.trim = (0 if prefix is None
                     else max(0, min(floor_ctx, self.kept_now or floor_ctx) - prefix))
        # One simulated context per chain. With one for the whole session, a
        # restart counted subagent turns towards its cadence and reset a
        # subagent to the conversation's opening, which nobody can do.
        self.ctxs: dict[str, float] = {"": float(start_ctx - self.trim)}
        self.real_prevs: dict[str, int] = {}
        self.n_main = -1
        self.since = -1               # main turns since the last restart, either kind
        # Per subagent: as it ran, moved, fits throughout.
        self.runs: dict[str, list] = {}
        self.first = next((st for st in steps if not st.side), None)
        self.fresh, self.reopen = self._opening(start_ctx, floor_ctx)
        # Compactions today's Claude Code would have made before this point. One
        # made with less in the context, by hand or under a smaller window, would
        # still happen here, and stays.
        self.moved = [bool(self.kept_now) and sj.compacted > self.regime.compact_at
                      and self._compacts(sj, sj.compacted) for sj in steps]
        # What the session read back in after one that moved is in the turns on
        # record, so that many are not charged for it again.
        self.refills: dict[str, int] = {}
        for sj, m in zip(steps, self.moved, strict=True):
            self.refills[sj.chain] = self.refills.get(sj.chain, 0) + m
        # Main-chain admissions so far, to see when a context will next fill.
        self.grown = (list(accumulate(sj.adm for sj in steps if not sj.side))
                      if self.kept_now else [])
        self.main_left = self._turns_left()

    def _opening(self, start_ctx: int, floor_ctx: int) -> tuple[int, float]:
        """What a restart of this session opens with, in tokens and dollars."""
        first, kept_now, trim = self.first, self.kept_now, self.trim
        # What re-opening this session costs, taken from what opening it cost.
        # `steps[0].in_cost` is the recorded bill for the turn that established
        # this session's prefix -- mostly a cache read of a floor that other
        # sessions had already made resident. Assuming a rebuild instead
        # over-states it ~3x; assuming zero, which is what this replay used to
        # do, under-states it by all of it.
        reopen = first.in_cost if first else 0.0
        fresh = max(start_ctx, floor_ctx)
        if trim and start_ctx:
            reopen *= (start_ctx - trim) / start_ctx
        if first and first.opened:
            fresh, reopen = first.opened
            reopen *= (fresh - trim) / fresh if fresh else 1.0
        # A first turn already larger than a compacted context is a session being
        # resumed. A restart does not open there.
        if first and kept_now and fresh > kept_now:
            reopen = (first.opened[1] if first.opened else first.in_cost) * (
                kept_now - trim) / fresh
            fresh = kept_now
        return fresh, reopen

    def _compacts(self, st: Step, size: float) -> bool:
        """Does the model this turn runs on compact early? In the main chain
        that is the one it is moved to, if it fits. A subagent keeps its
        recorded model's answer, because what it cost there is priced on the
        same context: one moved off 4.6 has its saving understated."""
        to, early = self.regime.session_model, self.shared.early
        m = to if to and not (st.side or st.pinned) and fits(to, int(size)) else st.model
        if m not in early:
            early[m] = compacts_early(m)
        return early[m]

    def _turns_left(self) -> list[int]:
        """Main-chain turns still to come after each step.

        How many times an admission would be re-read. This is the session's real
        horizon, which the guard only estimates, so the delegation gate decides with
        hindsight -- an upper bound on what the hook achieves, never a floor.
        A compaction ends the carry too -- it keeps a few percent of the
        context -- so the count stops at the next main-chain turn whose
        context fell below half the one before it.
        """
        steps, moved, kept_now = self.steps, self.moved, self.kept_now
        cut = [False] * len(steps)
        last = None
        for j, sj in enumerate(steps):
            if sj.side:
                continue
            if (last is not None and not moved[j]
                    and (sj.real_ctx < 0.5 * steps[last].real_ctx
                         or (kept_now and sj.compacted and self._compacts(sj, sj.compacted)))):
                cut[j] = True
            last = j
        main_left, left = [0] * len(steps), 0
        for j in range(len(steps) - 1, -1, -1):
            main_left[j] = left
            if steps[j].side:
                continue
            left = 0 if cut[j] else left + 1
        return main_left

    def _dropped(self, i: int, st: Step, ctx: float, today: bool) -> tuple[float, bool]:
        """The context after a compaction on record, and whether it is left out here."""
        real_prev = self.real_prevs.get(st.chain, 0)
        # The session compacted: it dropped a share of its context, so the
        # replay drops the same share. Without this the simulated context
        # runs away from the real one and every later turn is priced against
        # a conversation that never existed.
        # One that moved happens when this regime's own context fills. One
        # that stays leaves a size, not a share, and a context already under
        # that size had nothing to compact.
        skip = self.moved[i]
        if today and st.compacted and not skip:
            left = max(0, st.real_ctx - st.adm - (0 if st.side else self.trim))
            skip = ctx < left
            ctx = min(ctx, float(left))
        elif not skip and real_prev and st.real_ctx < real_prev:
            ctx *= st.real_ctx / real_prev
        self.real_prevs[st.chain] = st.real_ctx
        return ctx, skip

    def _restarts(self, st: Step, ctx: float) -> bool:
        regime = self.regime
        return bool(regime.split_turns and not st.side and self.since == regime.split_turns) or (
            regime.restart_cold is not None and st.cold and ctx >= regime.restart_cold
            and ctx * (st.write_rate - st.read_rate) / M >= COLD_MIN_WORTH)

    def _restarted(self, st: Step, cheap: str | None) -> float:
        """Open a fresh session here. Its cost is booked, and its context returned."""
        first, fresh, reopen = self.first, self.fresh, self.reopen
        # A cold one also pays its recorded rebuild below, at the new size, so
        # its opening is charged twice. That errs against the option.
        # A fresh session starts at the opening context, not at the
        # session's smallest context: `floor_ctx` can sit below the
        # opening on a session that compacted, and a restart cannot
        # open smaller than an opening. It also has to be told what the
        # last one knew, which is written in at the cache-write rate.
        self.since = 0
        handoff = self.regime.handoff_tokens
        ctx = float(fresh + handoff - self.trim)
        # At the new session's size, not the long prompt it replaces.
        cost = reopen + handoff * _swapped_rates(st, st.model, int(ctx)).cache_write / M
        stay = cost
        if (cheap and cheap != st.model and st.inp > 0
                and fits(cheap, int(ctx))):
            # `st.inp > 0`: the catalog carries free endpoints, and a
            # recorded turn on one has an input rate of zero. Rescaling
            # by a ratio of rates divides by it. The opening is
            # re-priced part by part, like every other turn below.
            s0 = first
            size = reopen / s0.in_cost if s0.in_cost else 1.0
            cost = (swapped_input(s0, _swapped_rates(s0, cheap),
                                  context_scale=size, kept_frac=size)
                    if s0.model == st.model else reopen * rate(cheap, st.on).inp / st.inp)
            cost += handoff * _swapped_rates(st, cheap, int(ctx)).cache_write / M
            cost = min(cost, stay) if self.floor else cost
        self.res.restart += cost
        self.res.restarts += 1
        return ctx

    def _delegated(self, i: int, st: Step, ctx: float, tool_part: int,
                   today: bool) -> int | None:
        """The summary a subagent hands back for this read. None if sending it loses."""
        summary = max(1, int(tool_part * self.regime.summary_ratio))
        main_r = Rates.for_model(st.model, ttl=st.ttl, on=st.on)
        overhead = ctx * main_r.cache_read / M
        if self.regime.right_size:
            tier = cheapest_tier(tool_part, summary, p_fail=self.regime.p_fail,
                                 overhead=overhead, on=st.on, models=self.models)
            sub_model = self.models[tier.name]
        else:
            sub_model = self.regime.sub_model
        redo = sub_run_cost(self.t2m, min(tool_part, context_window(self.t2m, tool_part)),
                            summary, st.on)
        run = sub_run_cost(sub_model, tool_part, summary, st.on)
        # The guard delegates only what is cheaper delegated, and so
        # does this. Without the test, every result over the size
        # floor went out, including the ones whose subagent opening and
        # dispatch turn cost more than carrying them would have.
        # A restart ends the carry, so under a split regime the horizon
        # is the turns left before the next one, not in the session.
        horizon = self.main_left[i]
        if self.regime.split_turns:
            horizon = min(horizon, self.regime.split_turns - 1 - self.since)
        if today:
            fills = bisect_right(
                self.grown, self.grown[self.n_main] + self.regime.compact_at - ctx)
            horizon = min(horizon, max(0, fills - 1 - self.n_main))
        # Carry priced the way this replay charges it, off the turn's
        # own bill: its write cost per admitted token and its read cost
        # per carried token. List rates here and recorded costs below
        # disagree, and a gate that disagrees with the accounting it
        # gates admits delegations the accounting then scores as losses.
        w_tok = st.write_cost / st.adm if st.adm else main_r.cache_write / M
        r_tok = ((st.read_cost + st.rebuild_cost) / st.real_ctx if st.real_ctx
                 else main_r.cache_read / M)
        per_token = w_tok + r_tok * horizon
        cost_out = (run + overhead + summary * per_token
                    + self.regime.p_fail * (redo + overhead))
        if not cost_out < tool_part * per_token:
            return None
        if self.regime.right_size:
            self.res.by_tier[tier.name] = self.res.by_tier.get(tier.name, 0) + 1
        self.res.sub_run += run
        self.res.sub_escalation += self.regime.p_fail * (redo + overhead)
        self.res.dispatch += overhead
        self.res.delegated += 1
        self.res.delegated_tokens += tool_part
        return summary

    def _kept(self, i: int, st: Step, ctx: float, raw: int, keep_out: float,
              today: bool) -> float:
        """Tokens this turn admits, of the `raw` it admitted."""
        regime = self.regime
        # Terseness and effort both attack assistant output and compose
        # on it; tool discipline attacks the other half. Neither reaches
        # the other's half, which is the whole reason the split is
        # measured rather than assumed.
        share = self.shared.output_share
        keep_adm = share * keep_out + (1.0 - share) * (1.0 - regime.tool_discipline)
        # Only a tool result can be sent elsewhere, and only from the main
        # chain. The model's own output stays where it was written, on the
        # model that wrote it, and keeps its terseness and effort scaling.
        tool_part = min(raw, st.tool_part)
        if regime.delegate_above is None or st.side or tool_part < regime.delegate_above:
            return raw * keep_adm
        if self.floor:
            return min(raw * keep_adm, max(1, int(tool_part * regime.summary_ratio))
                       + (raw - tool_part) * keep_out)
        summary = self._delegated(i, st, ctx, tool_part, today)
        if summary is None:
            return raw * keep_adm
        return float(summary) + (raw - tool_part) * keep_out

    def _packed(self, st: Step, ctx: float, kept: float, cheap: str | None,
                today: bool) -> tuple[float, float, float]:
        """The context after a compaction this turn needs, and its cost on each model."""
        packed = packed_cheap = 0.0
        if today and self.floor:
            # Never below what a compaction leaves, and nothing paid for it.
            ctx = min(ctx, float(max(0, self.kept_now - self.trim)))
        elif (today and ctx + kept > self.regime.compact_at
                and ctx > self.kept_now + COMPACT_REFILL):
            left = max(0, self.kept_now - (0 if st.side else self.trim))
            if self.refills[st.chain]:
                self.refills[st.chain] -= 1
            else:
                left += COMPACT_REFILL
            packed = packed_cheap = (ctx * st.read_rate + COMPACT_SUMMARY * st.out_rate
                                     + left * st.write_rate) / M
            if cheap and cheap != st.model and fits(cheap, int(ctx)):
                cr = _swapped_rates(st, cheap, int(ctx))
                packed_cheap = (ctx * cr.cache_read + COMPACT_SUMMARY * cr.out
                                + left * cr.cache_write) / M
            self.res.compactions += 1
            ctx = float(left)
        return ctx, packed, packed_cheap

    def _bill(self, st: Step, ctx: float, kept: float, raw: int, keep_out: float,
              cheap: str | None, today: bool, skip: bool,
              packed: float, packed_cheap: float) -> None:
        """Price one turn at the context the regime leaves it.

        Rebuilding the input side from first principles -- context at the
        cache-read rate plus admissions at the write rate -- missed the
        measured total by 22%, because a real turn's uncached / read /
        written split is not recoverable from the context size alone. It
        does not have to be, as long as the recorded number is scaled by
        the right quantity: reads and uncached input by how much context
        the regime left this turn carrying, writes by how much of the
        admission it kept.

        Scaling both by context was wrong in a way that only showed up at
        the extremes, which is where the recommendations live. Splitting
        every 19 turns cuts carried context ~12x; it does not cut what the
        session writes at all, because the same content is still admitted,
        just into a shorter-lived context. Charging writes as if they had
        fallen 12x too made restarts look free a second time over.
        """
        scale = (ctx / st.real_ctx) if st.real_ctx else 1.0
        kept_frac = (kept / raw) if raw else 1.0
        in_cost = ((st.read_cost + st.rebuild_cost) * scale
                   + st.write_cost * kept_frac)
        if skip:
            # Its rebuild was the compaction. Without one it is a cache read.
            st = replace(st, read_cost=st.real_ctx * st.read_rate / M,
                         uncached_cost=0.0, rebuild_cost=0.0, write_cost=0.0)
            in_cost = st.read_cost * scale
        out_cost = st.out_cost * keep_out

        # Running the session on a cheaper model is a pure rate substitution
        # on the recorded accounting -- no cache rebuild, because there was
        # never a prefix on the expensive model to lose. It only applies to
        # turns the cheaper model could actually have held.
        # A subagent has its own lever, settled for the whole run once the
        # session ends. Deciding by turn moved a run back to the dear model
        # when it outgrew the cheap one, with no cache rebuild charged.
        if (cheap and cheap != st.model
                and st.inp > 0 and st.out_rate > 0
                and fits(cheap, int(ctx if today else max(ctx, st.real_ctx)))):
            # Both rates strictly positive: the substitution below is a
            # ratio, and a turn recorded on a free endpoint (the catalog
            # carries sixteen) has a rate of zero on one or both sides.
            cr = _swapped_rates(st, cheap, int(ctx))
            in_new = swapped_input(st, cr, context_scale=scale, kept_frac=kept_frac)
            in_new += packed_cheap
            in_cost += packed
            out_new = out_cost * (cr.out / st.out_rate)
            if st.side:
                run = self.runs.setdefault(st.chain, [0.0, 0.0, True])
                run[0] += in_cost + out_cost
                run[1] += in_new + out_new
            elif self.floor:
                self.res.main_input += min(in_cost + out_cost, in_new + out_new)
            else:
                self.res.main_input += in_new
                self.res.main_out += out_new
                self.res.session_rework += self.regime.session_rework * (in_cost + out_cost)
                self.res.reprised += 1
        elif st.side:
            run = self.runs.setdefault(st.chain, [0.0, 0.0, True])
            run[0] += in_cost + out_cost + packed
            run[1] += in_cost + out_cost + packed
            # Already on the cheap model, or free: nothing stops the run.
            # Too big for it: the run stays where it was.
            if cheap and cheap != st.model and not fits(
                    cheap, int(ctx if today else max(ctx, st.real_ctx))):
                run[2] = False
        else:
            self.res.main_input += in_cost + packed
            self.res.main_out += out_cost

    def turn(self, i: int, st: Step) -> None:
        regime, res = self.regime, self.res
        res.turns += 1
        keep_out = (1.0 - regime.terseness) * st.effort_keep.get(regime.effort, 1.0)
        # A subagent opens at the size it was recorded opening at.
        ctx = self.ctxs.get(st.chain, float(st.real_ctx))
        self.n_main += not st.side
        self.since += not st.side
        cheap = regime.subagent_model if st.side else regime.session_model
        if st.pinned or (st.side and regime.subagent_default_only and not st.default):
            cheap = None
        today = bool(self.kept_now) and self._compacts(st, ctx)
        ctx, skip = self._dropped(i, st, ctx, today)
        if self._restarts(st, ctx):
            ctx = self._restarted(st, cheap)

        raw = st.adm
        if regime.refuse_duplicates:
            # A refusal is a deletion, not a compression: the call does not
            # run, so the tokens are never written and never carried. That
            # is why it is subtracted before the delegation gate rather
            # than folded into `tool_discipline`, which scales what is
            # admitted rather than removing a measured part of it.
            raw = max(0, raw - st.dup)
            res.refused_tokens += st.dup
        res.admitted_tokens += raw
        kept = self._kept(i, st, ctx, raw, keep_out, today)
        # Admit before pricing. `adm[i]` is the growth that happened
        # *between* the previous turn and this one, so it is already in the
        # context this turn has to read; charging it from the next turn
        # onward under-prices every turn by one admission.
        ctx, packed, packed_cheap = self._packed(st, ctx, kept, cheap, today)
        ctx += kept
        self.ctxs[st.chain] = ctx
        self._bill(st, ctx, kept, raw, keep_out, cheap, today, skip, packed, packed_cheap)

    def settle(self) -> None:
        """Book the subagents' runs, each where the regime leaves it."""
        for was, now, whole in self.runs.values():
            redo = 0.0 if self.floor or now >= was else self.regime.p_fail * was
            # Chosen run by run, only the ones that pay are moved. A default
            # moves them all, including any it makes dearer.
            if whole and (now + redo < was or self.regime.subagent_default_only):
                self.res.agent_run += now
                self.res.agent_rework += redo
            else:
                self.res.agent_run += was


def replay(sessions, regime: Regime, *, output_share: float = DEFAULT_OUTPUT_SHARE,
           on: date | None = None, floor: bool = False) -> Result:
    """Re-price every recorded turn under `regime`.

    `sessions` may be a session dict or the output of `prepare()`; callers that
    replay repeatedly should prepare once and pass that.

    `session_model` is the one lever here that this repo has previously argued
    against, so it is worth being exact about what changed. The standing result
    is that downgrading a **warm** conversation loses money: the prompt cache is
    model-scoped, so the cheaper model re-reads the whole prefix uncached, and
    `adder savings` prices that swap at $22 out of $4,818.

    That argument is about a switch. It says nothing about the model a session
    *starts* on, because a session that begins on Sonnet never had an Opus
    prefix to invalidate -- there is no rebuild, only a cheaper rate applied to
    every turn from the first one. Nothing in the transcripts contradicts this;
    the question had simply never been asked, because the router was built to
    decide turns rather than sessions.

    What it costs instead is capability, and that is not free and not measurable
    from a transcript that only ever ran on one model. So it is priced as
    rework: `session_rework` of the session is redone at the original model's
    rate. That fraction is an assumption, it is the weakest number in this
    module, and the report prints it next to the row rather than burying it.
    """
    prepared = sessions if isinstance(sessions, list) else prepare(sessions, on)
    shared = _Shared(regime, Result(regime=regime), output_share, floor,
                     prepared.kept if isinstance(prepared, Today) else None, ladder_models())
    for start_ctx, floor_ctx, steps in prepared:
        session = _Replayed(shared, start_ctx, floor_ctx, steps)
        for i, st in enumerate(steps):
            session.turn(i, st)
        session.settle()
    return shared.res


# The regimes the report walks through, each one adding a single lever to the
# one above it. Cumulative on purpose: the levers are substitutes, so quoting
# them independently and adding them up double-counts the same pool.
def ladder(delegate_above: int | None = 5_000, split_turns: int = 300,
           effort: str = "medium", session_model: str = CURRENT["sonnet"],
           session_rework: float = 0.20,
           handoff_tokens: int = DEFAULT_HANDOFF,
           prefix_tokens: int | None = None,
           main_model: str = CURRENT["opus"],
           subagent_model: str = CURRENT["sonnet"]) -> list[Regime]:
    steps = [Regime()]
    # Placement first, price second, and deliberately in that order: the first
    # row delegates to the model the session was already on, so it measures the
    # value of moving the read out of context with the model held fixed. Only
    # then does right-sizing get to claim what choosing the tier is worth.
    # None is `recommended_threshold` finding that delegating never pays.
    what = ("delegate no reads: it never pays here" if delegate_above is None
            else f"delegate reads over {delegate_above:,} tok")
    steps.append(replace(steps[-1], label=what,
                         delegate_above=delegate_above, right_size=False,
                         sub_model=main_model))
    steps.append(replace(steps[-1], label="+ right-size the subagent",
                         right_size=True))
    steps.append(replace(steps[-1], label=f"+ split sessions at {split_turns} turns",
                         split_turns=split_turns, handoff_tokens=handoff_tokens))
    if prefix_tokens is not None:
        steps.append(replace(steps[-1],
                             label=f"+ trim the loaded prefix to {prefix_tokens:,} tok",
                             prefix_tokens=prefix_tokens))
    steps.append(replace(steps[-1], label=f"+ effort down to {effort}", effort=effort))
    steps.append(replace(steps[-1], label="+ 30% terser, 40% less tool output",
                         terseness=0.30, tool_discipline=0.40))
    steps.append(replace(steps[-1],
                         label=f"+ start sessions on {session_model}",
                         session_model=session_model, session_rework=session_rework))
    steps.append(replace(steps[-1], label=f"+ run subagents on {subagent_model}",
                         subagent_model=subagent_model))
    return steps


def frontier(delegate_above: int = 1_000, split_turns: int = 15) -> Regime:
    """Every lever pushed to the end of its range, as the family's floor.

    Not a recommendation -- splitting every 15 turns and cutting output by half
    is a different way of working, and the assumptions behind it are exactly the
    ones the module docstring flags as unsettled. It is here to bound the claim:
    if a target does not fit under this, no combination of the levers in this
    file reaches it, and saying so is more useful than an optimiser that keeps
    searching.
    """
    return Regime(
        label="everything, at the end of its range",
        delegate_above=delegate_above, split_turns=split_turns, effort="low",
        terseness=0.50, tool_discipline=0.60, right_size=True,
        session_model=CURRENT["sonnet"], subagent_model=CURRENT["sonnet"],
    )


def dominant_model(sessions) -> str:
    """The model the spend is actually on. Cost-weighted, not turn-weighted."""
    spend: dict[str, float] = {}
    for s in sessions.values():
        for t in s.turns:
            spend[t.model] = spend.get(t.model, 0.0) + t.cost()
    return max(spend, key=spend.get) if spend else _settings.session_model()


def recommended_cadence(sessions, *, handoff_tokens: int = DEFAULT_HANDOFF,
                        model: str | None = None,
                        on: date | None = None) -> tuple[int, Opening, str]:
    """How often to restart, solved from the measurement instead of picked by hand.

    The old default was 300 turns, which was a round number chosen to be
    defensible rather than derived. With the restart price measured rather than
    assumed, there is a closed form for it -- `k* = sqrt(2W/(m*r*g))` -- and it
    can be evaluated against this workload's own growth rate, re-read multiplier
    and opening cost. On this machine it answers 19 turns, not 300, and the
    difference is almost entirely the cache: a restart re-reads the shared floor
    instead of rebuilding it.

    Returns the cadence, the opening it was priced from, and a sentence saying
    where the number came from -- including when it came from a prior, because
    a machine with no transcripts gets the pessimistic cold-rebuild answer and
    should be told so.
    """
    from adder.measure.window.carry import Carry
    from adder.measure.window.prefix import cadence, measure, weighted_median_turns

    op = measure(sessions)
    c = Carry.measure(sessions)
    model = model or dominant_model(sessions)
    mult = c.mult_for(model, on)
    k, _at_k, _never = cadence(op, model=model, growth=max(1.0, c.growth),
                             read_mult=mult, handoff_tokens=handoff_tokens,
                             observed_turns=weighted_median_turns(sessions), on=on)
    basis = "measured" if op.measured else "prior (no openings to measure)"
    why = (f"{k:,} turns: k* = sqrt(2W/(m*r*g)) at a ${op.cost(model, handoff_tokens=handoff_tokens, on=on):,.4f} "
           f"restart [{basis}], {c.growth:,.0f} tok/turn of growth and a "
           f"{mult:.3f}x re-read multiplier")
    return k, op, why


def recommended_threshold(sessions, *, split_turns: int | None = None,
                          sub_model: str | None = None, p_fail: float = 0.15,
                          model: str | None = None, ttl: str = "1h",
                          on: date | None = None) -> tuple[int | None, str]:
    """The admit size above which delegating pays, solved rather than picked.

    5,000 tokens was a round number, and it is the wrong one in a way that only
    shows up once the cadence is solved. Both sides of the delegation decision
    are affine in the read size, so `carry.delegate_threshold` gets the
    break-even in one division -- and it depends on how many turns will re-read
    the content, which is exactly what the restart cadence sets. A 19-turn
    cycle leaves ~9 re-reads to avoid, not ~500.

    That cuts both ways and the direction is not the obvious one. A shorter
    horizon raises the threshold, because there is less carry to save; but even
    with *no* re-reads at all the threshold stays small, because admitting a
    token to an Opus context costs 2.00x its input rate as a cache write while
    reading it once on Haiku costs 1.00x of a rate five times lower. Delegation
    is not only a carry play. Measured here it lands near 800 tokens, and the
    hand-picked 5,000 was leaving most of the lever unused.

    Returns None when delegation never pays, which is a real answer and better
    than a threshold nobody will reach.
    """
    from adder.measure.window.carry import Carry, delegate_threshold
    from adder.measure.window.prefix import measure, weighted_median_turns

    c = Carry.measure(sessions)
    op = measure(sessions)
    model = model or dominant_model(sessions)
    turns = split_turns or weighted_median_turns(sessions) or 1
    # A step lands at a random point in the cycle, so it has half of one left.
    horizon = max(1, turns // 2)
    # If a delegated step fails, the main session re-reads its context to redo
    # the work. Priced off the floor, which is the part a restart cannot avoid.
    overhead = op.floor_tokens * c.mult_for(model, on) * rate(model, on).inp / M
    x, why = delegate_threshold(main_model=model,
                                sub_model=sub_model or _settings.sub_model(),
                                remaining_turns=horizon, carry=c, p_redo=p_fail,
                                redo_overhead=overhead, ttl=ttl, on=on)
    if x == float("inf"):
        return None, why
    # Rounded, because this is a rule a person or a hook applies, and nobody
    # applies "delegate anything over 799 tokens".
    return max(100, round(x / 100.0) * 100), why


def report(root: Path | str = DEFAULT_ROOT, *, target: float = 10.0,
           delegate_above: int | None = None, split_turns: int | None = None,
           effort: str = "medium", session_model: str = CURRENT["sonnet"],
           session_rework: float = 0.20, handoff_tokens: int = DEFAULT_HANDOFF,
           prefix_tokens: int | None = None, on: date | None = None,
           subagent_model: str = CURRENT["sonnet"]) -> int:
    from adder.measure.spend.debt import output_share_of_growth

    sessions = load_named(root, use_cache=True)
    measured = sum(s.cost_on(on) for s in sessions.values())
    if not measured:
        from adder.core.trace import unread_count
        from adder.util.render import nothing_found
        n_files, example = unread_count(root)
        print("\n" + nothing_found("priced turns", str(root),
                                   unread=n_files, example=example) + "\n")
        return 1

    share = output_share_of_growth(sessions)
    recorded = prepare(sessions, on)
    as_run = replay(recorded, Regime(), on=on).total
    prepared = as_today(recorded, sessions)
    # The cadence is solved from this workload unless the caller names one.
    cadence_note = ""
    if split_turns is None:
        split_turns, opening, cadence_note = recommended_cadence(
            sessions, handoff_tokens=handoff_tokens, on=on)
    threshold_note = ""
    if delegate_above is None:
        delegate_above, threshold_note = recommended_threshold(
            sessions, split_turns=split_turns, on=on)
    steps = ladder(delegate_above, split_turns, effort, session_model,
                   session_rework, handoff_tokens, prefix_tokens,
                   main_model=dominant_model(sessions), subagent_model=subagent_model)
    results = [replay(prepared, r, output_share=share, on=on) for r in steps]
    base = results[0]

    residual = (as_run - measured) / measured if measured else 0.0
    print(f"\n  Measured spend            ${measured:>10,.0f}   "
          f"{base.turns:,} turns, {len(sessions)} sessions")
    print(f"  Replay of the same turns  ${as_run:>10,.0f}   residual {residual:+.1%}")
    print(f"  On today's Claude Code    ${base.total:>10,.0f}   compacting near 400K, as it "
          "does by default now;")
    print("  everything below is relative to this")
    if abs(residual) > 0.25:
        print("  ! the replay does not reproduce the measured total closely enough;")
        print("    treat the multiples below as illustrative, not as a quote")
    print(f"  Context growth is ~{share:.0%} assistant output, "
          f"~{1 - share:.0%} tool output and user input.")
    if cadence_note:
        print(f"  Restart cadence, solved rather than assumed: {cadence_note}.")
        print(f"  A restart is charged what an opening actually costs -- "
              f"{opening.warm_share:.0%} of it is a cache read.")
    if threshold_note:
        print(f"  Delegation threshold, likewise: {threshold_note}.")
    print()

    print("  Each row adds ONE lever to the row above it. They are substitutes:")
    print("  quoting them separately and adding up double-counts the same pool.\n")
    print(f"  {'regime':<42}{'total':>11}{'vs baseline':>13}{'tok deleg.':>12}")
    print("  " + "-" * 77)
    for res in results:
        mult = base.total / res.total if res.total else float("inf")
        dele = f"{res.delegated_share:.0%}" if res.regime.delegate_above else "-"
        label = "today's Claude Code" if res is base else res.regime.label
        print(f"  {label:<42}${res.total:>10,.0f}{mult:>12.1f}x{dele:>12}")

    best = results[-1]
    if best.delegated_share > 0.75:
        print()
        print(f"  {best.delegated_share:.0%} of admitted tokens are delegated at this "
              f"threshold, which is not a")
        print("  tweak to how you work -- it is the orchestrator pattern: the main "
              "session holds")
        print("  the thread and almost every step that would admit content runs "
              "somewhere else.")
        print(f"  MODELLED: that each delegated step hands back "
              f"{best.regime.summary_ratio:.0%} of what it read without")
        print("  losing what the session needed from it. At this share that "
              "assumption carries")
        print("  most of the multiple, and no transcript can settle it. "
              "`adder ab` is the test.")

    if best.restarts:
        print()
        print(f"  MODELLED, and now the softest input here: the {handoff_tokens:,}-token "
              f"handoff. Restarting")
        print(f"  {best.restarts:,} times only works if {handoff_tokens:,} tokens is "
              f"enough to carry the thread. Nothing in a")
        print("  transcript records what a person needs to resume, so the multiple "
              "is quoted against")
        print("  a sweep of it rather than on its own:")
        for h in (handoff_tokens, 10_000, 20_000, 50_000):
            if h < handoff_tokens:
                continue
            k, _op, _why = recommended_cadence(sessions, handoff_tokens=h, on=on)
            alt = replay(prepared, replace(best.regime, split_turns=k,
                                           handoff_tokens=h),
                         output_share=share, on=on)
            mult = base.total / alt.total if alt.total else float("inf")
            print(f"    {h:>7,}-token handoff  restart every {k:>3,} turns   "
                  f"${alt.total:>7,.0f}{mult:>7.1f}x")

    print()
    print("  Where the remaining money is:")
    for name, amount, note in (
        ("carrying the main context", best.main_input,
         "what is left of the pool after splitting and delegation"),
        ("main-session output", best.main_out, "generation, at the session model's rate"),
        ("the subagents you already run", best.agent_run,
         f"on {best.regime.subagent_model or 'the models they were recorded on'}"),
        ("redoing what they get wrong", best.agent_rework,
         f"at p_fail {best.regime.p_fail:.0%}, an assumption"),
        ("delegated steps", best.sub_run, "read once, on the tier that fits"),
        ("redoing the ones that fail", best.sub_escalation,
         f"at p_fail {best.regime.p_fail:.0%}"),
        ("dispatching them", best.dispatch,
         "the main-context turn that issues each delegation"),
        ("rework on the session model", best.session_rework,
         f"at {best.regime.session_rework:.0%}, an assumption not a measurement"),
        ("restarting sessions", best.restart,
         f"{best.restarts:,} restarts, priced off what openings cost"),
    ):
        pct = 100 * amount / best.total if best.total else 0.0
        print(f"    ${amount:>9,.0f}{pct:>7.1f}%  {name:<32}{note}")
    if best.regime.session_model:
        print(f"\n  {best.reprised:,} of {best.turns:,} turns would have fit in "
              f"{best.regime.session_model}; the rest stayed where they were.")
        print(f"  MODELLED: {best.regime.session_rework:.0%} of the session is "
              f"redone at the original model's rate. Nothing in a transcript that")
        print("  only ever ran on one model can settle that number. Vary it with "
              "--session-rework.")
    if best.by_tier:
        mix = "  ".join(f"{k} {v:,}" for k, v in sorted(best.by_tier.items()))
        print(f"\n  Subagent tier mix, chosen by expected cost: {mix}")

    _target_verdict(prepared, base, best, share, target, session_rework, on)
    return 0


# The search grid, and how disruptive each setting is to live with.
#
# A cheaper regime is not automatically a better one: restarting every 50 turns
# and halving output is a different job, not a discount. So the search does not
# minimise cost -- it finds the *mildest* configuration that reaches the target,
# scored on a scale that is a stated judgement rather than a measurement. Someone
# who disagrees with the ordering can read it here and change it.
GRID: dict[str, list[tuple[object, int]]] = {
    "delegate_above": [(None, 0), (10_000, 1), (5_000, 2), (2_000, 3), (1_000, 4)],
    # 25 and 15 are here because restarting is now priced. While a split was
    # free the grid had no business offering cadences a person would feel; now
    # that each one costs a measured ~$0.10, the optimiser has to earn them.
    "split_turns": [(None, 0), (300, 1), (200, 2), (150, 3), (100, 4), (50, 6),
                    (25, 8), (15, 10)],
    "effort": [(None, 0), ("medium", 1), ("low", 3)],
    "writing": [((0.0, 0.0), 0), ((0.20, 0.30), 1), ((0.30, 0.40), 2), ((0.50, 0.60), 4)],
    # (session, subagents). Subagents move first: nobody is talking to one.
    "models": [((None, None), 0), ((None, CURRENT["sonnet"]), 1),
               ((CURRENT["sonnet"], CURRENT["sonnet"]), 3)],
}


def _candidates() -> list[tuple[int, dict]]:
    """Every grid point, mildest first. Deterministic order, no wall clock."""
    out = []
    for d, sd in GRID["delegate_above"]:
        for sp, ss in GRID["split_turns"]:
            for ef, se in GRID["effort"]:
                for (te, td), sw in GRID["writing"]:
                    for (sm, am), sms in GRID["models"]:
                        out.append((sd + ss + se + sw + sms, {
                            "delegate_above": d, "split_turns": sp, "effort": ef,
                            "terseness": te, "tool_discipline": td,
                            "session_model": sm, "subagent_model": am,
                        }))
    out.sort(key=lambda row: row[0])
    return out


def _cheapest_at(sessions, split_turns, delegate_above, output_share: float,
                 on: date | None) -> float:
    """A total no grid point at this cadence and threshold can get under.

    `replay(floor=True)`: writing cut hardest, every delegation free, every turn
    on whichever model is cheaper, nothing redone. Every cost here only rises
    with context, and that context is the smallest any setting leaves. Replaying
    the strongest *regime* instead was not a floor: with nothing redone it
    delegated steps that are cheaper kept. A target out of reach used to be
    answered by replaying all of the grid: 24 minutes on 540K turns.
    """
    hard = GRID["writing"][-1][0]
    sm, am = GRID["models"][-1][0]
    return replay(sessions, Regime(
        split_turns=split_turns, delegate_above=delegate_above,
        effort=GRID["effort"][-1][0], terseness=hard[0], tool_discipline=hard[1],
        session_model=sm, subagent_model=am),
        output_share=output_share, on=on, floor=True).total


def solve(sessions, *, target: float, baseline: float, output_share: float,
          session_rework: float = 0.20, on: date | None = None
          ) -> tuple[Regime | None, Result | None, int]:
    """Mildest regime on the grid that reaches `target`. None if nothing does.

    Exhaustive within a severity level, and ascending across them. The levers
    interact through one shared pool, so a greedy walk down the biggest-lever-
    first path lands on a configuration that is cheap and needlessly harsh; but
    once *some* configuration at severity k works, nothing at severity k+1 can
    be a better answer, so the search stops there.

    That early exit is for clarity more than speed -- most of the grid sits at
    or below the severity that usually wins, so it skips less than a third of
    the work. What made the search usable was `prepare()`: precomputing each
    turn's recorded cost once instead of per regime took it from 37 seconds to
    10 on 20,000 turns.
    """
    if target <= 0:
        raise ValueError(
            f"target must be a positive multiple of today's spend, got {target!r}; "
            "`target=2` asks how to halve the bill")
    need = baseline / target
    best: tuple[Regime, Result, int] | None = None
    current = None
    reach: dict[tuple, float] = {}
    for severity, params in _candidates():
        at = (params["split_turns"], params["delegate_above"])
        if at not in reach:
            reach[at] = _cheapest_at(sessions, *at, output_share, on)
        if reach[at] > need * (1 + 1e-9):
            continue
        if best is not None and severity > current:
            break                      # a harsher level cannot improve on a hit
        current = severity
        r = Regime(label="solved", session_rework=session_rework, **params)
        res = replay(sessions, r, output_share=output_share, on=on)
        if res.total > need:
            continue
        if best is None or res.total < best[1].total:
            best = (r, res, severity)
    return best if best is not None else (None, None, 0)


def _multiple(text: str) -> float:
    """An argparse type for a reduction factor. It is a divisor, so never zero."""
    import argparse

    try:
        x = float(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from e
    if x <= 0:
        raise argparse.ArgumentTypeError(
            f"--target is a multiple of today's spend and must be above zero, "
            f"got {x:g}; `--target 2` asks how to halve the bill")
    return x


def _target_verdict(sessions, base: Result, best: Result, share: float,
                    target: float, session_rework: float, on: date | None) -> None:
    """Say plainly whether the target is reachable, and stop short of pretending."""
    achieved = base.total / best.total if best.total else float("inf")
    need = base.total / target
    print(f"\n  Target {target:.0f}x means getting ${base.total:,.0f} down to "
          f"${need:,.0f}.")
    if achieved >= target:
        print(f"  The regime above reaches {achieved:.1f}x. Target met, on these "
              f"assumptions;")
        print("  run `adder quality` before and after, because none of this is free.")
        return

    print(f"  The regime above reaches {achieved:.1f}x, short by "
          f"${best.total - need:,.0f}.")
    print("  Searching the grid for the mildest configuration that does...",
          flush=True)
    reg, res, severity = solve(sessions, target=target, baseline=base.total,
                               output_share=share, session_rework=session_rework, on=on)
    if reg is None:
        edge = replay(sessions, frontier(), output_share=share, on=on)
        edge_mult = base.total / edge.total if edge.total else float("inf")
        floor = edge.main_out + edge.sub_run + edge.agent_run
        print(f"  Nothing on the grid reaches it. The hardest setting of every "
              f"lever reaches {edge_mult:.1f}x")
        print(f"  (${edge.total:,.0f}), of which ${floor:,.0f} is work that has to "
              f"happen somewhere at somebody's")
        print("  rate. Getting past that needs a different lever, not a harder "
              "setting on these ones.")
        return

    print(f"  The mildest configuration on the grid that does reach it "
          f"(${res.total:,.0f}, {base.total / res.total:.1f}x):")
    print(f"    {_describe(reg)}")
    print(f"  Severity {severity} on the scale in `plan.GRID` -- lower is less "
          f"change to how you work.")
    print("  Every one of those is an assumption about work you have not done yet. "
          "Run it,")
    print("  then `adder verify --since <date>` to find out which of them held.")


def _describe(r: Regime) -> str:
    bits = []
    if r.session_model:
        bits.append(f"start sessions on {r.session_model}")
    if r.subagent_model:
        bits.append(f"run subagents on {r.subagent_model}")
    if r.delegate_above:
        bits.append(f"delegate anything over {r.delegate_above:,} tok")
    if r.split_turns:
        bits.append(f"restart every {r.split_turns} turns")
    if r.effort:
        bits.append(f"effort {r.effort}")
    if r.terseness:
        bits.append(f"{r.terseness:.0%} terser")
    if r.tool_discipline:
        bits.append(f"{r.tool_discipline:.0%} less tool output")
    return ", ".join(bits)


def _json_report(a) -> int:
    """The same regimes `report` prints, as data.

    Shares the ladder and the solver rather than reconstructing them: a JSON
    view that recomputes the regime grid by hand is a second answer waiting to
    disagree with the first.
    """
    import json

    from adder.measure.spend.debt import output_share_of_growth

    sessions = load_named(a.root, use_cache=True)
    measured = sum(s.cost_on() for s in sessions.values())
    if not measured:
        print(json.dumps({"error": "no priced turns", "root": a.root}))
        return 1
    share = output_share_of_growth(sessions)

    recorded = prepare(sessions)
    as_run = replay(recorded, Regime()).total
    prepared = as_today(recorded, sessions)
    split_turns, cadence_note = a.split_turns, ""
    if split_turns is None:
        split_turns, _opening, cadence_note = recommended_cadence(
            sessions, handoff_tokens=a.handoff)
    delegate_above, threshold_note = a.delegate_above, ""
    if delegate_above is None:
        delegate_above, threshold_note = recommended_threshold(
            sessions, split_turns=split_turns)

    steps = ladder(delegate_above, split_turns, a.effort, a.session_model,
                   a.session_rework, a.handoff, a.prefix,
                   main_model=dominant_model(sessions), subagent_model=a.subagent_model)
    results = [replay(prepared, r, output_share=share) for r in steps]
    base, result = results[0], results[-1]
    solved, solved_res, severity = solve(
        prepared, target=a.target, baseline=base.total, output_share=share,
        session_rework=a.session_rework)

    def block(r):
        return {
            "total": round(r.total, 4),
            "main_input": round(r.main_input, 4),
            "main_out": round(r.main_out, 4),
            "sub_run": round(r.sub_run, 4),
            "sub_escalation": round(r.sub_escalation, 4),
            "agent_run": round(r.agent_run, 4),
            "agent_rework": round(r.agent_rework, 4),
            "dispatch": round(r.dispatch, 4),
            "session_rework": round(r.session_rework, 4),
            "restart": round(r.restart, 4),
            "turns": r.turns, "restarts": r.restarts,
            "delegated_turns": r.delegated,
            "delegated_share_of_tokens": round(r.delegated_share, 5),
            "by_tier": r.by_tier,
        }

    print(json.dumps({
        "measured": round(measured, 4),
        "replay_residual": (round((as_run - measured) / measured, 5)
                            if measured else None),
        "as_run": round(as_run, 4),
        "output_share_of_growth": round(share, 5),
        "target": a.target,
        "delegate_above": delegate_above,
        "delegate_above_reason": threshold_note,
        "split_turns": split_turns,
        "split_turns_reason": cadence_note,
        "baseline": block(base),
        "ladder": [
            {"label": r.regime.label, **block(r),
             "vs_baseline": round(base.total / r.total, 3) if r.total else None}
            for r in results
        ],
        "regime": {**block(result), "describe": _describe(result.regime)},
        "reduction": round(base.total / result.total, 3) if result.total else None,
        "solved": (None if solved is None else
                   {**block(solved_res), "describe": _describe(solved),
                    "severity": severity}),
        "solved_reduction": (None if solved_res is None or not solved_res.total
                             else round(base.total / solved_res.total, 3)),
    }))
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="adder plan",
        description="price a whole workload under a followable operating regime")
    ap.add_argument("root", nargs="?", default=None,
                    help="transcript directory (default: the `root` setting)")
    ap.add_argument("--target", type=_multiple, default=10.0,
                    help="cost reduction to test for (default: 10x)")
    ap.add_argument("--delegate-above", type=int, default=None, metavar="TOK",
                    help="admit-size that triggers delegation (default: solved "
                         "from the carry model at the chosen cadence)")
    ap.add_argument("--split-turns", type=int, default=None, metavar="N",
                    help="restart every N turns (default: solved from the "
                         "measured restart cost)")
    ap.add_argument("--handoff", type=int, default=DEFAULT_HANDOFF, metavar="TOK",
                    help=f"tokens a restarted session has to be told "
                         f"(default: {DEFAULT_HANDOFF})")
    ap.add_argument("--effort", default="medium", choices=sorted(EFFORT_OUTPUT_MULT))
    ap.add_argument("--session-model", default=CURRENT["sonnet"],
                    help="model to start sessions on (default: %(default)s)")
    ap.add_argument("--subagent-model", default=CURRENT["sonnet"],
                    help="model to run the recorded subagents on (default: %(default)s)")
    ap.add_argument("--session-rework", type=float, default=0.20, metavar="F",
                    help="modelled share of the session redone on the original "
                         "model (default: 0.20)")
    ap.add_argument("--prefix", type=int, default=None, metavar="TOK",
                    help="what-if: the always-loaded prefix (system prompt, tools, "
                         "CLAUDE.md, skills) trimmed to TOK tokens. MODELLED")
    ap.add_argument("--json", action="store_true", help="machine-readable")
    a = ap.parse_args(argv)
    # `root_of`: the argument if one was given, else the `root`
    # setting. Resolved here so two commands cannot disagree
    # about which transcript directory `adder config` names.
    a.root = str(_root_of(a))

    if a.json:
        return _json_report(a)

    rc = report(a.root, target=a.target, delegate_above=a.delegate_above,
                split_turns=a.split_turns, effort=a.effort,
                handoff_tokens=a.handoff,
                session_model=a.session_model, session_rework=a.session_rework,
                prefix_tokens=a.prefix, subagent_model=a.subagent_model)
    print()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
