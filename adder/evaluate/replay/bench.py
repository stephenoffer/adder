"""What installing this tool is worth, and what it is worth only if you obey it.

Why this is not `adder plan`
----------------------------
`plan` asks the optimiser's question: what is the cheapest way this workload
could have been run? It answers with a regime it searched for, and on this
machine that regime reaches 10x. That is the right number for setting a target
and the wrong number to quote to somebody deciding whether to install anything,
because it silently assumes they will do everything the tool says.

The question this module asks instead is the one that comes first: **what
changes if I install adder and keep working exactly as I do now?** That is a
different and much smaller number, because only two things here can act without
being obeyed -- the PreToolUse read guard, which prices a read before it lands,
and the tier definitions in `.claude/agents/`, which decide what a delegated
step runs on. Everything else in this repo is a report. A report saves nothing
until somebody acts on it.

So the ladder below is split at that line, and the split is the finding:

    installed, nothing else changed        the guard's own defaults, on this workload
    + the threshold and cadence it solves  what the reports tell you to do

Measured on the author's transcripts the first is ~1.6x and the second ~6.7x.
Reporting only the second would be the more impressive number and a lie by
omission: it is not what installing the tool gets you, it is what restructuring
your work around the tool gets you, and the second requires the first as a
prerequisite rather than the other way round.

Where the line moved
--------------------
That gap was a standing indictment of the tool and it is the reason
`adder auto` exists. An enforcing guard does not advise the delegation
threshold, it *refuses* the calls above it, so the delegation half of the
bottom rung crossed the line and became something installing gets you. What did
not cross it is the restart cadence: no hook can restart a session, and pricing
it as if one could would put back exactly the lie this module was written to
avoid. So the two are now separate rungs, and only the cadence still carries
the asterisk.

The threshold the guard enforces is not the one the reports solve for -- 800
tokens against ~300 -- because below 800 the hook starts parsing a transcript
on half of all tool calls to find money that the dollar gate has already found.
That difference is visible in the ladder rather than averaged away.

The guard's threshold is derived, not chosen
--------------------------------------------
The guard fires on a **cost** -- $0.25 by default -- and not on a token count,
so "delegate reads over N tokens" is not a setting anybody typed. N falls out of
the horizon: admitting a token to a context that will be re-read E more times
costs `(w + m*E)` times the input rate, so the size at which that reaches $0.25
is one division. It also has a floor, `GUARD_MIN_TOKENS`, which exists so the
hook does not parse a transcript on every trivial read -- and on this workload
the floor is the binding constraint, which is worth knowing before tuning the
dollar gate that is not doing the work.

What is modelled, and how far it moves the answer
-------------------------------------------------
Three inputs decide the headline and none of them is recoverable from a
transcript: what a delegated read hands back (`summary_ratio`), how often a
delegated step has to be redone (`p_fail`), and how many tokens a restarted
session needs to be told (`handoff_tokens`). They are swept rather than
asserted, and the report prints the worst corner next to the nominal figure.
The pessimistic corner lands near 3.5x, so the honest statement of the result is
a range whose floor still clears "worth doing" and whose top requires believing
that a subagent can summarise a read to a tenth of its size without losing what
the session needed. `adder ab` is the only thing here that can test that.
"""

from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass, field, replace
from datetime import date
from itertools import product
from pathlib import Path

from adder.core.filters import load_named
from adder.core.filters import root_of as _root_of
from adder.core.trace import DEFAULT_ROOT
from adder.decide.auto import WINDOW
from adder.evaluate.replay.plan import (
    DEFAULT_OUTPUT_SHARE,
    Regime,
    Result,
    as_today,
    dominant_model,
    prepare,
    recommended_cadence,
    recommended_threshold,
    replay,
)
from adder.measure.session.horizon import Horizon
from adder.measure.window.carry import AUTO_COMPACT_MARGIN, COLD_MIN_TOKENS, Carry
from adder.measure.window.prefix import DEFAULT_HANDOFF, weighted_median_turns
from adder.pricing.cost import admitted_token_cost
from adder.pricing.prices import CURRENT

# Mirrors MIN_TOKENS in .claude/hooks/pretooluse_read_guard.py. Duplicated
# rather than imported because the hook is not an importable module -- it is a
# standalone script the harness execs -- so `tests/test_bench.py` parses the
# hook and fails if these two ever drift.
GUARD_MIN_TOKENS = 2_000

# The corners the headline is quoted against. Nominal first in each tuple, so
# `corner_sweep` can report the nominal and the worst case from one grid.
SUMMARY_RATIOS = (0.10, 0.30)
P_FAILS = (0.15, 0.30)
# Haiku is cheap enough to pay with half its work redone, so that is priced as well.
HAIKU_FAILS = (*P_FAILS, 0.50)
HANDOFFS = (DEFAULT_HANDOFF, 20_000)
# For the choices that are yours: about what a bare headless Claude Code opens at, and
# a restart often enough to matter that somebody might still do it.
LEAN_PREFIX = 21_000
OFTEN = 50


def guard_threshold(*, remaining_turns: int, model: str, min_cost: float,
                    min_tokens: int = GUARD_MIN_TOKENS, ttl: str = "5m",
                    on: date | None = None) -> int:
    """Read size, in tokens, at which the shipped guard actually speaks up.

    `admitted_token_cost` is linear in the token count, so the size at which a
    read reaches `min_cost` is one division rather than a search. The floor is
    applied afterwards because the guard applies it first, as an I/O guard: it
    returns before pricing anything below `min_tokens`, so a dollar gate that
    resolves below the floor cannot fire and quoting it would overstate what the
    hook does.
    """
    per_token = admitted_token_cost(1_000_000, model, remaining_turns,
                                    ttl=ttl, on=on) / 1_000_000
    if per_token <= 0:
        return min_tokens
    return max(min_tokens, math.ceil(min_cost / per_token))


def duplicate_admissions(root: Path | str = DEFAULT_ROOT,
                         *, window=None) -> dict[tuple[str, int], int]:
    """Tokens each turn admitted that its own context already held.

    One transcript scan, handed to `prepare` so every rung of the ladder is
    replayed against the same measured set. Never raises: a bench that cannot
    read the tree should report a ladder without this row, not a traceback.
    """
    from adder.measure.window.reread import avoidable_by_turn, scan

    try:
        return avoidable_by_turn(scan(root, window=window))
    except (OSError, ValueError):
        return {}


def expected_reads(sessions) -> int:
    """Re-reads a token admitted at a cost-typical point will have to pay for.

    Taken at the midpoint of the cost-weighted median session rather than at
    turn zero. A token admitted on the opening turn is re-read by the whole
    session and one admitted on the last turn by nothing; the midpoint is the
    position an average admitted token actually occupies, and it is what the
    guard would price against over the workload as a whole.
    """
    mid = max(0, weighted_median_turns(sessions) // 2)
    left = int(Horizon.from_sessions(sessions).mean_remaining(mid))
    # As the guard counts them: a compaction ends most of the re-reading.
    return max(1, int(Carry.today(dominant_model(sessions)).expected_reads(left)))


@dataclass(frozen=True)
class Config:
    """One rung, plus whether anything in the repo makes it happen by itself."""

    label: str
    regime: Regime
    enforced: bool          # True if a hook or an agent file does this unprompted
    note: str = ""


def ladder(sessions, *, min_cost: float, handoff_tokens: int = DEFAULT_HANDOFF,
           min_tokens: int | None = None, on: date | None = None,
           enforcing: bool | None = None, refuses_duplicates: bool | None = None,
           duplicates: bool = False) -> list[Config]:
    """The four rungs, each adding exactly one thing to the one above it.

    Rungs are cumulative because the levers are substitutes: they all attack the
    same pool of re-read context, so pricing them independently and adding the
    results counts the same dollars more than once.

    `min_tokens` is the guard's own floor, and it is a *setting*
    (`guard_min_tokens`). Pinning it to the shipped default made this report
    describe a guard the reader may not be running -- and the note below says
    which of the two constraints binds, so on a machine that raised the floor
    the report named the wrong one.
    """
    model = dominant_model(sessions)
    reads = expected_reads(sessions)
    floor = GUARD_MIN_TOKENS if min_tokens is None else max(0, int(min_tokens))
    thr = guard_threshold(remaining_turns=reads, model=model, min_cost=min_cost,
                          min_tokens=floor, on=on)
    gate = math.ceil(min_cost / (admitted_token_cost(1_000_000, model, reads, on=on)
                                 / 1_000_000))
    binding = "the token floor" if thr <= floor else f"the ${min_cost:.2f} gate"

    # Whether the guard on this machine refuses the calls it prices or merely
    # describes them. It decides which side of the enforced/advised line the
    # delegation rungs fall on, and it is a *setting*, so the report has to
    # read it rather than assume it -- the same mistake this module already
    # made once by pinning the guard's floor to its shipped default.
    enforcing = _enforcing() if enforcing is None else enforcing
    if refuses_duplicates is None:
        refuses_duplicates = _enforce_level() != "off" or enforcing
    verb = "refuse over" if enforcing else "delegate over"

    rungs = [Config("no adder, on today's Claude Code", Regime(), enforced=True,
                    note="the same turns, compacting near 400K as it does by default now")]
    if duplicates:
        # First rung, and it belongs first: it is the only lever in this ladder
        # that costs nothing to be wrong about. Every other row trades
        # something -- a summary that may drop what was needed, a restart that
        # has to re-establish the thread -- and this one declines calls whose
        # results the context is already carrying. It is also the row that used
        # to be invisible: keyed on `Read`'s `file_path`, it measured zero on
        # any workload whose harness reads with `cat`.
        rungs.append(Config(
            f"+ the guard's duplicate {'refusal' if refuses_duplicates else 'advice'}",
            replace(rungs[-1].regime, label="duplicates", refuse_duplicates=True),
            enforced=True,
            note=("measured per call by `adder reread`: results whose content "
                  "the context already held, dropped turn by turn and the rest "
                  "of the session re-priced"
                  + (". `guard_enforce=certain` refuses these, so no summary "
                     "ratio and no uptake assumption stands behind this row"
                     if refuses_duplicates else
                     "; `guard_enforce` is off here, so the guard only says so "
                     "and only above its token floor -- `adder auto on` sets "
                     "`certain`, which refuses them"))))
    # Placement first with the model held fixed: this rung measures what moving
    # a read out of the context is worth on its own, before tier choice gets to
    # claim any of it.
    rungs.append(Config(
        f"+ the read guard ({verb} {thr:,} tok)",
        replace(rungs[-1].regime, label="guard", delegate_above=thr,
                right_size=False, sub_model=model),
        enforced=True,
        note=(f"${min_cost:.2f} at {reads:,} expected re-reads is {gate:,} tok; "
              f"the floor is {floor:,}, so {binding} binds"
              + ("" if enforcing else "; advisory, so this assumes it is heeded"))))
    rungs.append(Config(
        "+ the tier agents (.claude/agents)",
        replace(rungs[-1].regime, label="tiers", right_size=True),
        enforced=True,
        note="subagent tier chosen by expected cost, which is what route-t0/t1/t2 encode"))

    cadence, _opening, cadence_note = recommended_cadence(
        sessions, handoff_tokens=handoff_tokens, on=on)
    solved, solved_note = recommended_threshold(sessions, split_turns=cadence, on=on)
    # Only a lower threshold is a new rung. The replay delegates a step only
    # where delegating it pays, so lowering the size floor can only add
    # delegations that pay; a solved threshold above the guard's would remove
    # some that do, and made the ladder more expensive at this row.
    if solved is not None and solved < thr:
        # Split from the cadence, because the two are enforceable by different
        # things. A hook can refuse a read; nothing here can restart a session.
        # Bundling them made the whole of the largest rung unenforced and hid
        # the fact that most of it no longer is.
        rungs.append(Config(
            f"+ the threshold it solves for (over {solved:,} tok)",
            replace(rungs[-1].regime, label="solved", delegate_above=solved),
            enforced=False,
            note=(solved_note + ("; the guard's floor is higher, so this is advice "
                                 "— lower `guard_min_tokens` to enforce it"))))
    rungs.append(Config(
        f"+ restarting every {cadence} turns",
        replace(rungs[-1].regime, label="cadence", split_turns=cadence,
                handoff_tokens=handoff_tokens),
        enforced=False,
        note=f"{cadence_note}. No hook can restart a session; this one is yours"))
    return rungs


def _enforce_level() -> str:
    """`off`, `certain` or `full` -- what the guard on this machine will refuse.

    Read at call time and never cached, for the reason `guard.Settings` gives:
    a constant resolved at import is one no test can change and no `.adder.json`
    can override.
    """
    try:
        from adder.decide.guard import Settings
        return Settings.resolve().enforce
    except Exception:
        return "off"


def _enforcing() -> bool:
    """Is the guard configured to refuse a read on *size*?

    `certain` refuses duplicates and nothing else, so it does not move the
    delegation threshold above the line. That distinction is the whole reason
    this is not a boolean any more: the duplicate refusal was landing on the
    unenforced side of a report about what installing the tool gets you, while
    being the one thing here that needs no uptake assumption at all.
    """
    return _enforce_level() == "full"


def _last_enforced(configs: list[Config]) -> int:
    """Index of the last rung before the first one somebody has to act on."""
    return next((i for i, c in enumerate(configs) if not c.enforced), len(configs)) - 1


@dataclass
class Bench:
    """A finished run: the rungs, their results, and the corner sweep."""

    configs: list[Config]
    results: list[Result]
    measured: float
    sessions: int
    corners: list[tuple[tuple[float, float, int], float]]   # (inputs, multiple)
    # Which guard this ladder describes. It was not recorded, and that is the
    # gap somebody found by reading the report next to the install command:
    # `adder auto on` writes `guard_enforce=certain`, which *refuses*
    # duplicates, and every number here was being read as if it described the
    # advisory guard -- because on a machine that had not activated anything,
    # it did. The level is an input to the ladder, so it belongs in the output.
    level: str = "off"
    # The last enforced rung with `auto on --sonnet-subagents` as well, at each
    # of `P_FAILS`. Beside the ladder and in neither headline: it is opt-in and
    # trades capability, and nothing here can say how much work it spoils.
    sonnet: list[tuple[float, Result]] = field(default_factory=list)
    # The last enforced rung with `auto on --compact-sooner`, then with both
    # options, at each of `P_FAILS`. Also apart: a compaction can drop something.
    sooner: Result | None = None
    both: list[tuple[float, Result]] = field(default_factory=list)
    # With `--pause-cold`, if every pause ends in a fresh session, at each of
    # `HANDOFFS`; then with all three options, at the larger handoff. In neither
    # headline: the hook can only ask.
    cold: list[tuple[int, Result]] = field(default_factory=list)
    every: list[tuple[float, Result]] = field(default_factory=list)
    # The last enforced rung, then every option, with `--haiku-subagents` in place of
    # Sonnet, at each of `HAIKU_FAILS`.
    haiku: list[tuple[float, Result]] = field(default_factory=list)
    haiku_every: list[tuple[float, Result]] = field(default_factory=list)
    # On top of every option, one at a time: what only the person can choose. The
    # report stopped at what `auto on` sets, so nothing said what the next saving was.
    yours: list[tuple[str, Result]] = field(default_factory=list)
    # The turns replayed exactly as recorded, which is what `measured` can be
    # checked against. The ladder starts from `as_today` instead: older versions
    # of Claude Code let contexts run to 967K, and that saving is not adder's.
    as_run: float = 0.0

    @property
    def installs_level(self) -> str:
        """What `adder auto on` would set, as against what is set now."""
        return "certain"

    @property
    def baseline(self) -> float:
        return self.results[0].total if self.results else 0.0

    def multiple(self, i: int) -> float:
        r = self.results[i]
        return self.baseline / r.total if r.total else float("inf")

    @property
    def installed(self) -> float:
        """Multiple from the last rung nothing has to be obeyed to reach.

        The *first* unenforced rung stops the count, not the last enforced one.
        Rungs are cumulative, so an unenforced row with an enforced row above
        it puts the unenforced saving into a number whose whole claim is that
        nothing has to be obeyed to get it. The ladder happens to be ordered so
        that cannot arise today; it took one inserted row to make it possible.
        """
        return self.multiple(_last_enforced(self.configs))

    @property
    def followed(self) -> float:
        return self.multiple(len(self.results) - 1)

    @property
    def worst_corner(self) -> float:
        return min((m for _inputs, m in self.corners), default=self.followed)

    @property
    def residual(self) -> float:
        """How far the replay drifts from the measured bill. Nothing below a
        large residual is worth reading, so the caller has to be able to see it."""
        return (self.as_run - self.measured) / self.measured if self.measured else 0.0


def corner_sweep(prepared, regime: Regime, baseline: float, *,
                 output_share: float = DEFAULT_OUTPUT_SHARE,
                 on: date | None = None) -> list[tuple[tuple[float, float, int], float]]:
    """Re-price the headline regime at every corner of the three modelled inputs."""
    out = []
    for sr, pf, ho in product(SUMMARY_RATIOS, P_FAILS, HANDOFFS):
        res = replay(prepared, replace(regime, summary_ratio=sr, p_fail=pf,
                                       handoff_tokens=ho),
                     output_share=output_share, on=on)
        out.append(((sr, pf, ho), baseline / res.total if res.total else float("inf")))
    return out


def run(sessions, *, min_cost: float = 0.25, handoff_tokens: int = DEFAULT_HANDOFF,
        min_tokens: int | None = None, on: date | None = None,
        enforcing: bool | None = None, corners: bool = True,
        dups: dict[tuple[str, int], int] | None = None,
        refuses_duplicates: bool | None = None) -> Bench:
    """Price every rung of the ladder against the recorded turns.

    `corners=False` skips the eight-point sweep of the modelled inputs. The
    sweep is most of the work here -- eight more full replays on top of the
    ladder's five -- and a caller that only wants the enforced multiple, like
    the claim in `validate`, should not pay for a range it does not print.
    """
    from adder.measure.spend.debt import output_share_of_growth

    share = output_share_of_growth(sessions)
    recorded = prepare(sessions, on, dups)
    prepared = as_today(recorded, sessions)
    configs = ladder(sessions, min_cost=min_cost, handoff_tokens=handoff_tokens,
                     min_tokens=min_tokens, on=on, enforcing=enforcing,
                     refuses_duplicates=refuses_duplicates,
                     duplicates=bool(dups))
    results = [replay(prepared, c.regime, output_share=share, on=on) for c in configs]
    measured = sum(s.cost_on(on) for s in sessions.values())
    base = results[0].total
    swept = corner_sweep(prepared, configs[-1].regime, base,
                         output_share=share, on=on) if corners and len(configs) > 1 else []
    enforced = configs[_last_enforced(configs)].regime
    small = replace(enforced, compact_at=WINDOW - AUTO_COMPACT_MARGIN)
    sooner = replay(prepared, small, output_share=share, on=on) if corners else None
    paused = replace(enforced, restart_cold=COLD_MIN_TOKENS)
    cold = [(ho, replay(prepared, replace(paused, handoff_tokens=ho), output_share=share, on=on))
            for ho in HANDOFFS] if corners else []
    sonnet, both, every, haiku, haiku_every = [], [], [], [], []
    if corners and any(t.agent_default for s in sessions.values() for t in s.turns):
        def moved(r: Regime, tier: str, fails: tuple[float, ...]) -> list[tuple[float, Result]]:
            return [(pf, replay(prepared, replace(
                r, p_fail=pf, subagent_model=CURRENT[tier], subagent_default_only=True),
                output_share=share, on=on)) for pf in fails]

        asked = replace(small, restart_cold=COLD_MIN_TOKENS, handoff_tokens=max(HANDOFFS))
        sonnet, both, every = (moved(r, "sonnet", P_FAILS) for r in (enforced, small, asked))
        haiku, haiku_every = (moved(r, "haiku", HAIKU_FAILS) for r in (enforced, asked))
    yours = []
    if corners:
        top = every[0][1].regime if every else replace(
            small, restart_cold=COLD_MIN_TOKENS, handoff_tokens=max(HANDOFFS))
        lean = replace(top, effort="medium", prefix_tokens=LEAN_PREFIX, split_turns=OFTEN,
                       session_model=CURRENT["sonnet"])
        yours = [(what, replay(prepared, r, output_share=share, on=on)) for what, r in (
            ("effort at medium, where it ran higher", replace(top, effort="medium")),
            (f"tools, skills and instructions cut to {LEAN_PREFIX // 1000}K tokens",
             replace(top, prefix_tokens=LEAN_PREFIX)),
            (f"a fresh session every {OFTEN} turns", replace(top, split_turns=OFTEN)),
            (f"every main session on Sonnet, {top.session_rework:.0%} of it redone",
             replace(top, session_model=CURRENT["sonnet"])),
            ("all four together", lean),
            *([(f"all four, and subagents on Haiku, {P_FAILS[1]:.0%} redone", replace(
                lean, subagent_model=CURRENT["haiku"], p_fail=P_FAILS[1]))] if every else []))]
    return Bench(configs, results, measured, len(sessions), swept, level=_enforce_level(),
                 sonnet=sonnet, sooner=sooner, both=both, cold=cold, every=every, yours=yours,
                 haiku=haiku, haiku_every=haiku_every,
                 as_run=replay(recorded, Regime(), on=on).total)


def _print_ladder(b: Bench) -> None:
    """What was measured, and the ladder of configurations priced against it."""
    print(f"\n  Measured spend            ${b.measured:>10,.0f}   "
          f"{b.results[0].turns:,} turns, {b.sessions} sessions")
    print(f"  Replay of the same turns  ${b.as_run:>10,.0f}   "
          f"residual {b.residual:+.1%}")
    print(f"  On today's Claude Code    ${b.baseline:>10,.0f}   "
          f"{b.as_run / b.baseline if b.baseline else 1:.2f}x, and none of it is adder's")
    if abs(b.residual) > 0.25:
        print("  ! the replay does not reproduce the measured total closely enough;")
        print("    treat the multiples below as illustrative, not as a quote")
    print()
    print(f"  Priced against `guard_enforce={b.level}`" +
          ("" if b.level != "off" else
           "   <- not what `adder auto on` installs"))
    if b.level == "off":
        print(f"    `adder auto on` writes `{b.installs_level}`, which refuses the "
              "calls that admit")
        print("    nothing new instead of describing them. On this ladder that "
              "moves the")
        print("    duplicate row above the line and drops its uptake assumption "
              "entirely.")
    elif b.level == "shadow":
        print("    Shadow refuses nothing, so the duplicate row below is what "
              "`certain` would")
        print("    collect, not what this machine is currently collecting. "
              "`adder guard --shadow`")
        print("    is the measured version of the same question.")
    print()
    print("  Rows are cumulative. The levers are substitutes -- they attack the same")
    print("  pool of re-read context -- so adding them up separately double-counts it.\n")
    print(f"  {'configuration':<58}{'total':>10}{'vs no adder':>13}")
    print("  " + "-" * 81)
    for i, (cfg, res) in enumerate(zip(b.configs, b.results, strict=True)):
        mark = " " if cfg.enforced else "*"
        print(f" {mark}{cfg.label:<58}${res.total:>9,.0f}{b.multiple(i):>12.2f}x")
        for line in textwrap.wrap(cfg.note, 74):
            print(f"      {line}")
    print()


def _print_options(b: Bench) -> None:
    """What each option of `adder auto on` adds to an install."""
    print(f"  Installed and nothing else changed:  {b.installed:>5.2f}x")
    print("    Everything above the * line happens without you doing anything: the")
    print("    PreToolUse guard prices a read before it lands, and the tier files")
    print("    decide what the delegated step runs on.")
    if not _enforcing():
        print("    The guard is advisory here, so this rests on the advice being")
        print("    taken. `adder auto on --full` makes it refuse instead, which")
        print("    moves the threshold row above the line.")
    if b.sonnet:
        print(f"  Installed with --sonnet-subagents:   "
              f"{b.baseline / b.sonnet[0][1].total:>5.2f}x")
        print("    Subagents that named no model, moved to Sonnet, with "
              + " and ".join(f"{pf:.0%} redone ({b.baseline / r.total:.2f}x)"
                             for pf, r in b.sonnet) + ".")
        print("    MODELLED: how much Sonnet gets wrong is not in a transcript.")
    if b.sooner:
        print(f"  Installed with --compact-sooner:     "
              f"{b.baseline / b.sooner.total:>5.2f}x")
        print(f"    Contexts compacted near {(WINDOW - AUTO_COMPACT_MARGIN) // 1000}K tokens, "
              f"{b.sooner.compactions:,} times instead of")
        print(f"    {b.results[_last_enforced(b.configs)].compactions:,}. MODELLED: what a "
              "compaction drops and the agent then misses is not")
        print("    priced beyond the reading back in that was measured after one.")
    if b.both:
        print(f"  Installed with both:                 "
              f"{b.baseline / b.both[0][1].total:>5.2f}x")
        print("    With " + " and ".join(f"{pf:.0%} redone ({b.baseline / r.total:.2f}x)"
                                         for pf, r in b.both) + ".")
    if b.cold:
        print(f"  Installed with --pause-cold:         "
              f"{b.baseline / b.cold[0][1].total:>5.2f}x")
        print(f"    If you start fresh at each of the {b.cold[0][1].restarts:,} pauses: a "
              f"conversation over {COLD_MIN_TOKENS // 1000}K")
        print("    tokens, idle for an hour, its cache gone. With "
              + " and ".join(f"{ho:,} tokens carried over ({b.baseline / r.total:.2f}x)"
                             for ho, r in b.cold) + ".")
    if b.every:
        print(f"  Installed with all three:            "
              f"{b.baseline / b.every[0][1].total:>5.2f}x")
        print("    With " + " and ".join(f"{pf:.0%} redone ({b.baseline / r.total:.2f}x)"
                                         for pf, r in b.every)
              + f", and {max(HANDOFFS):,} tokens carried over.")
    if b.haiku:
        print(f"  Installed with --haiku-subagents:    "
              f"{b.baseline / b.haiku[0][1].total:>5.2f}x")
        for what, rows in (("In place of Sonnet", b.haiku),
                           ("With the other two options", b.haiku_every)):
            print(f"    {what}: " + ", ".join(
                f"{b.baseline / r.total:.2f}x with {pf:.0%} redone" for pf, r in rows) + ".")
        print("    MODELLED, and the bigger guess: work Haiku got wrong is only redone if")
        print("    somebody notices. Nothing here checks it.")


def _print_yours(b: Bench) -> None:
    """What no option can do for the person at the keyboard."""
    if b.yours:
        print("  With every option on" + (", subagents on Sonnet" if b.every else "")
              + ", what is left")
        print("  is yours to choose. Each alone, then all:")
        for what, r in b.yours:
            print(f"    {what:<57}{b.baseline / r.total:>5.2f}x")
        # code.claude.com/docs/en/model-config, read 2026-12-26: medium is the default for
        # Opus and Sonnet 5.5 and later, Haiku 5.5 and Fable 5.2.
        print("    `/effort medium` saves that level for the model you are on. It is already the")
        print("    default on current ones, so look where you chose a higher one.")
        print("    MODELLED: the work a cheaper model or lower effort gets wrong is assumed, as")
        print(f"    is {max(HANDOFFS):,} tokens carried into each fresh session"
              + (f" and {P_FAILS[0]:.0%} of subagents' work redone." if b.every else "."))
    if any(not c.enforced for c in b.configs):
        print(f"  Following what the reports say:      {b.followed:>5.2f}x")
        print("    The * row is the restart cadence. No hook can restart a session,")
        print("    so the gap between the two numbers is the part that is on you.")
    print()
    print("  The duplicate row is a fraction of what `adder savings` prices the "
          "same")
    print("  lever at: that one counts every repeated line, this one only results "
          "that")
    print("  brought nothing new, which are the ones a refusal can prevent. The "
          "guard's")
    print("  own limits, which `adder savings` lists, take it lower still.")


def _print_corners(b: Bench) -> None:
    """How far the figures that nothing measures can move the answer."""
    if not b.corners:
        return
    print()
    print("  The * row rests on three numbers no transcript can settle. Swept:")
    print(f"  {'summary':>9}{'p_fail':>9}{'handoff':>10}{'vs no adder':>14}")
    for (sr, pf, ho), mult in b.corners:
        print(f"  {sr:>9.0%}{pf:>9.0%}{ho:>10,}{mult:>13.2f}x")
    print(f"\n  Nominal {b.followed:.2f}x, worst corner {b.worst_corner:.2f}x. "
          "Read the rows for which of the")
    print("  three moves it: a larger handoff makes every restart dearer, a larger")
    print("  summary returns more of each delegated read to the context, and a higher")
    print("  p_fail pays for more of them twice.")


def report(root: Path | str = DEFAULT_ROOT, *, min_cost: float = 0.25,
           handoff_tokens: int = DEFAULT_HANDOFF, min_tokens: int | None = None,
           on: date | None = None) -> int:
    sessions = load_named(root, use_cache=True)
    if not sessions:
        print(f"\n  No transcripts found under {root}\n")
        return 1
    b = run(sessions, min_cost=min_cost, handoff_tokens=handoff_tokens,
            min_tokens=min_tokens, on=on, dups=duplicate_admissions(root))
    if not b.measured:
        from adder.core.trace import unread_count
        from adder.util.render import nothing_found
        n_files, example = unread_count(root)
        print("\n" + nothing_found("priced turns", str(root),
                                   unread=n_files, example=example) + "\n")
        return 1

    _print_ladder(b)
    _print_options(b)
    _print_yours(b)
    _print_corners(b)
    print()
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    from adder.core import settings
    from adder.core.filters import Window
    from adder.core.filters import add_arguments as add_window

    ap = argparse.ArgumentParser(
        prog="adder bench",
        description="Benchmark this workload with and without adder, on the same turns.")
    add_window(ap)
    ap.add_argument("--guard-cost", type=float, default=None, metavar="USD",
                    help="read-guard trigger (default: the configured guard_min_cost)")
    ap.add_argument("--handoff", type=int, default=None, metavar="TOK",
                    help=f"tokens a restarted session is told (default: {DEFAULT_HANDOFF:,})")
    ap.add_argument("--json", action="store_true", help="machine-readable")
    a = ap.parse_args(argv)
    # `root_of`: the argument if one was given, else the `root`
    # setting. Resolved here so two commands cannot disagree
    # about which transcript directory `adder config` names.
    a.root = str(_root_of(a))

    min_cost = a.guard_cost if a.guard_cost is not None else float(settings.get("guard_min_cost"))
    handoff = a.handoff if a.handoff is not None else int(settings.get("handoff_tokens"))
    # The guard's own floor is a setting too. Pinning it to the shipped default
    # made this report describe a guard the reader may not be running.
    try:
        min_floor = int(settings.get("guard_min_tokens"))
    except (KeyError, OSError, ValueError):
        min_floor = GUARD_MIN_TOKENS

    window = Window.from_args(a)
    if not window.active and not a.json:
        return report(a.root, min_cost=min_cost, handoff_tokens=handoff,
                      min_tokens=min_floor)

    sessions = load_named(a.root, use_cache=bool(settings.get("cache")),
                          window=window if window.active else None)
    if window.active:
        sessions = window.apply(sessions)
    if not sessions:
        print(f"\n  No transcripts found under {a.root}\n")
        return 1
    # The same measured duplicate set the unwindowed report replays against.
    # Without it `--json` and a windowed run described a ladder with one rung
    # fewer than the table printed for the same data.
    b = run(sessions, min_cost=min_cost, handoff_tokens=handoff,
            min_tokens=min_floor,
            dups=duplicate_admissions(a.root, window=window if window.active else None))
    if not b.measured:
        # Every multiple is a division by a bill, and there is none.
        print(json.dumps({"sessions": b.sessions, "measured": 0.0}, indent=2) if a.json
              else f"\n  Nothing in that window cost anything, under {a.root}\n")
        return 1
    if not a.json:
        # A windowed run re-prices the same ladder; print it the same way.
        for i, (cfg, res) in enumerate(zip(b.configs, b.results, strict=True)):
            print(f"  {cfg.label:<58}${res.total:>9,.0f}{b.multiple(i):>12.2f}x")
        return 0
    print(json.dumps({
        "level": b.level,
        "installs_level": b.installs_level,
        "measured": round(b.measured, 2),
        "as_run": round(b.as_run, 2),
        "baseline": round(b.baseline, 2),
        "residual": round(b.residual, 4),
        "sessions": b.sessions,
        "turns": b.results[0].turns,
        "installed": round(b.installed, 3),
        "followed": round(b.followed, 3),
        "worst_corner": round(b.worst_corner, 3),
        "rungs": [
            {"label": c.label, "enforced": c.enforced,
             "total": round(r.total, 2), "multiple": round(b.multiple(i), 3),
             "delegated_share": round(r.delegated_share, 4)}
            for i, (c, r) in enumerate(zip(b.configs, b.results, strict=True))
        ],
        "sonnet_subagents": [{"p_fail": pf, "multiple": round(b.baseline / r.total, 3)}
                             for pf, r in b.sonnet],
        "compact_sooner": round(b.baseline / b.sooner.total, 3) if b.sooner else None,
        "both": [{"p_fail": pf, "multiple": round(b.baseline / r.total, 3)}
                 for pf, r in b.both],
        "pause_cold": [{"handoff": ho, "restarts": r.restarts,
                        "multiple": round(b.baseline / r.total, 3)} for ho, r in b.cold],
        "all_options": [{"p_fail": pf, "multiple": round(b.baseline / r.total, 3)}
                        for pf, r in b.every],
        "haiku_subagents": [{"p_fail": pf, "multiple": round(b.baseline / r.total, 3)}
                            for pf, r in b.haiku],
        "all_options_haiku": [{"p_fail": pf, "multiple": round(b.baseline / r.total, 3)}
                              for pf, r in b.haiku_every],
        "yours": [{"choice": what, "multiple": round(b.baseline / r.total, 3)}
                  for what, r in b.yours],
        "corners": [
            {"summary_ratio": sr, "p_fail": pf, "handoff": ho, "multiple": round(m, 3)}
            for (sr, pf, ho), m in b.corners
        ],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
