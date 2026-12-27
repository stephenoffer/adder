"""One command, run once, that says what to do next — ranked by dollars.

The tool has twenty-odd reports. That is the right number of reports and the
wrong number of things to run on a Monday morning. Someone who has just been
handed a bill does not know whether their problem is cache rebuilds, tool
output, session length, or model choice, and the honest answer is that it is
usually one of those four and never all of them.

So this runs the checks, prices each finding, and sorts by the price. Nothing
here computes anything new: every check delegates to the module that owns that
measurement, which is what keeps `doctor` from becoming a second, disagreeing
implementation of the cost model.

Ranking rule
------------
Findings are ordered by **dollars at stake**, not by severity or by how alarming
they sound. A 12% cache hit rate on a $30 workload is worth less attention than
a mild delegation gap on a $6,000 one, and a report that shouts about the first
teaches people to stop reading it.

Exit code
---------
`0` when nothing failed, `1` under `--strict` when any check did. The intended
use is a pre-push hook or a scheduled job, so the code has to mean something
stable: a check *fails* only when it is both actionable and above its dollar
floor. A finding worth eleven cents is reported and does not fail the run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

# A finding below this is noise on any workload: reporting it wastes the
# reader's attention, and failing a build over it wastes their afternoon.
MIN_MATERIAL = 1.0

# Share of total spend at which a finding is material regardless of its
# absolute size. A $2 problem on a $10 workload is 20% and worth naming.
MATERIAL_SHARE = 0.02


@dataclass
class Check:
    name: str
    ok: bool
    headline: str
    action: str = ""
    dollars: float = 0.0          # at stake, not promised
    detail: list[str] = field(default_factory=list)
    skipped: bool = False

    @property
    def status(self) -> str:
        if self.skipped:
            return "SKIP"
        return "OK" if self.ok else "FIX"


def _material(dollars: float, total: float) -> bool:
    return dollars >= MIN_MATERIAL or (total > 0 and dollars / total >= MATERIAL_SHARE)


def check_spend(sessions, total: float) -> Check:
    from adder.util.render import money
    from adder.util.stats import gini

    costs = [s.cost for s in sessions.values()]
    g = gini(costs)
    turns = sum(s.n_turns for s in sessions.values())
    per_turn = total / turns if turns else 0.0
    return Check(
        "spend", True,
        f"{len(sessions):,} sessions · {turns:,} turns · {money(total)} "
        f"({money(per_turn)}/turn)",
        detail=[f"concentration {g:.2f} — "
                + ("a few sessions hold most of the bill; fix those, not the average"
                   if g > 0.5 else "spend is spread evenly across sessions")],
    )


def check_cache(sessions, total: float) -> Check:
    from adder.measure.window.cache import analyse
    from adder.util.render import money

    rep = analyse(sessions)
    waste, recoverable = rep.waste, rep.recoverable
    ok = not _material(recoverable, total)
    causes = ", ".join(f"{c} {money(v)}" for c, (n, v) in list(rep.by_cause().items())[:3]
                       if v > 0)
    return Check(
        "cache", ok,
        f"hit rate {rep.hit_rate:.0%} · {money(waste)} spent rebuilding prefixes",
        action="`adder cache` — " + ("set a 1h TTL, and " if rep.hour_net > 0 else "")
               + "stop switching model mid-session",
        dollars=recoverable,
        detail=[f"{money(recoverable)} of that is recoverable", causes] if causes else [],
    )


def check_tools(root, sessions, total: float, *, window=None, rep=None) -> Check:
    from adder.measure.window.tools import LEVERS, billed_output, carried_cost, scan
    from adder.util.render import money, tokens

    rep = rep or scan(root, window=window, sessions=sessions)
    if not rep.calls:
        return Check("tools", True, "no tool calls on record", skipped=True)
    costs = carried_cost(rep, sessions)
    worst = max(rep.by_tool.values(), key=lambda t: costs.get(t.name, 0.0))
    # Assistant output belongs in the denominator, as it does in `carried_cost`
    # and `adder tools`. Without it the headline said "Bash is 78% of context
    # growth" next to a dollar figure that implied about 20%, and the 40% gate
    # below fired on the inflated share.
    share = rep.share_of_growth(worst, billed_output(sessions))
    at_stake = costs.get(worst.name, 0.0)
    return Check(
        "tools", share < 0.40 or not _material(at_stake, total),
        f"{worst.name} is {share:.0%} of context growth, carrying "
        f"{money(at_stake)}",
        action=f"`adder tools` — {LEVERS.get(worst.name, 'bound the output at the call site')}",
        dollars=at_stake,
        detail=[(f"largest single result {tokens(worst.biggest)}; "
                 f"p90 {tokens(worst.p90_result())}")],
    )


def check_memory(sessions, total: float, *, repo=None) -> Check:
    """The always-loaded prefix: what it costs, and what of it is waste.

    Delegates to `memory` rather than re-deriving anything. The dollars at
    stake are only the *recoverable* part -- duplicated lines and over-long
    descriptions -- because the rest of `CLAUDE.md` is doing a job, and a check
    that puts a repository's whole instruction file on the board as "at stake"
    is a check that gets ignored.
    """
    from adder.measure.window.memory import analyse
    from adder.util.render import money, tokens

    rep = analyse(sessions, repo)
    at_stake = rep.pricing.window_cost(rep.recoverable_tokens)
    detail = [f"{f.kind}: {f.detail}" for f in rep.findings[:3]]
    if rep.floor_tokens:
        detail.append(
            f"{rep.controllable_share:.0%} of the opening context is yours to edit; "
            f"the rest is system prompt and tool schemas")
    return Check(
        "memory", not _material(at_stake, total),
        f"{tokens(rep.resident)} resident in every prefix · "
        f"{money(rep.pricing.per_1k())} per 1,000 tokens per session",
        action="`adder memory` — delete what is duplicated, shorten what is stale",
        dollars=at_stake,
        detail=detail,
    )


def check_reread(root, sessions, total: float, *, window=None, rep=None) -> Check:
    """Content admitted to the context that was already in it."""
    from adder.measure.window.reread import (
        _carry,
        _session_shape,
        recoverable,
        scan,
    )
    from adder.util.render import clip_path, money

    rep = rep or scan(root, window=window)
    if not rep.admissions:
        return Check("reread", True, "no tool results on record", skipped=True)
    carry, shape = _carry(sessions), _session_shape(sessions)
    repeats = rep.with_repeats()
    files = rep.with_path_repeats()
    if rep.unpriced_shell():
        # Not `ok`, and not a dollar figure. This corpus reads through the
        # shell in a shape the parser cannot name, so the lever is unmeasured
        # rather than clear -- and "0 identities · $0.00" is the sentence that
        # gets believed, which on one corpus was $13 of $53 of Bash carry
        # reported as nothing.
        return Check(
            "reread", True,
            f"not measurable here — {rep.shell_results:,} shell results, none "
            "naming a file this parser could follow",
            action="`adder reread` — the lever is real; this corpus is what "
                   "cannot be read, so treat the $0.00 as unknown",
            dollars=0.0, skipped=True,
        )
    waste, n = recoverable(rep, shape, carry)
    worst = max(files, key=lambda p: p.unchanged_tokens, default=None)
    detail = []
    if worst:
        detail.append(f"worst file: {clip_path(worst.path, 60)} "
                      f"({worst.calls} reads via {'+'.join(worst.tools)})")
    top_ident = max(repeats, key=lambda r: r.redundant_tokens, default=None)
    if top_ident:
        detail.append(f"worst identity: {clip_path(top_ident.ident, 70)} "
                      f"({top_ident.calls} calls)")
    return Check(
        "reread", not _material(waste, total),
        f"{n} results the context already held · {money(waste)} spent "
        f"re-reading them · {len(repeats)} repeated by call, {len(files)} by file",
        action="`adder reread` — the second copy of a file buys nothing; the "
               "first one never left",
        dollars=waste,
        detail=detail,
    )


def check_compact(sessions, total: float) -> Check:
    """Sessions that carried a full context past the point of compacting it."""
    from adder.measure.window.compact import (
        analyse,
        breakeven_remaining,
        breakeven_sentence,
    )
    from adder.util.render import money

    rep = analyse(sessions)
    missed = rep.missed_total()
    need = breakeven_remaining(read_mult=rep.read_mult, kept=rep.mean_kept(),
                               model=rep.model)
    return Check(
        "compact", not _material(missed, total),
        f"{rep.n} compactions on record · {len(rep.misses)} sessions carried a "
        f"near-full context and never compacted ({money(missed)})",
        action=f"`adder compact` — {breakeven_sentence(need, rep.mean_kept())}",
        dollars=missed,
        detail=[f"median compaction kept {rep.mean_kept():.0%} of the context"],
    )


def check_delegation(sessions, total: float) -> Check:
    from adder.measure.session.horizon import Horizon
    from adder.measure.spend.agents import analyse
    from adder.pricing.prices import CURRENT
    from adder.util.render import money

    rep = analyse(sessions, horizon=Horizon.from_sessions(sessions))
    at_stake = sum(m.saving for m in rep.missed if m.saving > 0)
    # No lower than Sonnet: a stake that assumes Haiku could do everything is
    # a number nobody should act on. `adder agents` shows both.
    down, _ = rep.downgradable(floor=CURRENT["sonnet"])
    return Check(
        "delegation", not _material(at_stake + down, total),
        f"{rep.n_runs:,} subagent runs, {rep.share:.1%} of spend · "
        f"{len(rep.missed):,} large reads went inline",
        action="`adder agents` — delegate reads over 20K tokens; a subagent has no "
               "warm cache to lose — and set `model:` on the types it lists",
        dollars=at_stake + down,
        detail=([(f"up to {money(down)} by running subagents on "
                  f"{CURRENT['sonnet']} where they fit")] if down > 0.01 else []),
    )


def check_anomalies(sessions, total: float) -> Check:
    from adder.measure.spend.anomaly import scan
    from adder.util.render import money

    rep = scan(sessions)
    if not rep.turns:
        return Check("anomalies", True, "no turn is far above the median")
    top_cause = next(iter(rep.by_cause()))
    return Check(
        "anomalies", not _material(rep.excess, total),
        f"{len(rep.turns):,} unusual turns, {money(rep.excess)} above the median turn",
        action=f"`adder anomaly` — the dominant cause is {top_cause}",
        # No dollars: `Report.excess` is what was unusual, not what could have
        # been saved. Ranked as a stake it headed the list at $1,191, most of
        # it prefix rebuilds of which `cache` finds $31 recoverable.
        detail=[f"{cause}: {n} turns, {money(c)}"
                for cause, (n, c) in list(rep.by_cause().items())[:3]],
    )


def check_quality(root, sessions, total: float, *, window=None, q=None) -> Check:
    """The half of the thesis a cost report cannot see.

    Every lever in this repo trades tokens for something, and a degraded agent
    often looks *cheaper* per turn while taking more turns to finish. So a
    health check that only looked at money would be recommending exactly the
    changes it cannot evaluate.

    Only the tool error rate is gated, because it is the one proxy with a
    defensible absolute threshold: a failed call still costs a full turn, and
    its error text still enters the context and is re-read for the rest of the
    session. The others are reported without a verdict -- they only mean
    something compared against themselves before and after a change, which is
    what `adder quality --since DATE` is for.
    """
    from adder.measure.session.quality import scan

    q = q or scan(root, window=window)
    if not q.tool_calls:
        return Check("quality", True, "no tool calls to judge", skipped=True)

    turns = sum(s.n_turns for s in sessions.values())
    per_turn = total / turns if turns else 0.0
    # A failed call still bought a turn. This prices the turns, not the fix.
    wasted = q.tool_errors * per_turn

    detail = [
        (f"correction rate {q.correction_rate:.1%} · "
         f"turns per prompt {q.turns_per_prompt:.1f} · "
         f"rework {q.rework_ratio:.2f} edits per file"),
    ]
    if q.api_errors:
        detail.append(f"{q.api_errors:,} client-side API failures "
                      f"({q.api_error_rate:.2%} of turns)")
    detail.append("these only mean something before/after a change: "
                  "`adder quality --since DATE`")

    ok = q.tool_error_rate <= 0.10 or q.tool_calls < 50
    return Check(
        "quality", ok,
        f"tool error rate {q.tool_error_rate:.1%} "
        f"({q.tool_errors:,} of {q.tool_calls:,} calls)",
        action="`adder tools` names which tool is failing — a failed call costs "
               "a whole turn and leaves its error in the context",
        dollars=wasted if not ok else 0.0,
        detail=detail,
    )


# How much recorded history the machine-fitted parts of this tool need before
# they are describing this workload rather than the author's. Not a
# statistical threshold -- it is the point below which a week's work is one
# project and a fitted number is a fact about that project.
MIN_HISTORY_DAYS = 14
# How far a local p90 may be from the shipped prior before the prior is a
# fiction on this machine. Two-fold either way, the same band `adder guard`
# already draws its `Nx out` verdict at.
PRIOR_BAND = 2.0
# Where to ask whether the horizon is fitted. Turn 50 rather than turn 0,
# because a corpus of very short sessions answers turn 0 from real data and
# then falls back to the prior everywhere a cost actually accumulates.
HORIZON_PROBE_TURN = 50


def _unread(what: str, exc: Exception) -> str:
    """Passed over in silence, a check that crashed said the number was your own."""
    return f"{what}, which could not be checked ({type(exc).__name__}: {exc})"


def check_history(root, sessions) -> Check:
    """How much of what this tool tells you is fitted to you, and how much is shipped.

    Every number here that adapts -- the size model behind the guard, `p_fail`
    behind every escalation gate, the uptake term behind every advisory dollar,
    the trend `savings` reads as a trend -- needs weeks of transcripts to mean
    anything. On a fresh machine each of them silently falls back to a prior
    measured on one workload, and the report reads identically either way.
    That is the same failure this project calls its worst everywhere else: a
    confident number with nothing behind it.

    So this check says the quiet part. It does not fail the build for being new
    -- being new is not a defect -- but it names which features are currently
    describing somebody else's machine.
    """
    from adder.core.filters import span
    from adder.core.shapes import load_model
    from adder.decide.guard import Settings
    from adder.decide.guard import uptake as guard_uptake

    lo, hi = span(sessions)
    days = (hi - lo).days if (lo and hi) else 0
    shipped: list[str] = []

    sizes = load_model()
    if not sizes.calls:
        shipped.append("the guard's result-size model (`adder guard --learn`)")
    try:
        u = guard_uptake(root)
    except Exception as exc:
        u = None
        shipped.append(_unread("the guard's uptake", exc))
    cfg = Settings.resolve()
    if u is not None and not u.measured and not cfg.shadowing:
        shipped.append(f"the {cfg.advice_taken:.0%} uptake every advisory dollar "
                       "is multiplied by (`adder auto on --shadow` measures it)")
    try:
        from adder.decide.track.outcomes import load as load_outcomes

        if len(load_outcomes()) < 12:
            shipped.append("`p_fail`, behind every escalation gate "
                           "(`adder outcomes import --write`)")
    except Exception as exc:
        shipped.append(_unread("`p_fail`", exc))

    # The horizon was the one prior this check never named, and it is the one
    # that matters most: remaining-turns multiplies every carry dollar, every
    # delegation verdict and the `adder live` projection. A machine with a few
    # short sessions gets the shipped flat constant and a report that reads
    # exactly like a fitted one.
    try:
        from adder.measure.session.horizon import Horizon

        h = Horizon.from_sessions(sessions)
        if h.basis(HORIZON_PROBE_TURN) != "measured":
            through = h.measured_through()
            where = (f"past turn {through:,}" if through
                     else "at every turn index")
            shipped.append(
                f"the remaining-turns horizon {where} — it multiplies every "
                "carry dollar here, and only elapsed sessions fit it "
                "(`adder horizon`)")
    except Exception as exc:
        shipped.append(_unread("the remaining-turns horizon", exc))

    if days >= MIN_HISTORY_DAYS and not shipped:
        return Check("history", True,
                     f"{days} days of transcripts; every fitted number is your own")
    if not shipped:
        return Check("history", True,
                     f"{days} days of transcripts — thin, but everything fitted "
                     "here is fitted to it", skipped=True)
    return Check(
        "history", False,
        f"{days} day{'s' if days != 1 else ''} of transcripts; "
        f"{len(shipped)} number{'s' if len(shipped) > 1 else ''} here "
        "come from the shipped prior, or could not be checked",
        action="`adder guard --learn` and `adder outcomes import --write` fit "
               "what can be fitted today; the rest needs elapsed time",
        detail=shipped,
    )


def check_prior(root) -> Check:
    """Where the shipped prior is wrong about this machine, tool by tool.

    `adder guard` already prints this table, and printing it there was the
    right instinct in the wrong place: it is a finding, not a column. On the
    machine this was written for it showed `Agent` at 13.5x out -- a tool whose
    every prediction was off by more than an order of magnitude, in a report
    nobody opens unless they already suspect the guard.
    """
    from adder.core.shapes import PRIOR, load_model
    from adder.util.render import tokens

    sizes = load_model()
    if not sizes.calls:
        return Check("prior", True, "no local size model to compare against",
                     skipped=True)
    out = []
    for tool in sorted(sizes.tools):
        local = sizes.tools[tool]
        if local[2] < 3 or tool not in PRIOR:
            continue
        shipped, mine = PRIOR[tool][1], local[1]
        if not mine:
            continue
        ratio = shipped / mine
        if ratio > PRIOR_BAND or ratio < 1 / PRIOR_BAND:
            out.append(f"{tool}: prior {tokens(shipped)} p90, yours "
                       f"{tokens(mine)} over {local[2]:,} calls — {ratio:,.1f}x out")
    if not out:
        return Check("prior", True,
                     f"the shipped size prior is within {PRIOR_BAND:.0f}x of this "
                     "machine on every tool it covers")
    return Check(
        "prior", False,
        f"the shipped size prior is more than {PRIOR_BAND:.0f}x out on "
        f"{len(out)} tool{'s' if len(out) > 1 else ''}",
        action="`adder guard --learn` — until it runs, the guard is predicting "
               "these from one machine's workload, and it is not this one",
        detail=out,
    )


def check_horizon(sessions) -> Check:
    from adder.measure.session.horizon import Horizon

    h = Horizon.from_sessions(sessions)
    if len(h.lengths) < 5:
        return Check("horizon", True,
                     "not enough sessions to fit a remaining-turns estimate",
                     skipped=True)
    med, mean = h.remaining(100), h.mean_remaining(100)
    return Check(
        "horizon", True,
        f"at turn 100, ~{med:,} turns typically remain (mean {mean:,.0f})",
        detail=[("the mean is what prices carry cost; the median is what to tell "
                 "a person")],
    )


def check_prices(on: date | None = None) -> Check:
    """Intro rates expire. A threshold tuned under one is wrong the day it ends."""
    from adder.pricing.prices import expiring_soon

    soon = [f"{mid} reverts to ${base.inp}/${base.out} from "
            f"${intro.inp}/${intro.out} on {when}"
            for mid, when, intro, base in expiring_soon(30, on)]
    if not soon:
        return Check("prices", True, "no introductory rate expires in the next 30 days")
    return Check(
        "prices", False,
        f"{len(soon)} model price change{'s' if len(soon) > 1 else ''} within 30 days",
        action="re-run `adder plan` after the change; thresholds tuned against an "
               "intro rate move with it",
        detail=soon,
    )


def check_claude_table() -> Check:
    """Has Anthropic shipped or repriced something this version does not know?"""
    from adder.pricing.catalog import claude_drift

    drift = claude_drift()
    if not drift:
        return Check("claude-prices", True, "built-in Claude prices match the last refresh")
    return Check(
        "claude-prices", False,
        f"{len(drift)} Claude price{'s' if len(drift) > 1 else ''} in the last refresh "
        "differ from the ones built in, or are missing there",
        action="update adder; until then its built-in price is used where it has one",
        detail=drift,
    )


# Everything `trace` reads out of a usage record, and the billing modes it prices.
# `iterations` repeats the totals beside it.
_READ_FIELDS = frozenset({
    "input_tokens", "output_tokens", "cache_read_input_tokens",
    "cache_creation_input_tokens", "cache_creation.ephemeral_5m_input_tokens",
    "cache_creation.ephemeral_1h_input_tokens", "output_tokens_details.thinking_tokens"})
_KNOWN_MODES = {"speed": ("standard", "fast"), "service_tier": ("standard",),
                "inference_geo": ("global", "us", "not_available", "")}


def _unread_fields(usage: dict, prefix: str = "") -> set[str]:
    out = set()
    for k, v in usage.items():
        name = f"{prefix}{k}"
        if isinstance(v, dict):
            out |= _unread_fields(v, f"{name}.")
        elif isinstance(v, (int, float)) and v > 0 and "token" in k and (
                name not in _READ_FIELDS):
            out.add(name)
        elif not prefix and isinstance(v, str) and v not in _KNOWN_MODES.get(k, (v,)):
            out.add(f"{k}={v}")
    return out


def check_usage_fields(root: Path | str, *, files: int = 20) -> Check:
    """Is Claude Code writing token counts this version does not know about?

    A new bucket or billing mode does not break the reader. It is left out of
    the bill, and the total looks as sound as it did the day before. Only the
    newest transcripts are read: that is where a new field turns up.
    """
    from adder.core.trace import transcripts

    seen: dict[str, int] = {}
    n = 0
    dated = []
    for p in transcripts(root):
        try:
            dated.append((p.stat().st_mtime, str(p), p))
        except OSError:
            continue
    for *_, p in sorted(dated, reverse=True)[:files]:
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").split("\n")
        except OSError:
            continue
        for line in lines:
            if '"usage"' not in line or '"assistant"' not in line:
                continue
            try:
                usage = json.loads(line)["message"]["usage"]
            except (ValueError, KeyError, TypeError, RecursionError):
                continue
            if not isinstance(usage, dict):
                continue
            n += 1
            for name in _unread_fields(usage):
                seen[name] = seen.get(name, 0) + 1
    if not n:
        return Check("usage-fields", True, "no Claude Code usage records to check", skipped=True)
    if not seen:
        return Check("usage-fields", True, "every token count in recent transcripts is read")
    return Check(
        "usage-fields", False,
        "recent transcripts carry usage this version does not price, so totals may be off",
        action="update adder, or report the names below",
        detail=[f"{k} on {c:,} of {n:,} records"
                for k, c in sorted(seen.items(), key=lambda kv: (-kv[1], kv[0]))[:5]],
    )


def check_unpriced(unknown: dict[str, int] | None, sessions) -> Check:
    """Turns no report can see, because their model has no price here.

    Every other check divides by a total these are missing from. `trace` said
    so and this report did not, so a history three quarters on unlisted models
    came back with a clean bill.
    """
    from adder.pricing.prices import is_synthetic
    from adder.pricing.registry import how_to_price

    if unknown is None:
        return Check("unpriced", True, "unpriced turns were not counted", skipped=True)
    gone = {m: n for m, n in unknown.items() if not is_synthetic(m)}
    if not gone:
        return Check("unpriced", True, "every recorded turn has a price")
    n = sum(gone.values())
    of = n + sum(s.n_turns for s in sessions.values())
    worst = sorted(gone.items(), key=lambda kv: -kv[1])
    return Check(
        "unpriced", False,
        f"{n:,} of {of:,} turns ({n / of:.0%}) ran on a model with no price and are "
        "in none of these figures",
        action="; ".join(how_to_price([m for m, _ in worst])),
        detail=[f"{k:,} on {m}" for m, k in worst[:5]],
    )


def check_catalog() -> Check:
    from adder.pricing.catalog import load

    try:
        cat = load()
    except Exception:
        return Check("catalog", True, "catalog unavailable", skipped=True)
    age = cat.age_days()
    if age is None:
        return Check("catalog", True, f"{len(cat):,} models, age unknown", skipped=True)
    stale = cat.is_stale()
    return Check(
        "catalog", not stale,
        f"{len(cat):,} models, snapshot {age:.0f} days old",
        action="`adder models refresh` — the only networked command",
    )


def check_guard(root=None) -> Check:
    """Is the one mechanism that can prevent spend actually able to?

    Everything else in `doctor` reports on money already spent. This check is
    the only one about money that has not been spent yet, and it exists because
    the guard's failure mode is silence: an uninstalled hook, a size model that
    was never learned, and a correctly working guard all produce exactly the
    same experience.
    """
    from adder.core import harness as _harness
    from adder.core import settings as _settings
    from adder.core.shapes import load_model
    from adder.decide.guard import Settings, installed_in
    from adder.decide.guard import ledger as guard_ledger
    from adder.util.render import money

    cfg = Settings.resolve()
    sizes = load_model()
    h = _harness.get(_settings.get("harness"))
    if not h.supports_hooks:
        # Not a failure, and not an action. Telling a Codex user to run
        # `adder auto on` is telling them to install three hooks their runtime
        # will never call, and this check used to do exactly that because it
        # asked whether the hook was installed without ever asking whether
        # anything could run it.
        from adder.decide.hooks import dialect

        agent = h.name.split("-")[0]
        if agent in dialect.AGENTS:
            return Check(
                "guard", True, f"adder does not read {h.name}'s hook file",
                detail=[(f"`adder hook --print-config {agent}` prints a guard to paste "
                         "there; it refuses re-reads of a file already in context")],
                skipped=True)
        return Check(
            "guard", True,
            f"not available on {h.name} — it runs no pre-tool-call hook, so "
            "nothing here can prevent spend",
            detail=[("every report still works; `adder policy` still answers "
                     "placement. Enforcement needs a harness that can refuse a "
                     "tool call")],
            skipped=True)
    from adder.decide.auto import plugin_enabled

    plugin = plugin_enabled()
    declared = installed_in()
    if plugin and declared:
        # Claude Code merges plugin hooks with settings.json hooks and does not
        # deduplicate, so this is every hook running twice: twice the latency
        # on every tool call, twice the overhead, and a ledger that counts each
        # refusal twice and so overstates what the guard has been worth.
        return Check(
            "guard", False,
            "declared twice — by the adder plugin and in "
            + ", ".join(str(p) for p in declared) + ", so every hook runs twice",
            action="`adder auto on` — with the plugin enabled it removes the "
                   "settings.json copy and keeps your enforcement level",
        )
    if not declared and not plugin:
        # Reported as a failure, because it is the only finding in `doctor`
        # about money that has not been spent yet. Everything else here is a
        # post-mortem.
        return Check(
            "guard", False,
            "not installed — nothing is preventing spend, only measuring it",
            action="`adder auto on` — installs the hooks and says what it will "
                   "change first; the hook is the only component that runs "
                   "while a read is still cancellable",
        )
    if not cfg.enforcing:
        # A separate finding from "not installed", because the two have
        # different fixes and very different values. Installed-but-advisory is
        # the configuration whose entire saving is multiplied by a guess about
        # whether advice gets taken; measured over 34,144 recorded calls,
        # enforcing moves the net from $93 to $513 and the share resting on
        # that guess from 100% to 4%.
        return Check(
            "guard", False,
            "installed but advisory — every dollar it claims is multiplied by "
            f"an assumed {cfg.advice_taken:.0%} chance the advice is taken",
            action="`adder auto on --full` — lets it refuse the calls that "
                   "admit nothing new, so the saving stops being an assumption",
        )
    if not sizes.calls:
        return Check(
            "guard", False,
            "no size model — every prediction falls back to the shipped prior",
            action="`adder guard --learn` — derive result sizes from your own "
                   "transcripts; the shipped prior is one machine's workload",
        )

    led = guard_ledger(cfg.state_path)
    if not led["fires"]:
        return Check("guard", True,
                     f"size model current ({sizes.calls:,} calls, "
                     f"{len(sizes.shapes):,} shapes); nothing flagged yet",
                     skipped=True)

    net = led["saving"] * cfg.advice_taken - led["overhead"]
    if net < 0:
        return Check(
            "guard", False,
            f"the guard has cost {money(led['overhead'])} in advice and is worth "
            f"{money(led['saving'] * cfg.advice_taken)} at {cfg.advice_taken:.0%} uptake",
            action="`adder guard` — raise guard_min_cost, or lower "
                   "guard_max_fires, until it clears its own overhead",
            dollars=-net,
        )
    from adder.decide.guard import uptake as guard_uptake

    # The root this report was pointed at, not the default. Every other check
    # in `run()` reads the corpus it was given; this one silently measured
    # uptake against `~/.claude/projects`, so `adder doctor <a-corpus>` mixed
    # two different workloads into one report.
    u = guard_uptake(root)
    basis = (f"a measured {u.rate:.0%} uptake" if u.measured
             else f"{cfg.advice_taken:.0%} assumed uptake")
    prevented = float(led.get("prevented") or 0.0)
    detail = [f"solvent at {basis}; net {money(net + prevented)}", u.describe()]
    if prevented:
        # Reported first and separately: it is the only figure in this check
        # that no assumption is applied to.
        detail.insert(0, f"{money(prevented)} of it is calls that did not "
                         f"happen, which no uptake term applies to")
    return Check(
        "guard", True,
        f"{led['fires']:,} findings worth {money(led['saving'])} promised for "
        f"{money(led['overhead'])} of advice",
        detail=detail,
    )


def check_ledger() -> Check:
    from adder.decide.track.ledger import current
    from adder.util.render import money

    try:
        led = current()
    except Exception:
        return Check("ledger", True, "no ledger", skipped=True)
    if not led.entries:
        return Check("ledger", True,
                     "no recommendations booked yet — `adder policy --record`",
                     skipped=True)
    # The headline quotes the figure the verdict is judged on. It used to quote
    # `delivered`, which only a verified entry carries, so every ledger read
    # "$0.00 delivered" beside an OK computed from something else entirely.
    detail = [f"{money(led.delivered)} of it verified"] if led.verified else []
    if not led.gate_held:
        detail.append(f"{len(led.gate_violations)} accepted below their own overhead "
                      "— the gate let through advice it should have refused")
    return Check(
        "ledger", led.solvent and led.gate_held,
        f"{money(led.promised)} expected from advice taken, against "
        f"{money(led.spent)} spent on {len(led.entries):,} routing turns",
        action="`adder ledger` — the advice has not paid for the turns spent giving it",
        detail=detail,
    )


def check_evidence() -> Check:
    from adder.decide.track.outcomes import load

    try:
        rows = load()
    except Exception:
        return Check("evidence", True, "no outcome log", skipped=True)
    imported = sum(1 for r in rows if getattr(r, "source", "") == "transcript")
    if len(rows) < 12:
        return Check(
            "evidence", True,
            f"{len(rows)} dispatch outcomes recorded — too few to calibrate p_fail",
            action="`adder outcomes import --write` backfills this from your "
                   "transcripts; without it every escalation gate runs on a prior",
            skipped=True)
    note = f"{imported:,} of them imported from transcripts" if imported else ""
    return Check("evidence", True, f"{len(rows):,} dispatch outcomes recorded",
                 detail=[note] if note else [])


def check_budget(sessions) -> Check:
    from adder.core import settings
    from adder.measure.spend.budget import measure
    from adder.util.render import money

    limit = float(settings.get("budget"))
    if not limit:
        return Check("budget", True, "no budget set (`ADDER_BUDGET`)", skipped=True)
    b = measure(sessions, limit=limit)
    return Check(
        "budget", not b.over,
        f"{money(b.spent)} of {money(limit)} this month, projecting {money(b.projection)}",
        action="`adder budget` — the projection is over the limit",
        dollars=max(0.0, b.projection - limit),
    )


def check_ladder() -> Check:
    """Can the configured harness dispatch to the rungs it would be sent?

    `check_formats` catches a log adder read as the wrong shape. This catches
    the mirror failure on the way out: a recommendation naming a model the
    runtime cannot reach. A harness that pins the session to one vendor pins
    its subagents too, so the shipped Claude ladder is undispatchable on Codex
    or Gemini CLI -- and `adder policy` said `route-t2 (claude-opus-5)` there
    anyway, in the same format it uses for an answer somebody can act on.

    The `ladder` setting has always been the fix. Nothing pointed at it.
    """
    from adder.core import harness as _harness
    from adder.core import settings as _settings
    from adder.decide.route.classify import ladder, ladder_mismatch

    h = _harness.get(_settings.get("harness"))
    bad = ladder_mismatch()
    if not bad:
        rungs = ", ".join(f"{k}={v}" for k, v in ladder().items())
        # Say when adder chose the rungs, so nobody mistakes a derived ladder
        # for one they configured and forgot.
        chosen = (" (derived from the catalog and your newest session; set "
                  "`ladder` to override)"
                  if _harness.vendor_ladder(h) and not _settings.get("ladder") else "")
        return Check("ladder", True, f"dispatch ladder runs on {h.name}: {rungs}{chosen}",
                     skipped=True)
    org = bad[0][2]
    return Check(
        "ladder", False,
        f"{len(bad)} of {len(ladder())} dispatch rungs name {org} models, which "
        f"{h.name} cannot dispatch to",
        action=(f"set `ladder` (in .adder.json, or ADDER_LADDER) to models "
                f"{h.name} can reach, as T0=<model>,T1=<model>,T2=<model>; "
                "until then every `adder policy` answer names a placement that "
                "does not exist"),
        detail=[f"{rung}: {model} ({o})" for rung, model, o in bad[:4]],
    )


def _claude_files():
    """For `read_records`: the files Claude Code wrote, going by a turn in each.

    It names a file after the session or the subagent. One turn in a log of some other
    name does not say what the rest of that log is.
    """
    from adder.core.ingest import CLAUDE_CODE, sniff

    found: set[Path] = set()
    while (item := (yield False)) is not None:
        path, d = item
        if (d is not None and path not in found and sniff(d) == CLAUDE_CODE
                and path.stem in (d.get("sessionId"), f"agent-{d.get('agentId')}")):
            found.add(path)
    return found


def check_formats(root, sessions, *, window=None, claude=()) -> Check:
    """What adder thinks it just read, and whether anything went unread.

    Everything else in this report assumes the transcripts parsed. For a
    Claude Code user that assumption is safe enough to leave unstated, and for
    anyone else it is the first thing they need to know: point adder at a
    Codex, Gemini or proxy log and every downstream number depends on which
    adapter `ingest.sniff` picked, with no way to see what it picked. A wrong
    adapter does not error -- it silently reads the cached prefix under the
    wrong convention and reports a plausible bill that is roughly double.

    The other half is the silent zero. A directory of files adder cannot read
    produces an empty report, and an empty report and a cheap month look
    identical. `classify_files` separates them.
    """
    from adder.core.ingest import CLAUDE_CODE, classify_files
    from adder.core.trace import transcripts

    try:
        paths = transcripts(Path(root).expanduser(), window=window)
    except Exception:
        return Check("formats", True, "could not list transcripts", skipped=True)
    if not paths:
        return Check("formats", True, "no transcripts to classify", skipped=True)

    tally, silent = classify_files(paths, claude=claude)
    n = sum(tally.values())
    shapes = ", ".join(f"{c:,} {k}" for k, c in
                       sorted(tally.items(), key=lambda kv: -kv[1]))
    detail: list[str] = []
    if silent:
        detail.append(f"{len(silent):,} file{'s' if len(silent) != 1 else ''} "
                      "carried no usage record adder could read, e.g. "
                      f"{silent[0].name}")
    foreign = {k: v for k, v in tally.items() if k != CLAUDE_CODE}
    if foreign:
        detail.append("a foreign log is priced from its own provider's cache "
                      "rules; `adder trace --by model` is where a mis-read "
                      "shows up first")
        # Reading a Codex log while still claiming to be Claude Code makes
        # every placement answer wrong in the one direction nobody checks: the
        # gate offers Claude models as main-session candidates and refuses
        # OpenAI ones, which is exactly backwards. Nothing else prompts for
        # this setting, so the report that first proves the logs are foreign
        # is where it belongs.
        from adder.core import harness as _harness
        from adder.core import settings as _settings
        from adder.core.native import agents as _agents

        h = _harness.get(_settings.get("harness"))
        if h.name == CLAUDE_CODE and CLAUDE_CODE not in tally:
            # When the files are one agent's own transcripts the right value
            # is known, so name it rather than listing every harness.
            own = [k for k in tally if k in _agents()]
            want = own[0] if len(own) == 1 else "codex/gemini-cli/opencode/aider/custom"
            detail.append("harness is still 'claude-code' while none of these "
                          f"are — set ADDER_HARNESS={want} (or `harness` in "
                          ".adder.json) so placement stops assuming the wrong "
                          "vendor")

    # A silent file is the only failing case. A foreign format is not a
    # defect -- it is the feature working -- so it reports without failing.
    if silent and not n:
        return Check("formats", False,
                     f"none of {len(silent):,} files carried a usage record "
                     "adder could read",
                     action="`adder trace <file>` on one of them prints why; "
                            "the reader handles Claude Code, Codex CLI, Gemini "
                            "CLI and OpenCode transcripts, the Anthropic, "
                            "OpenAI and Gemini APIs, and OTel",
                     detail=detail)
    return Check("formats", not silent,
                 f"{n:,} transcript{'s' if n != 1 else ''} read as {shapes}",
                 action=("`adder trace <file>` on one of the unread files "
                         "prints why") if silent else "",
                 detail=detail,
                 skipped=not foreign and not silent)


def run(root: Path | str, sessions=None, *, on: date | None = None,
        unknown: dict[str, int] | None = None, window=None) -> list[Check]:
    """Every check, in dollar order, with the informational ones last.

    `window` has to be the one `sessions` was filtered by. Three checks read
    raw records rather than turns, and without it they scanned all of history
    and set what they found against the window's total.
    """
    from adder.core.scan import read_records
    from adder.core.trace import load_sessions
    from adder.measure.session import quality
    from adder.measure.window import reread, tools

    if sessions is None:
        unknown = {}
        sessions = load_sessions(Path(root).expanduser(), unknown=unknown)
    total = sum(s.cost_on(on) for s in sessions.values())
    # Three checks need the raw records, and reading them is most of the wait.
    used, again, health, claude = read_records(
        root, [tools.reader(sessions), reread.reader(), quality.reader(), _claude_files()],
        window=window)

    checks = [
        check_spend(sessions, total),
        check_cache(sessions, total),
        check_tools(root, sessions, total, window=window, rep=used),
        check_memory(sessions, total),
        check_reread(root, sessions, total, window=window, rep=again),
        check_compact(sessions, total),
        check_delegation(sessions, total),
        check_anomalies(sessions, total),
        check_quality(root, sessions, total, window=window, q=health),
        check_budget(sessions),
        check_prices(on),
        check_claude_table(),
        check_usage_fields(root),
        check_unpriced(unknown, sessions),
        check_catalog(),
        check_guard(root),
        check_history(root, sessions),
        check_prior(root),
        check_ledger(),
        check_evidence(),
        check_horizon(sessions),
        check_formats(root, sessions, window=window, claude=claude),
        check_ladder(),
    ]
    # Actionable and expensive first; skipped last. A stable order matters
    # because this output gets diffed between runs.
    return sorted(checks, key=lambda c: (c.skipped, c.ok, -c.dollars, c.name))


def stake_range(fixes: list[Check]) -> tuple[float, float]:
    """What fixing every finding is worth: the largest one, up to their sum.

    The checks overlap -- tools, re-reads and compaction all price the same
    re-read tokens -- so the sum is only a ceiling, and printing it as the
    headline put $3,452 on the board for a history whose levers do not add to
    that. The largest single finding is a floor you can actually collect.
    """
    dollars = [c.dollars for c in fixes]
    return (max(dollars, default=0.0), sum(dollars))


def report(checks: list[Check]) -> str:
    """The table, then the numbered list of what to do.

    Dollars sit in their own right-aligned column ahead of the headline. They
    used to trail it, so the one number the ranking is by landed at a different
    column on every row and a reader had to hunt along each line to compare two
    findings. A check with nothing to quote shows a blank there, not `$0.00`,
    which read as "this costs nothing" on checks that simply are not priced.
    """
    from adder.util.render import money

    fixes = [c for c in checks if not c.ok and not c.skipped]
    low, high = stake_range(fixes)
    amounts = [money(c.dollars) if c.dollars >= 0.01 else "" for c in checks]
    dw = max([len("at stake"), *map(len, amounts)])
    nw = max([12, *(len(c.name) + 2 for c in checks)])
    pad = " " * (2 + 6 + dw + 2 + nw)
    lines = [
        "  adder doctor — every check, most money at stake first",
        "",
        f"  {'':6}{'at stake':>{dw}}  {'check':<{nw}}finding",
    ]
    for c, amount in zip(checks, amounts, strict=True):
        mark = {"OK": "ok", "FIX": "fix", "SKIP": "--"}[c.status]
        lines.append(f"  {mark:<6}{amount:>{dw}}  {c.name:<{nw}}{c.headline}")
        lines += [f"{pad}{d}" for d in c.detail if d]
    lines.append("")
    if not fixes:
        lines.append("  Nothing material to fix. The expensive levers here are already")
        lines.append("  either pulled or not worth pulling on this workload.")
        return "\n".join(lines)

    if high < 0.01:
        stake = ""
    elif high - low < 0.01:
        stake = f", {money(high)} at stake"
    else:
        stake = f", {money(low)} to {money(high)} at stake"
    lines.append(f"  What to do — {len(fixes)} finding{'s' if len(fixes) > 1 else ''}"
                 f"{stake}:")
    lines.append("")
    for i, c in enumerate([c for c in fixes if c.action], 1):
        cost = f" — {money(c.dollars)}" if c.dollars >= 0.01 else ""
        lines.append(f"  {i}. {c.name}{cost}")
        lines.append(f"     {c.action}")
    lines.append("")
    lines.append("  `at stake` is what the measurement says is addressable, not a")
    lines.append("  promise. Levers overlap: fixing two does not save the sum of both.")
    lines.append("  `adder plan` prices a whole regime with the overlap removed.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from adder.core.trace import listed_once

    with listed_once():
        return _main(argv)


def _main(argv: list[str] | None) -> int:
    import argparse

    from adder.core import settings
    from adder.core.filters import Window
    from adder.core.filters import add_arguments as add_window
    from adder.core.trace import load_sessions

    ap = argparse.ArgumentParser(
        prog="adder doctor",
        description="Run every check and rank the findings by dollars at stake.")
    add_window(ap)
    ap.add_argument("--json", action="store_true", help="machine-readable")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if any check failed (for hooks and CI)")
    from adder.core.filters import root_of as _root_of

    a = ap.parse_args(argv)
    # `root_of`: the argument if one was given, else the `root`
    # setting. Resolved here so two commands cannot disagree
    # about which transcript directory `adder config` names.
    a.root = str(_root_of(a))

    root = Path(a.root).expanduser()
    window = Window.from_args(a)
    unknown: dict[str, int] = {}
    sessions = load_sessions(root, use_cache=bool(settings.get("cache")),
                             unknown=unknown, keep=window.keeps_turn)
    priced = any(window.keeps_turn(t) for s in sessions.values() for t in s.turns)
    if window.active:
        sessions = window.apply(sessions)
    if not sessions:
        # The first thing a new install prints, if it prints anything at all.
        # It used to be this sentence and nothing else, which reads as a broken
        # tool rather than an empty one: every check here measures a transcript
        # you have already paid for, and a machine with no history has none. The
        # part that needs no history is the part that prevents spend instead of
        # reporting it, so say so here rather than in the README only.
        from adder.core.trace import unread_count

        n_files, example = unread_count(root)
        gone = check_unpriced(unknown, sessions)
        # Not when `--min-turns` is what emptied it.
        if not gone.ok and not priced:
            print(f"No priced sessions under {root}.\n\n  {gone.headline}.\n")
            for line in gone.detail:
                print(f"      {line}")
            print(f"\n  {gone.action}\n")
            return 1
        print(f"No sessions under {root} yet.\n")
        if window.active:
            print(f"  Nothing matched {window.describe()}. Try it without the "
                  "window flags.\n")
        elif n_files:
            # Files are sitting right there and none of them parsed. Telling
            # this person to come back after a session or two is advice to wait
            # for a problem that waiting does not fix, and it is the first
            # thing anyone not running Claude Code used to see.
            print(f"  {n_files:,} file{'s' if n_files != 1 else ''} "
                  f"{'are' if n_files != 1 else 'is'} there, but none carried a "
                  "usage record this reader\n  recognised. That is a format "
                  "problem rather than an empty history.\n")
            print("  Handled: Claude Code, Codex CLI, Gemini CLI, Qwen Code, "
                  "OpenCode, Copilot CLI,\n  Cline, Goose, Kilo Code and Pi "
                  "sessions, the Anthropic, OpenAI and Gemini APIs,\n  OpenTelemetry "
                  "and OpenInference spans, and any record with plain token counts.\n")
            print(f"      adder trace {example}\n")
            print("  on one file prints what the reader made of it.\n")
        else:
            print("  Every check here reads a transcript you have already paid "
                  "for, so on a\n  fresh machine there is nothing to measure. "
                  "What does not need history is the\n  half that prevents "
                  "spend rather than reporting it:\n")
            print("      adder auto on --full\n")
            print("  That installs the hooks that price a call before its "
                  "result lands in your\n  context. Run this again after a "
                  "session or two and it will have numbers.\n")
            print("  Transcripts somewhere else? `adder doctor codex` (or claude, "
                  "gemini, opencode,\n  or a directory), or set "
                  f"`root` in\n  {settings.PROJECT_FILE} (`adder config --init` "
                  "prints a template).\n")
        return 1

    checks = run(root, sessions, unknown=unknown,
                 window=window if window.active else None)
    failed = [c for c in checks if not c.ok and not c.skipped]

    if a.json:
        print(json.dumps({
            "at_stake": round(stake_range(failed)[0], 4),
            "at_stake_upper": round(stake_range(failed)[1], 4),
            "failed": [c.name for c in failed],
            "checks": [
                {"name": c.name, "status": c.status, "ok": c.ok,
                 "skipped": c.skipped, "headline": c.headline,
                 "action": c.action, "dollars": round(c.dollars, 4),
                 "detail": c.detail}
                for c in checks
            ],
        }))
    else:
        print()
        print(report(checks))
        print()
    return 1 if (a.strict and failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
