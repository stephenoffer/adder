"""A regime has to be priced on both sides, or the total is fiction."""
from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

import pytest

from adder.core.trace import Session, Turn
from adder.decide.route.classify import Tier
from adder.evaluate.replay.plan import (
    BRIEF_TOKENS,
    GRID,
    Regime,
    as_today,
    cheapest_tier,
    frontier,
    ladder,
    prepare,
    recommended_cadence,
    recommended_threshold,
    replay,
    solve,
)

OPUS, SONNET, HAIKU = "claude-opus-5", "claude-sonnet-5", "claude-haiku-4-5"
ON = None


def _sessions(n_turns=200, admit=4_000, out=800, base=20_000, model=OPUS):
    """One synthetic session with a linear context trajectory."""
    s = Session("s", "proj")
    ctx = base
    for i in range(n_turns):
        if i:
            ctx += admit
        # Everything after the first turn is a cache read; that is what a real
        # warm session looks like and it keeps the fixture's arithmetic legible.
        s.turns.append(Turn("s", "proj", model, 0, ctx, 0, out, 0, False,
                            ts=f"2026-08-14T10:{i % 60:02d}:00Z"))
    return {"s": s}


class TestBaselineFidelity:
    def test_the_null_regime_reproduces_the_measured_cost(self):
        """If the replay cannot reproduce what happened, no multiple off it means anything."""
        sess = _sessions()
        measured = sum(s.cost_on(ON) for s in sess.values())
        assert replay(sess, Regime()).total == pytest.approx(measured, rel=1e-9)

    def test_a_compaction_does_not_run_the_replay_away_from_reality(self):
        """Context that drops must drop in the replay too, or later turns are fiction."""
        s = Session("s", "proj")
        for ctx in [50_000, 90_000, 130_000, 40_000, 70_000, 100_000]:
            s.turns.append(Turn("s", "proj", OPUS, 0, ctx, 0, 500, 0, False))
        sess = {"s": s}
        measured = sum(x.cost_on(ON) for x in sess.values())
        assert replay(sess, Regime()).total == pytest.approx(measured, rel=1e-9)

    def test_an_empty_session_is_priced_at_zero(self):
        assert replay({"s": Session("s", "p")}, Regime()).total == 0.0


class TestLevers:
    def test_delegation_is_charged_on_both_sides(self):
        """`simulate` charges nothing for the subagent. A total that does that is wrong."""
        sess = _sessions(admit=40_000)
        res = replay(sess, Regime(delegate_above=5_000))
        assert res.delegated > 0
        assert res.sub_run > 0, "somebody still had to read those tokens"
        assert res.sub_escalation > 0, "and some of those runs get redone"

    def test_delegation_below_the_threshold_never_fires(self):
        res = replay(_sessions(admit=1_000), Regime(delegate_above=5_000))
        assert res.delegated == 0 and res.sub_run == 0

    def test_delegated_share_counts_tokens_not_turns(self):
        """Four percent of turns can be half the tokens; turns are the wrong unit."""
        s = Session("s", "proj")
        ctx = 10_000
        for i in range(100):
            ctx += 100_000 if i == 50 else 500
            s.turns.append(Turn("s", "proj", OPUS, 0, ctx, 0, 400, 0, False))
        res = replay({"s": s}, Regime(delegate_above=5_000))
        assert res.delegated == 1
        assert res.delegated_share > 0.6, "one turn, most of the tokens"

    def test_splitting_beats_not_splitting_on_a_long_session(self):
        sess = _sessions(n_turns=600)
        assert replay(sess, Regime(split_turns=100)).total < replay(sess, Regime()).total

    def test_effort_only_touches_output(self):
        sess = _sessions()
        base, low = replay(sess, Regime()), replay(sess, Regime(effort="low"))
        assert low.main_out < base.main_out
        assert low.main_input < base.main_input, "less output means less to re-read"

    def test_every_lever_moves_the_total_down(self):
        sess = _sessions(n_turns=400, admit=8_000)
        base = replay(sess, Regime()).total
        for r in (Regime(delegate_above=5_000), Regime(split_turns=100),
                  Regime(effort="low"), Regime(terseness=0.3),
                  Regime(tool_discipline=0.4), Regime(session_model=SONNET)):
            assert replay(sess, r).total < base, r


class TestSessionModel:
    def test_a_cheaper_session_model_is_priced_with_its_rework(self):
        sess = _sessions()
        free = replay(sess, Regime(session_model=SONNET, session_rework=0.0))
        paid = replay(sess, Regime(session_model=SONNET, session_rework=0.20))
        assert paid.total > free.total
        assert paid.session_rework > 0

    def test_it_is_not_a_cache_rebuild(self):
        """A session that starts on Sonnet never had an Opus prefix to lose."""
        sess = _sessions()
        base = replay(sess, Regime())
        cheap = replay(sess, Regime(session_model=SONNET, session_rework=0.0))
        assert cheap.main_input < base.main_input, (
            "starting cheap is a rate substitution, not a switch"
        )

    def test_a_model_that_cannot_hold_the_context_is_not_used(self):
        sess = _sessions(n_turns=100, admit=10_000, base=400_000)   # past Haiku's 200K
        res = replay(sess, Regime(session_model=HAIKU))
        assert res.reprised == 0
        assert res.total == pytest.approx(replay(sess, Regime()).total)

    def test_each_part_of_the_input_is_priced_at_the_target_rate(self):
        """Opus 5 reads cache at 0.10x of $5, Opus 5.5 at 0.05x of $4: reads go
        to 0.4 of what they were. Scaling the whole input bill by input rates
        priced them at 0.8, on the term that is most of every real bill."""
        sess = _sessions()
        base = replay(sess, Regime())
        swapped = replay(sess, Regime(session_model="claude-opus-5-5", session_rework=0.0))
        assert swapped.main_input == pytest.approx(base.main_input * 0.2 / 0.5, rel=1e-6)
        assert swapped.main_out == pytest.approx(base.main_out * 20 / 25, rel=1e-6)

    def test_a_subagent_keeps_its_own_model(self):
        """Swapping sidechain turns put Haiku subagents on the session's rates."""
        s = Session("s", "proj")
        for i in range(50):
            s.turns.append(Turn("s", "proj", HAIKU, 0, 20_000 + 1_000 * i, 0, 400, 0, True,
                                ts=f"2026-08-14T10:{i % 60:02d}:00Z"))
        sess = {"s": s}
        base = replay(sess, Regime())
        res = replay(sess, Regime(session_model="claude-opus-5-5", session_rework=0.0))
        assert res.reprised == 0
        assert res.total == pytest.approx(base.total)

    def test_enough_rework_makes_it_a_loss(self):
        sess = _sessions()
        assert (replay(sess, Regime(session_model=SONNET, session_rework=1.5)).total
                > replay(sess, Regime()).total)


@pytest.mark.usefixtures("pinned_ladder")
class TestSubagentRightSizing:
    def test_a_read_that_fits_goes_to_the_cheap_tier(self):
        assert cheapest_tier(50_000, 5_000, p_fail=0.1, overhead=0.01) == Tier.T0

    def test_a_ladder_passed_in_is_the_one_used(self, monkeypatch):
        """`replay` resolves the ladder once and hands it down."""
        from adder.evaluate.replay import plan as _plan
        passed = {"T0": "claude-haiku-4-5", "T1": "claude-sonnet-5",
                  "T2": "claude-opus-5", "T3": "claude-opus-5"}
        monkeypatch.setattr(_plan, "ladder_models",
                            lambda: pytest.fail("re-read the ladder it was given"))
        assert cheapest_tier(50_000, 5_000, p_fail=0.1, overhead=0.01,
                             models=passed) == Tier.T0

    def test_a_read_too_big_for_haiku_does_not(self):
        assert cheapest_tier(400_000, 40_000, p_fail=0.1, overhead=0.01) > Tier.T0

    def test_the_brief_counts_against_the_window(self):
        limit = 200_000
        assert cheapest_tier(limit - BRIEF_TOKENS, 1, p_fail=0.0, overhead=0.0) > Tier.T0

    def test_a_high_failure_rate_pushes_the_tier_up(self):
        cheap = cheapest_tier(50_000, 5_000, p_fail=0.0, overhead=10.0)
        risky = cheapest_tier(50_000, 5_000, p_fail=0.95, overhead=10.0)
        assert risky >= cheap

    def test_right_sizing_never_costs_more_than_delegating_to_opus(self):
        sess = _sessions(n_turns=300, admit=20_000)
        blind = replay(sess, Regime(delegate_above=5_000, right_size=False,
                                    sub_model=OPUS))
        sized = replay(sess, Regime(delegate_above=5_000, right_size=True))
        assert sized.total <= blind.total
        assert sized.by_tier and blind.by_tier == {}


class TestLadderAndSolve:
    def test_the_ladder_is_cumulative_and_monotone(self):
        sess = _sessions(n_turns=500, admit=8_000)
        totals = [replay(sess, r).total for r in ladder()]
        assert totals == sorted(totals, reverse=True), "each row adds a lever"

    def test_the_ladder_starts_from_the_untouched_baseline(self):
        assert ladder()[0] == Regime()

    def test_placement_is_measured_before_price(self):
        """The first delegating row holds the model fixed, so the next row can claim it."""
        first = ladder()[1]
        assert first.delegate_above and not first.right_size
        assert ladder()[2].right_size

    def test_solve_finds_a_regime_that_meets_the_target(self):
        sess = _sessions(n_turns=600, admit=8_000)
        base = replay(sess, Regime()).total
        reg, res, severity = solve(sess, target=3.0, baseline=base, output_share=0.5)
        assert reg is not None and res.total <= base / 3.0
        assert severity > 0

    def test_solve_returns_nothing_rather_than_a_regime_that_misses(self):
        sess = _sessions(n_turns=50, admit=500)
        base = replay(sess, Regime()).total
        reg, res, _ = solve(sess, target=1_000.0, baseline=base, output_share=0.5)
        assert reg is None and res is None

    def test_solve_prefers_the_milder_of_two_sufficient_regimes(self):
        sess = _sessions(n_turns=600, admit=8_000)
        base = replay(sess, Regime()).total
        _, _, easy = solve(sess, target=1.5, baseline=base, output_share=0.5)
        _, _, hard = solve(sess, target=4.0, baseline=base, output_share=0.5)
        assert easy <= hard, "a gentler target must not need a harsher regime"

    def test_the_frontier_bounds_the_grid(self):
        sess = _sessions(n_turns=600, admit=8_000)
        edge = replay(sess, frontier()).total
        for r in ladder():
            assert replay(sess, r).total >= edge

    def test_every_grid_axis_has_a_do_nothing_setting_scored_zero(self):
        """Severity has to start at 'change nothing', or the scale means nothing."""
        for axis, options in GRID.items():
            assert options[0][1] == 0, axis
            assert min(sev for _, sev in options) == 0, axis


class TestRestartsArePriced:
    """A lever with no cost term gets pushed to the end of its range for free.

    Splitting used to be exactly that: the context reset and nothing was
    charged. These lock the price in, in both directions -- a restart that costs
    nothing and a restart that costs a full rebuild are both wrong.
    """

    def _with_writes(self, n_turns=200, admit=4_000, write=2_000, base=20_000):
        s = Session("s", "proj")
        ctx = base
        for i in range(n_turns):
            if i:
                ctx += admit
            s.turns.append(Turn("s", "proj", OPUS, 0, ctx - write, write, 500, 0,
                                False, ttl="1h"))
        return {"s": s}

    def test_a_restart_is_not_free(self):
        res = replay(_sessions(n_turns=200), Regime(split_turns=50))
        assert res.restarts == 3, "turns 50, 100 and 150"
        assert res.restart > 0

    def test_it_is_priced_off_what_the_opening_cost(self):
        sess = _sessions(n_turns=200)
        opening = prepare(sess)[0][2][0].in_cost
        res = replay(sess, Regime(split_turns=50, handoff_tokens=0))
        assert res.restart == pytest.approx(3 * opening)

    def test_the_handoff_is_written_in_on_top(self):
        sess = _sessions(n_turns=200)
        free = replay(sess, Regime(split_turns=50, handoff_tokens=0)).restart
        paid = replay(sess, Regime(split_turns=50, handoff_tokens=10_000)).restart
        assert paid > free

    def test_a_handoff_big_enough_makes_splitting_a_loss(self):
        """The guard against the old bug: splitting must be able to lose money."""
        sess = _sessions(n_turns=300)
        base = replay(sess, Regime()).total
        assert replay(sess, Regime(split_turns=10, handoff_tokens=2_000)).total < base
        assert replay(sess, Regime(split_turns=10, handoff_tokens=900_000)).total > base

    def test_a_restart_cannot_open_below_an_opening(self):
        """A session that compacted has a floor under its opening; a restart does not."""
        s = Session("s", "proj")
        for ctx in [80_000, 120_000, 30_000, 60_000, 90_000, 120_000, 150_000]:
            s.turns.append(Turn("s", "proj", OPUS, 0, ctx, 0, 400, 0, False))
        deep = replay({"s": s}, Regime(split_turns=2, handoff_tokens=0))
        assert deep.main_input > 0
        # Restarting to the 30,000 low would have priced turns against a session
        # that never opened that small.
        assert deep.main_input >= 80_000 * 5 * 0.10 / 1e6 * 2

    def test_writes_do_not_shrink_just_because_the_context_did(self):
        """Splitting stops content being re-read. It does not stop it being written."""
        sess = self._with_writes()
        floor = sum(t.cache_write * 5 * 2.00 / 1e6 for t in sess["s"].turns)
        hard = replay(sess, Regime(split_turns=5, handoff_tokens=0))
        assert hard.main_input >= floor * 0.999
        assert hard.main_input < replay(sess, Regime()).main_input

    def test_terseness_does_shrink_them(self):
        """Writing less is the lever that reaches the write side; splitting is not."""
        sess = self._with_writes()
        base = replay(sess, Regime())
        terse = replay(sess, Regime(terseness=0.5, tool_discipline=0.5))
        assert terse.main_input < base.main_input


class TestSolvedCadence:
    def test_the_cadence_is_solved_from_the_workload(self):
        sess = _sessions(n_turns=300)
        k, _opening, why = recommended_cadence(sess)
        assert k >= 1 and str(k) in why

    def test_with_nothing_to_measure_it_says_so_and_stays_pessimistic(self):
        """No openings on record means the cold rebuild, and a note saying why."""
        k, opening, why = recommended_cadence({"s": Session("s", "p")})
        assert not opening.measured
        assert "prior" in why
        assert k >= 1

    def test_a_bigger_handoff_lengthens_it(self):
        sess = _sessions(n_turns=300)
        small, _, _ = recommended_cadence(sess, handoff_tokens=2_000)
        large, _, _ = recommended_cadence(sess, handoff_tokens=100_000)
        assert large > small


class TestDelegatedWorkIsStillPaidFor:
    """Delegation moves work; it does not delete it.

    Charging nothing for a delegated step's own output made delegation a free
    way to remove the session's generation cost, and the solved threshold duly
    collapsed to ~300 tokens and delegated 99% of admitted tokens with output
    falling to 1% of the bill. Same failure as the free restart, one lever over.
    """

    def test_a_delegated_turn_still_pays_for_its_output(self):
        sess = _sessions(n_turns=100, admit=40_000, out=5_000)
        res = replay(sess, Regime(delegate_above=5_000))
        assert res.delegated > 0
        assert res.main_out > 0, "the work still happened, on somebody's model"

    def test_the_sessions_own_output_stays_on_the_session_model(self):
        """What a subagent writes is its summary, charged in `sub_run`. The
        main turn's own reasoning and edits are not a tool result, no hook can
        send them anywhere, and re-pricing them at the subagent's rate was how
        this replay credited delegation with savings it cannot make."""
        sess = _sessions(n_turns=100, admit=40_000, out=5_000)
        base = replay(sess, Regime())
        deleg = replay(sess, Regime(delegate_above=5_000))
        assert deleg.delegated > 0
        assert deleg.main_out == pytest.approx(base.main_out)
        assert deleg.sub_run > 0

    def test_only_the_tool_result_is_delegated(self):
        """Growth between two turns is the earlier turn's output plus what its
        calls returned; only the second half can go to a subagent."""
        sess = _sessions(n_turns=100, admit=40_000, out=5_000)
        deleg = replay(sess, Regime(delegate_above=5_000))
        assert deleg.delegated_tokens <= deleg.delegated * (40_000 - 5_000)

    def test_a_subagent_turn_never_delegates(self):
        sess = _sessions(n_turns=100, admit=40_000, out=5_000)
        for t in sess["s"].turns:
            t.sidechain = True
        assert replay(sess, Regime(delegate_above=5_000)).delegated == 0

    def test_each_delegation_pays_for_the_turn_that_dispatches_it(self):
        sess = _sessions(n_turns=100, admit=40_000, out=5_000)
        deleg = replay(sess, Regime(delegate_above=5_000))
        assert deleg.dispatch > 0

    def test_a_delegation_that_does_not_pay_is_not_made(self):
        """Two turns from the end there is almost no carry left to save, and a
        subagent's own opening costs more than that."""
        sess = _sessions(n_turns=3, admit=6_000, out=100)
        assert replay(sess, Regime(delegate_above=1_000)).delegated == 0

    def test_delegating_everything_cannot_zero_the_output(self):
        sess = _sessions(n_turns=100, admit=40_000, out=5_000)
        assert replay(sess, Regime(delegate_above=1)).main_out > 0


class TestSolvedThreshold:
    def test_the_threshold_is_solved_from_the_workload(self):
        sess = _sessions(n_turns=300)
        tok, why = recommended_threshold(sess, split_turns=19)
        assert tok is not None and tok >= 100
        assert "delegate reads over" in why

    def test_a_shorter_cycle_raises_it(self):
        """Fewer re-reads to avoid means a read has to be bigger to be worth moving."""
        sess = _sessions(n_turns=600)
        short, _ = recommended_threshold(sess, split_turns=10)
        long_, _ = recommended_threshold(sess, split_turns=400)
        assert short > long_

    def test_it_is_rounded_to_something_a_hook_can_apply(self):
        sess = _sessions(n_turns=300)
        tok, _ = recommended_threshold(sess, split_turns=19)
        assert tok % 100 == 0

    def test_a_subagent_with_no_rate_advantage_has_to_read_more_to_pay(self):
        sess = _sessions(n_turns=300)
        cheap, _ = recommended_threshold(sess, split_turns=19, sub_model=HAIKU)
        same, _ = recommended_threshold(sess, split_turns=19, sub_model=OPUS)
        assert same > cheap


class TestCounterfactualsArePricedOnTheTurnsDate:
    """A replay compares a recorded past against a hypothetical past, not a present.

    Every baseline figure comes from `Turn.input_cost`/`output_cost`, which
    resolve the turn's own date. The counterfactuals did not: `cheap_rate` was
    looked up once outside the loop, and the subagent run, the escalation redo
    and the restart write all passed the caller's `on` (None, meaning today).
    While the rate table is stable nothing moves; the day Sonnet 5's
    introductory $2/$10 reverts to $3/$15 the two halves are in different
    calendars -- and `ladder()` names Sonnet as the cheap session model, so it
    is that comparison, not an incidental one.
    """

    @staticmethod
    def _sessions(ts="2026-08-10T12:00:00Z", n=40):
        s = Session("s", "p")
        for i in range(n):
            s.turns.append(Turn("s", "p", "claude-opus-5", uncached_in=0,
                                cache_read=50_000 + 500 * i, cache_write=1_000,
                                out=300, thinking=0, sidechain=False, ts=ts))
        return {"s": s}

    def _cheap(self, sessions, on=None):
        return replay(sessions, Regime(session_model="claude-sonnet-5",
                                       session_rework=0.0), on=on)

    def test_the_intro_rate_applies_to_turns_inside_the_window(self):
        d = self._sessions()
        assert self._cheap(d).total == pytest.approx(
            self._cheap(d, on=date(2026, 8, 10)).total)

    def test_and_the_reverted_rate_applies_after_it(self, scheduled_intro):
        d = self._sessions()
        assert self._cheap(d, on=date(2026, 9, 1)).total > self._cheap(d).total

    def test_the_step_carries_the_date(self):
        (_, _, steps), = prepare(self._sessions(n=2))
        assert steps[0].on == date(2026, 8, 10)

    def test_a_model_with_no_intro_rate_is_unaffected(self):
        d = self._sessions()
        a = replay(d, Regime(session_model="claude-haiku-4-5", session_rework=0.0))
        b = replay(d, Regime(session_model="claude-haiku-4-5", session_rework=0.0),
                   on=date(2026, 9, 1))
        assert a.total == pytest.approx(b.total)

    def test_the_baseline_is_dated_the_same_way(self):
        """Guards the premise: both halves must move together or neither."""
        d = self._sessions()
        assert replay(d, Regime()).total == pytest.approx(
            replay(d, Regime(), on=date(2026, 8, 10)).total)


class TestRefusingDuplicates:
    """A refusal deletes an admission; it does not compress one.

    `tool_discipline` scales what a turn admits and stands on somebody keeping
    a habit. This removes a measured set of calls a hook declines, which is why
    it is subtracted before the delegation gate rather than folded into that
    fraction.
    """

    def _sessions(self, n=6, admit=4_000):
        from adder.core.trace import Session, Turn

        s = Session("s", "p")
        ctx = 20_000
        for i in range(n):
            ctx += admit
            s.turns.append(Turn("s", "p", "claude-opus-5", uncached_in=0,
                                cache_read=ctx, cache_write=admit, out=300,
                                thinking=0, sidechain=False, msg_id=f"m{i}"))
        return {"s": s}

    def test_a_refused_admission_is_never_carried(self):
        from adder.evaluate.replay.plan import Regime, prepare, replay

        sess = self._sessions()
        dups = {("s", f"m{i}"): 2_000 for i in range(5)}
        prepared = prepare(sess, None, dups)
        plain = replay(prepared, Regime())
        refusing = replay(prepared, Regime(refuse_duplicates=True))
        assert refusing.refused_tokens == 10_000
        assert refusing.admitted_tokens < plain.admitted_tokens
        assert refusing.total < plain.total

    def test_it_cannot_subtract_more_than_the_turn_admitted(self):
        """The two quantities are counted by different methods -- context
        growth here, estimated result sizes there -- so the subtraction is
        clamped rather than trusted."""
        from adder.evaluate.replay.plan import Regime, prepare, replay

        sess = self._sessions(admit=1_000)
        prepared = prepare(sess, None, {("s", f"m{i}"): 10_000_000 for i in range(6)})
        r = replay(prepared, Regime(refuse_duplicates=True))
        assert r.admitted_tokens == 0
        assert r.refused_tokens == 5_000

    def test_no_map_means_no_change(self):
        from adder.evaluate.replay.plan import Regime, prepare, replay

        prepared = prepare(self._sessions(), None)
        assert (replay(prepared, Regime(refuse_duplicates=True)).total
                == replay(prepared, Regime()).total)


class TestARebuildScalesWithTheContextItRewrites:
    """Cache writes beyond what a turn admitted are a prefix rebuilt after
    expiry, and a rebuild rewrites the whole context. Scaled by admission, they
    were untouched by a restart that shrank the context they rewrite."""

    @staticmethod
    def _rebuilding(n_turns=200, admit=4_000, base=20_000):
        s = Session("s", "proj")
        ctx = base
        for i in range(n_turns):
            if i:
                ctx += admit
            # Every tenth turn the cache has expired and the whole prefix is
            # written again; the rest read it.
            if i % 10 == 0:
                s.turns.append(Turn("s", "proj", OPUS, 0, 0, ctx, 800, 0, False,
                                    ts=f"2026-08-14T10:{i % 60:02d}:00Z"))
            else:
                s.turns.append(Turn("s", "proj", OPUS, 0, ctx - admit, admit, 800, 0,
                                    False, ts=f"2026-08-14T10:{i % 60:02d}:00Z"))
        return {"s": s}

    def test_the_rebuild_part_is_split_out(self):
        steps = prepare(self._rebuilding())[0][2]
        assert steps[10].rebuild_cost > 0
        assert steps[11].rebuild_cost == 0

    def test_the_null_replay_still_reproduces_the_bill(self):
        sess = self._rebuilding()
        measured = sum(s.cost_on(ON) for s in sess.values())
        assert replay(sess, Regime()).total == pytest.approx(measured, rel=1e-9)

    def test_a_restart_shrinks_what_a_rebuild_costs(self):
        prep = prepare(self._rebuilding())
        base = replay(prep, Regime())
        split = replay(prep, Regime(split_turns=20))
        rebuilt = sum(st.rebuild_cost for st in prep[0][2])
        # Without the split, the input side cannot fall by more than the reads
        # plus the rebuilds; with it, some of the rebuild money has to go too.
        assert base.main_input - split.main_input > 0.5 * rebuilt


class TestTrimmingThePrefix:
    """Every main-chain turn carries the always-loaded prefix, so at a short
    restart cadence it is most of what is left to pay for."""

    def test_a_smaller_prefix_carries_less(self):
        sess = _sessions(base=40_000)
        base = replay(sess, Regime(split_turns=30))
        lean = replay(sess, Regime(split_turns=30, prefix_tokens=20_000))
        assert lean.main_input < base.main_input
        assert lean.restart < base.restart

    def test_a_target_above_the_floor_changes_nothing(self):
        sess = _sessions(base=20_000)
        assert replay(sess, Regime(prefix_tokens=50_000)).total == pytest.approx(
            replay(sess, Regime()).total)

    def test_it_is_a_row_only_when_asked_for(self):
        assert not any(r.prefix_tokens for r in ladder())
        assert any(r.prefix_tokens == 25_000 for r in ladder(prefix_tokens=25_000))


class TestSubagentsAreTheirOwnConversations:
    """One simulated context ran through the main chain and every subagent, so a
    restart counted subagent turns and reset a subagent to the main opening."""

    def _mixed(self, make_session, *, model="claude-opus-5-6"):
        s = make_session(40, model=model, base=100_000, growth=5_000)
        for n, base in (("a", 30_000), ("b", 200_000)):
            run = make_session(40, model=model, base=base, growth=1_000, sidechain=True)
            for t in run.turns:
                t.agent_id = n
            s.turns += run.turns
        return {"s": s}

    def test_a_step_back_to_a_larger_stream_is_not_a_read_to_delegate(self, make_turn):
        """It was one of 658K tokens, when 317 were sent."""
        big, small = {"read": 700_000, "write": 317}, {"read": 60_000, "write": 400}
        s = Session("s", "p", [make_turn(out=1, **kw) for kw in (big, small, big)])
        (_, _, steps), = prepare({"s": s})
        assert steps[2].adm == 639_917 and steps[2].tool_part == 317
        assert replay({"s": s}, Regime(delegate_above=2_000)).delegated_tokens == 0
        s.turns.append(make_turn(read=700_317, write=50_000))
        assert prepare({"s": s})[0][2][3].tool_part == 49_999

    def test_effort_cuts_each_turn_from_where_it_ran(self, make_session):
        """Every turn was cut from `high`, one already at `medium` included."""
        s = {"s": make_session(40)}
        whole = replay(s, Regime()).main_out
        for level, kept in (("medium", 1.0), ("", 0.6), ("xhigh", 0.4)):
            for t in s["s"].turns:
                t.effort = level
            assert replay(s, Regime(effort="medium")).main_out == pytest.approx(whole * kept)

    def test_a_smaller_window_compacts_sooner_and_carries_less(self, make_session):
        s = {"s": make_session(200, model="claude-opus-5-6", base=50_000, growth=3_000)}
        now = as_today(prepare(s), s)
        late, soon = replay(now, Regime()), replay(now, Regime(compact_at=247_000))
        assert soon.compactions > late.compactions > 0 and soon.total < late.total
        assert replay(prepare(s), Regime(compact_at=247_000)).compactions == 0

    def test_a_restart_leaves_the_subagents_as_they_ran(self, make_session):
        s = self._mixed(make_session)
        base, split = replay(s, Regime()), replay(s, Regime(split_turns=10))
        assert split.restarts == 3
        assert split.agent_run == pytest.approx(base.agent_run)
        assert split.main_input < base.main_input

    def test_a_subagent_started_on_a_restart_turn_is_not_restarted(self, make_session):
        s = make_session(11, base=100_000, growth=5_000)      # turn 10 is a restart
        s.turns += make_session(40, base=30_000, sidechain=True).turns
        assert replay({"s": s}, Regime(split_turns=10)).restarts == 1

    def test_and_they_add_up_to_what_was_billed(self, make_session):
        s = self._mixed(make_session)
        side = sum(t.cost() for t in s["s"].turns if t.sidechain)
        assert replay(s, Regime()).agent_run == pytest.approx(side)
        assert replay(s, Regime()).total == pytest.approx(s["s"].cost)

    def test_a_new_subagents_opening_is_not_growth(self, make_session):
        steps = prepare(self._mixed(make_session))[0][2]
        assert steps[40].adm == steps[80].adm == 0 and steps[81].adm == 1_000

    def test_a_cheaper_subagent_model_reprices_only_them(self, make_session):
        s = self._mixed(make_session)
        base = replay(s, Regime())
        r = replay(s, Regime(subagent_model="claude-sonnet-5-6", p_fail=0.15))
        # Sonnet 5.6 is half of Opus 5.6 on every rate.
        assert r.agent_run == pytest.approx(base.agent_run / 2)
        assert r.agent_rework == pytest.approx(0.15 * base.agent_run)
        assert r.main_input == pytest.approx(base.main_input)

    def test_a_cheap_subagent_is_never_moved_up(self, make_session):
        s = self._mixed(make_session, model="claude-haiku-5-5")
        assert replay(s, Regime(subagent_model="claude-opus-5-6")).total == pytest.approx(
            s["s"].cost)

    def test_cheaper_output_with_dearer_reads_is_not_a_move_down(self, make_session):
        # Opus 5 writes for $25 against Fable 5.2's $40, and reads for $0.50 against $0.20.
        s = self._mixed(make_session, model="claude-fable-5-2")
        assert replay(s, Regime(subagent_model="claude-opus-5")).total == pytest.approx(
            s["s"].cost)

    def test_a_run_that_outgrows_the_cheap_model_never_moves(self, make_session):
        # 200K window: turns under it used to move and then move back for nothing.
        s = make_session(40, model="claude-opus-5-6", base=60_000, growth=8_000, sidechain=True)
        r = replay({"s": s}, Regime(subagent_model="claude-haiku-4-5"))
        assert r.agent_run == pytest.approx(s.cost) and r.agent_rework == 0

    def test_a_saving_smaller_than_the_redo_is_not_taken(self, make_session):
        s = self._mixed(make_session)
        r = replay(s, Regime(subagent_model="claude-sonnet-5-6", p_fail=0.6))
        assert r.total == pytest.approx(s["s"].cost)

    def test_the_swap_keeps_residency_and_the_write_split(self, make_session):
        s = make_session(10, model="claude-opus-5-6", base=50_000, growth=1_000, sidechain=True)
        for t in s.turns:
            t.geo, t.cache_write, t.cache_write_1h, t.ttl = "us", 10_000, 4_000, "5m"
        want = 0.0
        for t in s.turns:
            want += 1.1 * (t.cache_read * 0.10 + 6_000 * 2.5 + 4_000 * 4.0 + t.out * 10) / 1e6
        assert replay({"s": s}, Regime(subagent_model="claude-sonnet-5-6")).agent_run == (
            pytest.approx(want))

    def test_unnamed_runs_split_where_the_main_chain_speaks(self, make_session):
        small, big = (make_session(10, model="claude-opus-5-6", base=b, sidechain=True).turns
                      for b in (30_000, 400_000))
        s = make_session(2, model="claude-opus-5-6")
        s.turns = [s.turns[0], *small, s.turns[1], *big]
        r = replay({"s": s}, Regime(subagent_model="claude-haiku-4-5"))
        # The small run fits in 200K and moves; the big one does not hold it back.
        assert 0 < r.agent_rework == pytest.approx(0.15 * sum(t.cost() for t in small))

    def test_a_us_session_writes_its_handoff_at_the_us_rate(self, make_session):
        s = make_session(20, model="claude-opus-5-6")
        for t in s.turns:
            t.geo = "us"
        a, b = (replay({"s": s}, Regime(split_turns=10, handoff_tokens=h)).restart
                for h in (0, 1_000_000))
        assert b - a == pytest.approx(5.0 * 1.1)

    def test_a_fork_stays_on_its_parents_model(self, make_session):
        s = self._mixed(make_session)
        for t in s["s"].turns:
            t.agent_type = "fork" if t.sidechain else ""
        assert replay(s, Regime(subagent_model="claude-haiku-5-5")).total == pytest.approx(
            s["s"].cost)

    def test_a_long_haiku_subagent_pays_the_long_rate(self, make_session):
        s = self._mixed(make_session)
        s["s"].turns = [t for t in s["s"].turns if t.agent_id == "b"]
        r = replay(s, Regime(subagent_model="claude-haiku-5-5"))
        # Reads $0.20 -> $0.05 and output $20 -> $2.50 past 100K, not $0.01 and $0.50.
        want = sum(t.cache_read * 0.05 + t.out * 2.5 for t in s["s"].turns) / 1e6
        assert r.agent_run == pytest.approx(want)


def _bulky(make_session):
    """Almost no output, so the grid's rows differ mainly in what they delegate."""
    s = make_session(142, model="claude-sonnet-5-6", base=442_081, growth=0, out=1)
    ctx = 442_081
    for i, t in enumerate(s.turns):
        ctx += 143_098 if i == 1 else 25_775 if i >= 132 else 0
        t.cache_read = ctx
    return s


def _with_a_subagent(make_session):
    s = make_session(80, base=60_000, growth=4_000)
    for t in make_session(40, base=30_000, growth=2_000, sidechain=True).turns:
        t.agent_id = "a"
        s.turns.append(t)
    return s


@pytest.mark.parametrize("build", [_bulky, _with_a_subagent])
def test_nothing_on_the_grid_gets_under_its_floor(make_session, build):
    """The search skips on this floor. The strongest regime was used for it, and
    a grid point undercut that by 2%, so the search returned a harsher answer."""
    from adder.evaluate.replay import plan

    prep, floors = prepare({"s": build(make_session)}), {}
    for _, params in plan._candidates():
        at = (params["split_turns"], params["delegate_above"])
        if at not in floors:
            floors[at] = plan._cheapest_at(prep, *at, 0.02, None)
        total = replay(prep, Regime(session_rework=0.0, **params), output_share=0.02).total
        assert total >= floors[at] * (1 - 1e-9), params


@pytest.mark.parametrize("target", [1.5, 3.0, 6.0, 50.0])
def test_skipping_hopeless_cadences_changes_no_answer(make_session, monkeypatch, target):
    from adder.evaluate.replay import plan

    s = make_session(80, base=60_000, growth=4_000)
    for t in make_session(40, base=30_000, growth=2_000, sidechain=True).turns:
        t.agent_id = "a"
        s.turns.append(t)
    prep = prepare({"s": s})
    kw = {"target": target, "baseline": s.cost, "output_share": 0.5}
    fast = plan.solve(prep, **kw)
    monkeypatch.setattr(plan, "_cheapest_at", lambda *a: 0.0)
    slow = plan.solve(prep, **kw)
    assert (fast[0], fast[2]) == (slow[0], slow[2])


def test_a_refused_read_comes_off_the_turn_of_the_context_that_made_it(make_turn):
    """Turns were matched by their place in the whole session, so with a subagent
    in between, a repeat came off some other context's turn."""
    from dataclasses import replace

    from adder.core.trace import Session
    from adder.evaluate.replay.plan import prepare

    def side(n, ctx):
        return replace(make_turn(read=ctx, sidechain=True, minutes=n, msg_id=f"m{n}"),
                       agent_id="a1")

    turns = [make_turn(read=20_000, minutes=0, msg_id="m0"), side(1, 10_000),
             side(2, 19_000), make_turn(read=30_000, minutes=3, msg_id="m3")]
    ((_, _, steps),) = prepare({"s": Session("s", "proj", turns)},
                               dups={("s", "m0"): 500, ("s:a1", "m1"): 700})
    assert [st.dup for st in steps] == [0, 0, 700, 500]


def test_a_turn_with_no_price_does_not_move_later_repeats(write_jsonl, tmp_path):
    """Repeats were matched by counting turns, and the replay does not count
    the ones it cannot price: each one moved every later repeat along."""
    from adder.core.trace import load_sessions
    from adder.evaluate.replay.plan import prepare
    from adder.measure.window.reread import avoidable_by_turn, scan

    text = "\n".join(f"line {i} of a file long enough to tell" for i in range(400))
    recs = []
    for i, model in enumerate(["claude-opus-5", "<synthetic>", "nope-1"]
                              + ["claude-opus-5"] * 4):
        ctx = 20_000 + 6_000 * i
        reads = [] if model == "<synthetic>" else [
            {"type": "tool_use", "id": f"u{i}", "name": "Read",
             "input": {"file_path": "/a.py" if i in (3, 4) else f"/{i}.py"}}]
        recs.append({"type": "assistant", "sessionId": "s",
                     "timestamp": f"2026-12-01T10:{i:02d}:00Z",
                     "message": {"id": f"m{i}", "model": model, "content": reads,
                                 "usage": {"input_tokens": 1, "output_tokens": 50,
                                           "cache_read_input_tokens": ctx}}})
        recs.append({"type": "user", "sessionId": "s",
                     "timestamp": f"2026-12-01T10:{i:02d}:30Z",
                     "message": {"content": [{"type": "tool_result", "tool_use_id": f"u{i}",
                                              "content": text if i in (3, 4) else f"{i}"}]}})
    root = write_jsonl(recs, into=tmp_path / "proj")
    sessions = load_sessions(root, use_cache=False)
    ((_, _, steps),) = prepare(sessions, dups=avoidable_by_turn(scan(root)))
    ids = [t.msg_id for t in sessions["s"].turns]
    assert [m for m, st in zip(ids, steps, strict=True) if st.dup] == ["m5"]


class TestTodaysClaudeCode:
    """The baseline a saving is measured against: contexts older versions let
    run to 967K stop near 400K now, and adder gets no credit for that."""

    def _sess(self, make_turn, adms, *, base=20_000, model="claude-opus-5-5", drops=(), agent=""):
        """One context growing by `adms`, back to 93K before each turn in `drops`."""
        s, ctx = Session("s", "p"), base
        for i, a in enumerate(adms):
            ctx = 93_000 if i in drops else ctx + a
            s.turns.append(make_turn(model=model, session="s", project="p", minutes=i,
                                     sidechain=bool(agent), read=ctx - a if i not in drops else 0,
                                     write=a if i not in drops else ctx, out=400))
            s.turns[-1].agent_id = agent
            s.turns[-1].compacted = f"c{i}" if i in drops else ""
        return {"s": s}

    @staticmethod
    def _by_hand(adms, base=20_000):
        """Opus 5.5 with 5m writes, straight from the rules in `replay`."""
        ctx, cost = base, 0.0
        for i, a in enumerate(adms):
            if ctx + a > 367_000 and ctx > 120_000:
                cost += ctx * 0.2 + 8_000 * 20 + 120_000 * 5
                ctx = 120_000
            ctx += a
            carried = ctx - a if i else base
            cost += carried * 0.2 + a * 5 + 400 * 20
        return cost / 1e6

    def _today(self, s, regime=None, **kw):
        return replay(as_today(prepare(s), s), regime or Regime(), **kw)

    @pytest.mark.parametrize("adms", [
        [0] + [3_000] * 600,
        ([0] + [1_000] * 24 + [50_000]) * 30,             # a big read crosses the limit
    ])
    def test_the_total_matches_one_worked_by_hand(self, make_turn, adms):
        s = self._sess(make_turn, adms)
        r = self._today(s)
        assert r.compactions >= 5
        # The replay scales the whole read, this turn's own admission included,
        # which is up to 0.5% more than the exact split here.
        assert r.total == pytest.approx(self._by_hand(adms), rel=0.01)
        assert r.total < replay(prepare(s), Regime()).total

    def test_a_slimmer_regime_fills_up_later_not_at_the_same_turns(self, make_turn):
        """Compactions placed on the full history shrank this one too: 1.83x for 1.29x."""
        full = self._sess(make_turn, [0] + [3_000] * 1_500)
        slim = self._sess(make_turn, [0] + [1_500] * 1_500)
        got = self._today(full, Regime(tool_discipline=0.5), output_share=0.0)
        assert got.total == pytest.approx(self._today(slim).total, rel=0.01)
        assert got.compactions == self._today(slim).compactions

    def test_a_session_resumed_over_the_limit_costs_less_than_it_did(self, make_turn):
        s = self._sess(make_turn, [0] + [1_000] * 200, base=500_000)
        r = self._today(s)
        assert r.compactions == 1
        assert r.total < replay(prepare(s), Regime()).total
        # And a restart opens at a fresh size, not at the resumed one.
        assert self._today(s, Regime(split_turns=27)).total < r.total

    def test_a_recorded_compaction_moves_to_where_it_would_happen_now(self, make_turn):
        """Applying both cut a context to 14K that had opened at 20K."""
        adms = [0] + [3_000] * 900
        late = self._sess(make_turn, adms, drops=(316, 608))
        never = self._sess(make_turn, adms)
        assert self._today(late).total == pytest.approx(self._today(never).total, rel=0.04)

    @pytest.mark.parametrize("every", [40, 70, 100])
    def test_a_compaction_below_the_limit_stays_where_it_was(self, make_turn, every):
        """Moving these too let the context grow to 367K, and made the baseline
        cost up to half as much again as the bill."""
        drops = tuple(range(every, 600, every))
        s = self._sess(make_turn, [0] + [2_500] * 599, drops=drops)
        assert max(t.context for t in s["s"].turns) < 367_000
        r = self._today(s)
        assert r.compactions == 0
        assert r.total == pytest.approx(replay(s, Regime()).total)

    def test_a_kept_compaction_leaves_a_size_and_not_a_share(self, make_turn):
        """A context already half as big is cut to the same 93K, or not at all."""
        s = self._sess(make_turn, [0] + [3_000] * 200, drops=(100,))
        slim = self._today(s, Regime(tool_discipline=0.9), output_share=0.0)
        # 20K + 199 admissions of 300, read every turn: never near 93K, never cut.
        reads = sum(20_000 + 300 * i for i in range(201))
        assert slim.main_input > reads * 0.2 / 1e6 * 0.95

    def test_a_compaction_with_nothing_to_cut_is_not_paid_for(self, make_turn):
        """A restart had already emptied the context, and the rebuild was charged."""
        r = Regime(split_turns=40)
        adms = [0] + [2_000] * 599
        kept = self._today(self._sess(make_turn, adms, drops=tuple(range(50, 600, 50))), r)
        assert kept.total == pytest.approx(self._today(self._sess(make_turn, adms), r).total,
                                           rel=0.06)

    def test_nothing_is_delegated_for_turns_past_a_kept_compaction(self, make_turn):
        """One that drops less than half ends the carry too."""
        drops = tuple(range(20, 600, 20))
        s = self._sess(make_turn, [0] + [3_000] * 599, drops=drops, base=90_000)
        r = Regime(delegate_above=2_000)
        assert self._today(s, r).total <= self._today(s).total * 1.001

    @pytest.mark.parametrize("ran, to", [("claude-opus-4-6", "claude-sonnet-5-6"),
                                         ("claude-opus-5-5", "claude-sonnet-4-6")])
    def test_a_moved_session_compacts_as_its_new_model_does(self, make_turn, ran, to):
        adms = [0] + [2_000] * 450
        got = self._today(self._sess(make_turn, adms, model=ran),
                          Regime(session_model=to, session_rework=0.0))
        assert got.total == pytest.approx(
            self._today(self._sess(make_turn, adms, model=to)).total, rel=0.02)

    @pytest.mark.parametrize("at", [369_000, 380_000, 398_000])
    def test_the_refill_on_record_is_not_charged_again(self, make_turn, at):
        """The replay compacts first, at 367K, and added 27K the turns already held."""
        n = (at - 20_000) // 3_000 + 1
        s = self._sess(make_turn, [0] + [3_000] * (n + 60), drops=(n,))
        r = self._today(s)
        assert r.compactions == 1
        # Its own read and summary, which no turn on record holds, and the write.
        own = (at * 0.2 + 8_000 * 20) / 1e6
        assert r.total <= replay(s, Regime()).total + own + 0.05

    @pytest.mark.parametrize("prefix", [None, 20_000])
    def test_a_restart_costs_half_on_a_model_at_half_the_price(self, make_turn, prefix):
        """It re-priced the whole 400K the session had been resumed with."""
        s = self._sess(make_turn, [0] + [1_000] * 200, base=400_000)
        r = Regime(split_turns=20, prefix_tokens=prefix)
        cheap = replace(r, session_model="claude-sonnet-5-6", session_rework=0.0)
        own = self._today(s, r)
        assert self._today(s, cheap).restart == pytest.approx(own.restart / 2, rel=0.02)

    @pytest.mark.parametrize("side", ["", "a"])
    def test_a_turn_too_big_for_the_cheap_model_still_compacts(self, make_turn, side):
        s = self._sess(make_turn, [0] + [2_000] * 450, agent=side)
        r = Regime(session_model="claude-haiku-4-5", subagent_model="claude-haiku-4-5",
                   session_rework=0.0, p_fail=0.0)
        got = self._today(s, r)
        assert got.compactions >= 1 and got.total <= self._today(s).total * (1 + 1e-9)

    @pytest.mark.parametrize("base", [110_000, 150_000, 400_000])
    def test_trimming_the_prefix_of_a_resumed_session_leaves_something(self, make_turn, base):
        """The trim came off a size the restart no longer opened at: -$7.08."""
        s = self._sess(make_turn, [0] + [1_000] * 200, base=base)
        r = Regime(split_turns=20, prefix_tokens=20_000)
        fresh = self._today(self._sess(make_turn, [0] + [1_000] * 200, base=93_000), r)
        # Until its first restart it carries what it was resumed with, bar the
        # trimmed 73K. At 400K that is 307K more than a fresh one, for 20 turns.
        carried = 20 * (base - 93_000) * 0.2 / 1e6
        assert self._today(s, r).total == pytest.approx(fresh.total + carried, rel=0.03)

    @pytest.mark.parametrize("model", ["claude-opus-4-6", "claude-haiku-4-5", "kimi-k3"])
    def test_a_model_it_does_not_compact_early_is_left_as_it_ran(self, make_turn, model):
        s = self._sess(make_turn, [0] + [3_000] * 300, model=model)
        assert self._today(s).total == pytest.approx(replay(s, Regime()).total)

    def test_a_short_session_is_left_as_it_ran(self, make_turn):
        s = self._sess(make_turn, [0] + [3_000] * 50)
        assert self._today(s).total == pytest.approx(s["s"].cost)

    def test_a_subagent_compacts_on_its_own_context(self, make_turn):
        s = self._sess(make_turn, [0] + [3_000] * 50)
        s["s"].turns += self._sess(make_turn, [0] + [3_000] * 300, agent="a")["s"].turns
        r = self._today(s)
        assert r.compactions == 3 and r.agent_run < replay(s, Regime()).agent_run

    def test_no_regime_on_the_grid_gets_under_its_floor(self, make_turn):
        now = as_today(prepare(s := self._sess(make_turn, [0] + [5_000] * 700)), s)
        for r in (Regime(), Regime(split_turns=50), Regime(tool_discipline=0.6),
                  Regime(delegate_above=2_000), frontier()):
            assert replay(now, r, floor=True).total <= replay(now, r).total * (1 + 1e-9)


class TestRestartOnAColdReturn:
    """`--pause-cold`, if the person starts fresh every time they are asked."""

    def _session(self, make_session, *, gap_minutes=180, cold=True, typed=True,
                 compacted=""):
        sess = make_session(80, base=20_000, growth=5_000, model="claude-opus-5-6")
        for i, t in enumerate(sess.turns):
            late = gap_minutes if i >= 40 else 0
            sess.turns[i] = replace(t, ts=(t.when + timedelta(minutes=late)).isoformat())
        if cold:
            t = sess.turns[40]
            sess.turns[40] = replace(t, cache_read=0, cache_write=t.cache_read + t.cache_write)
        sess.turns[40] = replace(sess.turns[40], typed=typed, compacted=compacted)
        return {"s": sess}

    def test_one_restart_and_it_saves_the_rebuild(self, make_session):
        s = self._session(make_session)
        was = replay(s, Regime())
        now = replay(s, Regime(restart_cold=100_000, handoff_tokens=2_000))
        assert (was.restarts, now.restarts) == (0, 1)
        rebuild = s["s"].turns[40].cache_write_cost()
        assert now.restart > 0 and now.total < was.total - 0.8 * rebuild
        assert now.main_out == pytest.approx(was.main_out)

    @pytest.mark.parametrize("kw", [
        {"gap_minutes": 40}, {"cold": False},
        # A build that ran for hours, and a conversation Claude Code compacted meanwhile.
        {"typed": False}, {"compacted": "c1"}])
    def test_only_where_the_hook_would_hold(self, make_session, kw):
        s = self._session(make_session, **kw)
        assert replay(s, Regime(restart_cold=100_000)).restarts == 0

    @pytest.mark.parametrize("every,restarts", [(38, 2), (41, 1), (30, 2)])
    def test_the_cadence_counts_from_the_last_restart(self, make_session, every, restarts):
        """Cold at turn 40 of 80. At a cadence of 41 it restarted again one turn later.

        At 38 it goes at 38 and 76, and at 30 at 30 and 60: by turn 40 both contexts
        are too small to count as a cold return.
        """
        s = self._session(make_session)
        assert replay(s, Regime(split_turns=every, restart_cold=100_000)).restarts == restarts

    def test_not_under_the_size(self, make_session):
        s = self._session(make_session)
        assert replay(s, Regime(restart_cold=400_000)).restarts == 0


def test_a_ladder_where_delegating_never_pays_delegates_nothing():
    """`recommended_threshold` says None for that, and the label formatted it."""
    steps = ladder(None)
    assert "never pays" in steps[1].label
    assert all(s.delegate_above is None for s in steps)
