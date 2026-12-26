"""Savings estimator: the failure mode is silent over-claiming, so these tests
pin every figure to measured reality and check the levers compose correctly."""
from __future__ import annotations

import pytest

from adder.core.trace import Session, Turn
from adder.evaluate.claims.savings import (
    Estimate,
    _main_share,
    combine,
    delegation,
    explore_on_haiku,
    model_routing,
    splitting,
    terseness,
)
from adder.measure.spend.debt import decompose_read_cost

OPUS = "claude-opus-5"


def _sess(n_turns: int, out: int = 500, ctx_step: int = 5_000,
          base: int = 25_000, sidechain: bool = False) -> Session:
    s = Session("s", "p")
    for i in range(n_turns):
        s.turns.append(Turn("s", "p", OPUS, uncached_in=0,
                            cache_read=base + ctx_step * i, cache_write=0,
                            out=out, thinking=0, sidechain=sidechain))
    return s


class TestLeversAreBounded:
    @pytest.mark.parametrize("lever", [terseness, delegation, splitting])
    def test_no_lever_exceeds_the_pool_it_draws_from(self, lever):
        sessions = {"a": _sess(600)}
        _, _, pool = decompose_read_cost(sessions)
        e = lever(sessions)
        # generation savings sit outside the pool, so allow a small margin
        assert e.saving <= pool * 1.25

    def test_pool_fraction_is_a_fraction(self):
        sessions = {"a": _sess(600)}
        for lever in (terseness, delegation, splitting):
            f = lever(sessions).pool_fraction
            assert 0.0 <= f <= 1.0, f"{lever.__name__} -> {f}"

    def test_flat_session_offers_nothing_to_save(self):
        sessions = {"a": _sess(200, ctx_step=0)}
        assert terseness(sessions).pool_fraction == pytest.approx(0.3)
        assert splitting(sessions).saving == pytest.approx(0.0, abs=1e-6)


class TestComposition:
    def test_substitutes_do_not_add(self):
        """The central claim: summing them double-counts."""
        sessions = {"a": _sess(600)}
        _, _, pool = decompose_read_cost(sessions)
        levers = [terseness(sessions), delegation(sessions), splitting(sessions)]
        naive_sum = sum(e.saving for e in levers)
        pool_saving, _ = combine(pool, levers, [])
        assert pool_saving < naive_sum

    def test_combination_beats_the_single_best_lever(self):
        """...but max() is too conservative; they do compose."""
        sessions = {"a": _sess(600)}
        _, _, pool = decompose_read_cost(sessions)
        levers = [terseness(sessions), delegation(sessions), splitting(sessions)]
        pool_saving, _ = combine(pool, levers, [])
        assert pool_saving > max(e.saving for e in levers) * 0.95

    def test_combination_never_exceeds_the_pool(self):
        sessions = {"a": _sess(600)}
        _, _, pool = decompose_read_cost(sessions)
        aggressive = [terseness(sessions, reduction=0.9),
                      delegation(sessions, delegable_turns=0.9),
                      splitting(sessions, max_turns=10)]
        pool_saving, _ = combine(pool, aggressive, [])
        assert pool_saving <= pool * 1.001

    def test_no_levers_saves_nothing(self):
        assert combine(1000.0, [], []) == (0.0, 0.0)

    def test_the_combined_saving_never_exceeds_the_bill(self):
        """Terseness, effort, delegation and routing all re-price the same
        output, and adding them reported 167% of spend saved on one workload."""
        from adder.evaluate.claims.savings import Estimate

        big = [Estimate(f"g{i}", 0.0, "MODELLED", "", generation_saving=80.0)
               for i in range(3)]
        sep = [Estimate("route", 70.0, "MODELLED", "")]
        pool_saving, gen = combine(50.0, big, sep, total=100.0)
        assert pool_saving + gen <= 100.0

    def test_a_cheaper_model_saves_only_on_the_reads_still_there(self):
        """Against doing both to the records: cut the re-reads, then move what is left."""
        s = {"a": _sess(150, sidechain=True)}
        total = s["a"].cost
        _, _, pool = decompose_read_cost(s)
        cut = Estimate("cut", 0.4 * pool, "MODELLED", "", pool_fraction=0.4)
        said = sum(combine(pool, [cut], [explore_on_haiku(s)], total=total))

        floor = min(t.context for t in s["a"].turns)
        for t in s["a"].turns:
            t.cache_read = int(t.cache_read - 0.4 * max(0, t.context - floor))
        done = total - (s["a"].cost - explore_on_haiku(s).saving)
        whole = 0.4 * pool + explore_on_haiku({"a": _sess(150, sidechain=True)}).saving
        assert said <= done * 1.01
        assert whole > done * 1.05          # what counting both in full would say

    def test_splitting_the_conversation_leaves_the_subagents_saving_alone(self):
        """They share no dollars, so doing both saves what each does."""
        s = {"a": _sess(400, ctx_step=1_000)}
        s["a"].turns += _sess(150, sidechain=True).turns
        _, _, pool = decompose_read_cost(s)
        split, haiku = splitting(s), explore_on_haiku(s)
        share = _main_share(s, pool)
        assert split.saving > 0 and haiku.pool_overlap > 0 and 0 < share < 1
        got = sum(combine(pool, [split], [haiku], total=s["a"].cost, main_share=share))
        assert got == pytest.approx(split.saving + haiku.saving)

    def test_what_reaches_only_the_conversation_cannot_remove_more_than_it(self):
        only = Estimate("split", 0.0, "MODELLED", "", pool_fraction=0.9, main_only=True)
        assert combine(100.0, [only, only], [], main_share=0.5)[0] == pytest.approx(50.0)

    def test_composing_them_is_less_than_adding_them(self):
        from adder.evaluate.claims.savings import Estimate

        parts = [Estimate("a", 0.0, "MODELLED", "", generation_saving=10.0),
                 Estimate("b", 0.0, "MODELLED", "", generation_saving=10.0)]
        _, gen = combine(0.0, parts, [], total=100.0)
        assert gen == pytest.approx(100.0 * (1 - 0.9 * 0.9))


class TestEffortOnlyReachesTurnsAtThatEffort:
    """A turn already at medium cannot be moved from high to medium."""

    def test_turns_already_lower_are_not_credited(self):
        from adder.evaluate.claims.savings import effort_reduction

        s = _sess(200)
        full = effort_reduction({"a": s})
        for t in s.turns:
            t.effort = "medium"
        assert effort_reduction({"a": s}).saving == 0.0
        assert full.saving > 0.0

    def test_no_saving_still_says_how_much_ran_above_it(self):
        from adder.evaluate.claims.savings import effort_reduction

        s = _sess(200)
        for i, t in enumerate(s.turns):
            t.effort, t.out = ("medium", 1100) if i % 2 else ("xhigh", 1000)
        e = effort_reduction({"a": s})
        assert e.saving == 0.0 and "48% of output" in e.assumptions

    def test_every_level_above_it_counts(self):
        """Only `high` did, which was 2% of the output; 73% was at `xhigh`."""
        from adder.evaluate.claims.savings import effort_reduction

        s = _sess(200)
        high = effort_reduction({"a": s}).generation_saving
        for t in s.turns:
            t.effort = "xhigh"
        assert effort_reduction({"a": s}).generation_saving == pytest.approx(high * 0.6 / 0.4)


@pytest.mark.usefixtures("pinned_ladder")
class TestSeparateLevers:
    def test_model_routing_is_small_on_warm_contexts(self):
        """The original ask, quantified as the smallest lever."""
        sessions = {"a": _sess(500, ctx_step=1_000)}
        _, _, pool = decompose_read_cost(sessions)
        assert model_routing(sessions).saving < pool * 0.05

    def test_delegating_does_not_move_a_subagents_own_work(self):
        """It priced a quarter of the subagents' turns as moved to subagents again."""
        s = _sess(200)
        alone = delegation({"a": s})
        side = _sess(200, sidechain=True)
        for t in side.turns:
            t.agent_id = "x"
        s.turns += side.turns
        both = delegation({"a": s})
        assert alone.saving > 0
        assert both.saving == pytest.approx(alone.saving)
        assert 0 < both.pool_fraction < alone.pool_fraction

    def test_no_turn_is_in_both_model_rows(self):
        """Subagents' turns were priced as downgraded here and moved to Haiku there."""
        s = _sess(200, out=20_000, ctx_step=0)
        alone = model_routing({"a": s})
        side = _sess(200, out=20_000, ctx_step=0, sidechain=True)
        assert alone.saving > 0 and explore_on_haiku({"a": side}).saving > 0
        assert model_routing({"a": side}).saving == 0
        s.turns += side.turns
        assert model_routing({"a": s}).saving == pytest.approx(alone.saving)

    def test_explore_savings_need_subagents(self):
        assert explore_on_haiku({"a": _sess(50)}).saving == pytest.approx(0.0)

    def test_explore_savings_when_subagents_exist(self):
        e = explore_on_haiku({"a": _sess(50, ctx_step=1_000, sidechain=True)})
        assert e.saving > 0 and e.confidence == "MODELLED"

    def test_a_subagent_the_cheap_tier_cannot_hold_is_not_counted(self):
        """Context gates feasibility before price: 270K does not fit in 200K."""
        e = explore_on_haiku({"a": _sess(50, sidechain=True)}, cheap="claude-haiku-4-5")
        assert e.saving == 0.0
        assert "1 runs excluded" in e.basis

    def test_one_turn_over_the_limit_takes_the_whole_run_out(self):
        """A run cannot change model half-way, so it is priced whole or not at all."""
        fits = _sess(10, ctx_step=1_000, sidechain=True)
        grows = _sess(50, sidechain=True)
        for t in fits.turns:
            t.agent_id = "small"
        for t in grows.turns:
            t.agent_id = "big"
        s = Session("s", "p")
        s.turns = fits.turns + grows.turns
        both = explore_on_haiku({"s": s}, cheap="claude-haiku-4-5")
        alone = explore_on_haiku({"s": fits}, cheap="claude-haiku-4-5")
        assert alone.saving > 0
        assert both.saving == pytest.approx(alone.saving)


class TestConfidenceLabelling:
    def test_tiers_are_distinguished(self):
        sessions = {"a": _sess(100, sidechain=True)}
        # It assumes the cheap model gets the work right, so it is not a measurement.
        assert explore_on_haiku(sessions).confidence == "MODELLED"
        assert "same turns" in explore_on_haiku(sessions).assumptions
        assert terseness(sessions).confidence == "ATTRIBUTED"
        assert delegation(sessions).confidence == "MODELLED"

    def test_modelled_estimates_state_assumptions(self):
        sessions = {"a": _sess(100)}
        for e in (delegation(sessions), splitting(sessions), model_routing(sessions)):
            assert e.assumptions, f"{e.lever} must state its assumptions"


class TestContextLevers:
    """The two levers added with the context family, and where each belongs."""

    def test_compaction_is_a_substitute_not_an_addition(self, make_sessions):
        from adder.evaluate.claims.savings import levers

        pool, _separate = levers(make_sessions(3, 60))
        names = [e.lever for e in pool]
        assert any("Compact sessions" in n for n in names), names

    def test_memory_trim_is_separate_from_the_pool(self, make_sessions):
        from adder.evaluate.claims.savings import levers

        pool, separate = levers(make_sessions(3, 60))
        assert any("resident memory" in e.lever for e in separate)
        assert not any("resident memory" in e.lever for e in pool)

    def test_compaction_saving_is_never_negative(self, make_sessions):
        from adder.evaluate.claims.savings import compaction_discipline

        assert compaction_discipline(make_sessions(3, 60)).saving >= 0

    def test_compaction_pool_fraction_is_a_share(self, make_sessions):
        from adder.evaluate.claims.savings import compaction_discipline

        e = compaction_discipline(make_sessions(3, 60))
        assert 0.0 <= e.pool_fraction <= 1.0

    def test_memory_trim_counts_only_what_is_recoverable(self, tmp_path,
                                                         make_sessions):
        from adder.evaluate.claims.savings import memory_trim

        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "CLAUDE.md").write_text("a real instruction file\n" * 200)
        # Nothing duplicated and nothing over-long: a whole instruction file is
        # not a saving just because it is large.
        assert memory_trim(make_sessions(3, 60), repo).saving == 0.0


class TestSplittingModelsTheMainChain:
    """Where you restart a session says nothing about a subagent's window.

    `splitting` counted every turn, so a session that was 71% subagent turns
    entered the model at 3.5x its real conversational length, and it took the
    cache-read rate for the whole session from `turns[0]` -- a subagent turn in
    two of the 37 long sessions here, which priced their entire span at the
    subagent's model.
    """

    @staticmethod
    def _turn(ctx, *, side=False, model="claude-opus-5"):
        return Turn("s", "p", model, uncached_in=0, cache_read=ctx, cache_write=0,
                    out=10, thinking=0, sidechain=side, ts="2026-08-10T12:00:00Z")

    def _session(self, n_main, n_side=0, *, side_model="claude-haiku-4-5"):
        s = Session("s", "p")
        # a subagent turn first, which is what set the rate for everything
        s.turns = [self._turn(3_000, side=True, model=side_model)
                   for _ in range(n_side)]
        s.turns += [self._turn(50_000 + 200 * i) for i in range(n_main)]
        return {"s": s}

    def test_a_session_short_on_the_main_chain_is_not_split(self):
        """310 turns, but only 100 of them are the conversation."""
        got = splitting(self._session(100, n_side=210), max_turns=300)
        assert got.saving == 0.0

    def test_a_genuinely_long_session_still_counts(self):
        got = splitting(self._session(400), max_turns=300)
        assert got.saving > 0

    def test_subagent_turns_do_not_change_the_estimate(self):
        """They are the same conversation either way."""
        without = splitting(self._session(400), max_turns=300).saving
        with_side = splitting(self._session(400, n_side=50), max_turns=300).saving
        assert with_side == pytest.approx(without)

    def test_the_rate_does_not_come_from_a_subagent_turn(self):
        """Haiku reads at a fifth of Opus; taking its rate would shrink this."""
        cheap_first = splitting(self._session(400, n_side=1,
                                              side_model="claude-haiku-4-5"),
                                max_turns=300).saving
        plain = splitting(self._session(400), max_turns=300).saving
        assert cheap_first == pytest.approx(plain)


class TestTheDuplicateReadLever:
    """The lever that reached the ranking last, and only because it had been
    measuring zero.

    `doctor` had ranked re-reads third at stake while `savings` listed no such
    lever and `bench` had no such rung, so the two commands someone runs to
    decide whether to install still priced it at nothing.
    """

    def _corpus(self, tmp_path, results):
        import json

        d = tmp_path / "proj"
        d.mkdir(parents=True, exist_ok=True)
        recs, ctx = [], 20_000
        for i, (cmd, out) in enumerate(results):
            ctx += len(out) // 4 + 300
            recs.append({
                "type": "assistant", "sessionId": "s", "cwd": "/repo",
                "timestamp": f"2026-08-01T10:{i:02d}:00Z",
                "message": {"id": f"m{i}", "model": OPUS,
                            "usage": {"input_tokens": 1, "cache_read_input_tokens": ctx,
                                      "cache_creation_input_tokens": 2_000,
                                      "output_tokens": 300},
                            "content": [{"type": "tool_use", "id": f"u{i}",
                                         "name": "Bash", "input": {"command": cmd}}]}})
            recs.append({
                "type": "user", "sessionId": "s", "cwd": "/repo",
                "timestamp": f"2026-08-01T10:{i:02d}:30Z",
                "message": {"content": [{"type": "tool_result",
                                         "tool_use_id": f"u{i}", "content": out}]}})
        (d / "s.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
        return tmp_path

    def test_a_shell_re_read_is_priced(self, tmp_path):
        from adder.core.trace import load_sessions
        from adder.evaluate.claims.savings import duplicate_reads

        big = "x" * 40_000
        root = self._corpus(tmp_path, [("cat /a.py", big)] * 3)
        sessions = load_sessions(root)
        e = duplicate_reads(sessions, root)
        assert e.saving > 0 and 0.0 <= e.pool_fraction <= 1.0
        assert "already in context" in e.lever

    def test_a_corpus_with_no_repeats_prices_nothing(self, tmp_path):
        from adder.core.trace import load_sessions
        from adder.evaluate.claims.savings import duplicate_reads

        root = self._corpus(tmp_path, [(f"cat /{i}.py", "x" * 40_000) for i in range(4)])
        assert duplicate_reads(load_sessions(root), root).saving == 0

    def test_it_is_in_the_pool_not_beside_it(self, tmp_path):
        """A substitute for tool-output discipline: piping the same command
        through `head` removes the duplicate too, so adding them would count
        one saving twice."""
        from adder.core.trace import load_sessions
        from adder.evaluate.claims.savings import levers

        root = self._corpus(tmp_path, [("cat /a.py", "x" * 40_000)] * 3)
        pool, separate = levers(load_sessions(root), root)
        assert any("already in context" in e.lever for e in pool)
        assert not any("already in context" in e.lever for e in separate)
