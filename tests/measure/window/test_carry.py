"""The carry model, and the restart price it used to assume.

Scoped to the closed forms and to `restart_cost`: `optimal_split` assumed every
restart rebuilt the whole prefix, which `adder prefix` measures it does not.
An assumed `W` that is 3x too high is a `k*` that is 1.7x too long, and this is
where that is held down.
"""
from __future__ import annotations

import pytest

from adder.core.trace import Session, Turn
from adder.measure.window.carry import Carry, delegate_threshold, measured_read_mult, optimal_split
from adder.measure.window.prefix import Opening, measure
from adder.pricing.prices import CACHE_READ_MULT, CACHE_WRITE_MULT

OPUS, HAIKU = "claude-opus-5", "claude-haiku-4-5"
FLOOR = 28_000


def _warm_session(sid, minute, n_turns=10, read=21_000, write=7_000):
    s = Session(sid, "proj")
    s.turns.append(Turn(sid, "proj", OPUS, 0, read, write, 300, 0, False,
                        ts=f"2026-08-14T10:{minute:02d}:00Z", ttl="1h"))
    ctx = read + write
    for i in range(1, n_turns):
        ctx += 1_000
        s.turns.append(Turn(sid, "proj", OPUS, 0, ctx, 0, 300, 0, False,
                            ts=f"2026-08-14T10:{minute:02d}:{i:02d}Z", ttl="1h"))
    return s


def _workload(n=8):
    return {f"s{i}": _warm_session(f"s{i}", i) for i in range(n)}


class TestRestartCost:
    def _k(self, *, growth=960, read_mult=0.115, **kw):
        k, _saving, _why = optimal_split(model=OPUS, floor_tokens=FLOOR,
                                         growth=growth, read_mult=read_mult, **kw)
        return k

    def test_the_default_is_still_the_cold_rebuild(self):
        """No measurement means the pessimistic assumption, unchanged."""
        r, w = 5.0, CACHE_WRITE_MULT["5m"]
        cold = (FLOOR + 2_000) * w * r / 1e6
        assert self._k() == self._k(restart_cost=cold)

    def test_a_measured_restart_shortens_the_cycle(self):
        op = measure(_workload())
        assert self._k(restart_cost=op.cost(OPUS, handoff_tokens=2_000)) < self._k()

    def test_the_cycle_moves_as_the_square_root_of_the_price(self):
        base = 0.30
        assert self._k(restart_cost=base) / self._k(restart_cost=base / 4) == \
            pytest.approx(2.0, rel=0.05)

    def test_a_free_restart_does_not_divide_by_zero(self):
        assert self._k(restart_cost=0.0) >= 1

    def test_the_explanation_says_which_one_it_used(self):
        _, _, assumed = optimal_split(model=OPUS, floor_tokens=FLOOR)
        _, _, given = optimal_split(model=OPUS, floor_tokens=FLOOR, restart_cost=0.1)
        assert "rewrites" in assumed
        assert "re-opening costs" in given

    def test_growth_and_multiplier_can_be_overridden_together(self):
        """A caller holding a measurement should not have to build a Carry to use it."""
        assert self._k(growth=10_000) < self._k(growth=100), (
            "a context filling faster is worth restarting sooner")


class TestCarryModel:
    def test_the_realized_multiplier_is_read_off_the_turns(self):
        """A fully warm workload realizes the cache-read multiplier and no more."""
        sessions = _workload()
        assert measured_read_mult(sessions, min_turns=2) == pytest.approx(
            CACHE_READ_MULT, abs=0.02)

    def test_a_workload_that_keeps_missing_realizes_more_than_the_read_rate(self):
        s = Session("s", "proj")
        for _ in range(30):
            s.turns.append(Turn("s", "proj", OPUS, 0, 10_000, 90_000, 300, 0, False))
        assert measured_read_mult({"s": s}, min_turns=2) > CACHE_READ_MULT

    def test_too_little_data_falls_back_to_the_prior(self):
        assert not Carry.measure({"s": _warm_session("s", 0)}).measured

    @pytest.mark.parametrize('model,limit', [
        ("claude-opus-5-6", 367_000), ("claude-opus-4-6", 967_000),
        ("claude-haiku-4-5", 167_000)])
    def test_today_compacts_where_claude_code_does(self, model, limit):
        c = Carry.today(model, growth=1_000)
        assert c.context_limit == limit and not c.measured
        assert c.expected_reads(10_000) < limit / 1_000 * 1.5
        assert c.mult_for(model) == pytest.approx(Carry().mult_for(model))
        assert Carry.today(model, read_mult=0.4).read_mult == 0.4
        slow = Carry.today(model, growth=100)            # it takes longer to fill
        assert slow.expected_reads(10_000) > 5 * c.expected_reads(10_000)

    @pytest.mark.parametrize('model,limit', [("deepseek-v3", 0), ("gpt-4", 4_096)])
    def test_a_window_unknown_or_tiny_is_not_a_compaction_every_turn(self, model, limit):
        """0 less the margin came out negative, and every read as nearly free."""
        c = Carry.today(model)
        assert c.context_limit == limit
        assert c.expected_reads(830) == (830 if not limit else pytest.approx(5, abs=3))

    def test_a_window_the_user_set_is_the_one_used(self):
        limit = "claude-opus-5-6"
        assert Carry.today(limit, window=280_000).context_limit == 247_000
        assert Carry.today(limit, window=5_000_000).context_limit == 967_000
        # Too big for 280K, so that is not in force; it still fits the default.
        assert Carry.today(limit, window=280_000, context_tokens=300_000).context_limit == 367_000
        assert Carry.today(limit, window=280_000, context_tokens=260_000).context_limit == 247_000
        assert Carry.today(limit, context_tokens=600_000).context_limit == 967_000

    @pytest.mark.parametrize('floor', [366_000, 380_000])
    def test_a_floor_at_the_limit_is_not_compacted_every_turn(self, floor):
        """$1,582 over 830 turns, where reading the context alone is $61."""
        m = "claude-opus-5-6"
        c = Carry.today(m, read_mult=0.05)
        reads = c.path_cost(floor, 830, m, growth=0)
        assert reads < c.path_cost(floor, 830, m, growth=900, floor=floor) < 2 * reads

    def test_expected_reads_without_compaction_is_the_horizon(self):
        assert Carry.default().expected_reads(400) == 400

    def test_compaction_takes_reads_off_the_horizon(self):
        c = Carry(compact_every=50, growth=1_000, survival=0.3, source="measured")
        assert c.expected_reads(400) < 400


class TestDelegateThreshold:
    def test_a_longer_horizon_lowers_the_threshold(self):
        near, _ = delegate_threshold(main_model=OPUS, sub_model=HAIKU,
                                     remaining_turns=10)
        far, _ = delegate_threshold(main_model=OPUS, sub_model=HAIKU,
                                    remaining_turns=1_000)
        assert far < near, "more re-reads to avoid means delegating sooner"

    def test_delegating_to_the_same_model_stops_paying_at_a_short_horizon(self):
        """With no re-reads to avoid, the summary and the brief are all that is left."""
        x, why = delegate_threshold(main_model=OPUS, sub_model=OPUS,
                                    remaining_turns=0)
        assert x == float("inf")
        assert "never pays" in why

    def test_a_cheaper_subagent_still_pays_even_with_no_re_reads(self):
        """Admitting at 1.25x beats reading on Haiku at 1.0x before any carry."""
        x, _ = delegate_threshold(main_model=OPUS, sub_model=HAIKU,
                                  remaining_turns=0)
        assert 0 < x < float("inf")


class TestPrefixInterop:
    def test_the_prior_opening_reproduces_the_old_assumption(self):
        """`Opening.default()` is the cold rebuild, so it must not change `k*`."""
        prior = Opening.default()
        k_assumed, _, _ = optimal_split(model=OPUS, floor_tokens=prior.floor_tokens,
                                        handoff_tokens=0, ttl="5m")
        k_prior, _, _ = optimal_split(
            model=OPUS, floor_tokens=prior.floor_tokens, handoff_tokens=0, ttl="5m",
            restart_cost=prior.cost(OPUS, ttl="5m"))
        assert k_assumed == k_prior


# --- read-only reports and the `cache` setting ------------------------------
# Counted as files under an isolated HOME, so the test asserts what a user
# would see on disk rather than which argument reached the reader.

def _write_corpus(root, *, sessions: int = 2, turns: int = 3) -> None:
    import json

    for s in range(sessions):
        lines = [{
            "type": "assistant", "sessionId": f"s{s}",
            "timestamp": f"2026-08-0{s + 1}T10:{i:02d}:00Z",
            "message": {"id": f"m{s}-{i}", "model": "claude-opus-5",
                        "usage": {"input_tokens": 5,
                                  "cache_read_input_tokens": 1_000 * (i + 1),
                                  "output_tokens": 50},
                        "content": []}} for i in range(turns)]
        d = root / f"-w-{s}"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"s{s}.jsonl").write_text("\n".join(json.dumps(r) for r in lines))


def _written(home) -> set[str]:
    return {p.name for p in home.rglob("*") if p.is_file()} - {"adder.json"}


def _cache(home, on: bool) -> None:
    import json

    (home / "adder.json").write_text(json.dumps({"cache": on}))


class TestCarryReportIsReadOnly:
    """`carry` fitted its horizon through `horizon.load`, which stores
    `.adder-horizon.json`: a write from a report CLAUDE.md lists as read-only,
    made even with `cache` set to false."""

    def test_writes_nothing_with_cache_off(self, isolated_home, tmp_path, capsys):
        from adder.measure.window.carry import main

        # Long enough that the old path had lengths to store.
        root = tmp_path / "long"
        _write_corpus(root, sessions=2, turns=6)
        _cache(isolated_home, False)
        assert main([str(root)]) == 0
        assert _written(isolated_home) == set()


class TestCarrySaysWhyItIsThePrior:
    """"no local transcripts" was printed for a directory full of transcripts
    too short to fit from, which tells the reader to fix the wrong thing."""

    def test_short_sessions_are_not_called_missing(self, make_sessions):
        few = Carry.measure(make_sessions(n=2, n_turns=5))
        assert "too few sessions (n=0 of 2, need >=3 of >=20 turns)" in few.describe()
        assert "no local transcripts" not in few.describe()
        assert "no local transcripts" in Carry.measure({}).describe()

    def test_report_counts_what_is_on_record(self, isolated_home, tmp_path, capsys):
        from adder.measure.window.carry import main

        root = tmp_path / "short"
        _write_corpus(root)
        assert main([str(root)]) == 0
        out = capsys.readouterr().out
        assert "0 sessions on record" not in out
        assert "too few sessions (n=0 of 2, need >=5 of >=5 turns)" in out


def test_with_no_history_it_is_the_models_published_rate():
    """The 0.10x prior charged twice the published read rate on Opus 5.6."""
    c = Carry.default()
    assert c.mult_for("claude-opus-5-6") == pytest.approx(0.05)
    assert c.mult_for("claude-opus-5") == pytest.approx(0.10)
    assert c.mult_for("claude-fable-5-2") == pytest.approx(0.025)


def test_the_measured_excess_is_what_carries_over():
    c = Carry(read_mult=0.18, baseline_read_mult=0.10, source="measured")
    assert c.mult_for("claude-opus-5") == pytest.approx(0.18)
    assert c.mult_for("claude-opus-5-6") == pytest.approx(0.13)


def test_a_fit_on_a_single_model_is_unchanged_for_it(make_sessions):
    sessions = make_sessions(4, 60, model="claude-opus-5-6", write=3_000)
    c = Carry.measure(sessions)
    assert c.measured
    assert c.baseline_read_mult == pytest.approx(0.05)
    assert c.mult_for("claude-opus-5-6") == pytest.approx(c.read_mult)


def test_admitting_a_token_uses_it():
    cost = Carry.default().token_cost(10_000, "claude-opus-5-6", 100, ttl="5m")
    assert cost == pytest.approx(10_000 * (5.0 + 0.20 * 100) / 1e6)


class TestMeanContext:
    def test_it_is_the_average_of_the_sawtooth(self):
        from adder.measure.window.carry import mean_context

        ctx, seen = 50_000.0, []
        for _ in range(50_000):
            ctx = ctx + 100 if ctx + 100 <= 300_000 else 60_000.0
            seen.append(ctx)
        got = mean_context(50_000, floor=50_000, growth=100, limit=300_000, survival=0.2)
        assert got == pytest.approx(sum(seen) / len(seen), rel=0.01)

    def test_the_first_climb_starts_at_the_floor(self):
        from adder.measure.window.carry import mean_context

        # Nine turns averaging 550, then nine averaging 750.
        assert mean_context(18, floor=100, growth=100, limit=1_000, survival=0.5) == 650

    def test_with_no_compaction_it_is_the_line(self):
        from adder.measure.window.carry import mean_context

        for limit in (0, 10_000_000):
            assert mean_context(100, floor=10, growth=2, limit=limit, survival=0.2) == 111

    def test_the_split_saving_uses_it(self):
        from dataclasses import replace

        c = Carry.default()
        saved = [optimal_split(model=OPUS, floor_tokens=FLOOR, observed_turns=1_000, growth=1_000,
                               carry=replace(c, context_limit=n, survival=0.2))[:2]
                 for n in (0, 300_000)]
        assert saved[0][0] == saved[1][0] and saved[1][1] < 0.5 * saved[0][1]
