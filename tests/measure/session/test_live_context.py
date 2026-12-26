"""The mid-session context decision: carry on, compact, or restart.

These are the only numbers in the tool that are consumed while the decision is
still available, so the bar is different from a report's: a wrong verdict here
throws away a working context. The tie rule -- carry on unless an alternative
is strictly positive -- is asserted directly, because both alternatives destroy
information that nothing in this repo prices.
"""

from __future__ import annotations

import json

import pytest

from adder.core.trace import Session
from adder.measure.session import live


@pytest.fixture
def report():
    def _make(**kw):
        base = {"turns": 100, "context": 300_000, "spent": 10.0, "per_turn": 0.1,
                "projected_remaining": 200, "projected_total": 30.0,
                "model": "claude-opus-5", "out_per_turn": 400, "ttl": "5m",
                "expected_remaining": 300.0, "read_mult": 0.10,
                "opening_cost": 0.13}
        base.update(kw)
        return live.LiveReport(**base)
    return _make


class TestCompactionNet:
    def test_a_long_horizon_makes_compacting_pay(self, report):
        assert report(expected_remaining=500).compaction_net() > 0

    def test_no_horizon_makes_compacting_a_loss(self, report):
        # Both terms: `carry_turns` falls back to the median when no mean is
        # given, so zeroing one of them is not a session with no future.
        assert report(expected_remaining=0,
                      projected_remaining=0).compaction_net() < 0

    def test_it_scales_with_the_context(self, report):
        big = report(context=800_000).compaction_net()
        small = report(context=80_000).compaction_net()
        assert big > small

    def test_a_worse_cache_makes_compacting_pay_sooner(self, report):
        assert (report(read_mult=0.5).compaction_net()
                > report(read_mult=0.1).compaction_net())

    def test_the_one_hour_ttl_makes_the_rebuild_dearer(self, report):
        assert report(ttl="1h").compaction_net() < report(ttl="5m").compaction_net()


OPUS_56 = {"model": "claude-opus-5-6", "growth": 900.0, "floor": 20_000}


class TestAgainstWalkingItTurnByTurn:
    """Freed tokens x turns credited a reset long after both contexts had been
    compacted to the same size: $4.38 for a compaction that lost $1.57."""

    def _walk(self, start, turns):
        total, ctx = 0.0, start
        for _ in range(turns):
            if ctx > 367_000:
                ctx = 93_000
                total += ctx * 5.0 / 1e6                # rebuilt at the write rate
            total += ctx * 4.0 * 0.10 / 1e6             # $4/M, re-read at 0.10x
            ctx += 900
        return total

    @pytest.mark.parametrize("context", [150_000, 300_000, 360_000, 367_100])
    @pytest.mark.parametrize("turns", [100, 830])
    def test_both_resets(self, report, context, turns):
        r = report(context=context, expected_remaining=turns, **OPUS_56)
        carry_on, after = self._walk(context, turns), min(context * 0.35, 93_000)
        assert r.restart_net() == pytest.approx(
            carry_on - self._walk(22_000, turns) - 0.13, abs=0.01)
        assert r.compaction_net() == pytest.approx(
            carry_on - self._walk(after, turns) - after * 5.0 / 1e6, abs=0.01)

    @pytest.mark.parametrize("context,turns,breakeven", [
        (150_000, 400, 99_000), (300_000, 830, 96_000), (360_000, 400, 85_000),
        (360_000, 830, 75_000)])                   # worked out apart from this code
    def test_the_brief_allowed_is_where_a_restart_stops_paying(
            self, report, context, turns, breakeven):
        """360K was allowed 257K, which lost $2.81."""
        r = report(context=context, expected_remaining=turns, read_mult=0.05,
                   opening_cost=22_000 * 5.0 / 1e6, **OPUS_56)
        most = r.brief_limit()

        def left(brief):
            return r.restart_net(handoff_tokens=brief) - max(0, brief - 2_000) * 5.0 / 1e6
        assert most == pytest.approx(breakeven, abs=1_500)
        assert left(most) > 0 >= left(most + 1_000)
        assert report(context=20_000, **OPUS_56).brief_limit() == 0

    @pytest.mark.parametrize("worth,verdict", [
        (1.6e-13, ("carry on", 0.0)), (0.004, ("carry on", 0.0)), (0.01, ("compact", 0.01))])
    def test_under_half_a_cent_is_not_advice(self, report, monkeypatch, worth, verdict):
        """Rounding noise came out as "compact, worth $0.00"."""
        monkeypatch.setattr(live.LiveReport, "compaction_net", lambda self, **k: worth)
        monkeypatch.setattr(live.LiveReport, "restart_net", lambda self, **k: -1.0)
        assert report(**OPUS_56).context_verdict() == verdict

    def test_a_compaction_stops_at_the_floor(self, report):
        kw = {**OPUS_56, "floor": 110_000}
        r = report(context=300_000, expected_remaining=3_000, opening_cost=0.6,
                   read_mult=0.05, **kw)
        assert r.context_verdict() == ("compact", pytest.approx(1.97, abs=0.05))

    def test_one_turn_past_the_limit_is_not_a_bigger_window(self, report):
        """It jumped from $6.87 to $46.95 between 366,900 and 367,100 tokens."""
        near, over = (report(context=c, expected_remaining=830, **OPUS_56)
                      for c in (366_900, 367_100))
        assert over.restart_net() == pytest.approx(near.restart_net(), rel=0.05)
        assert over.rereads == pytest.approx(near.rereads, rel=0.05)


class TestRestartNet:
    def test_a_large_context_and_long_horizon_favours_restarting(self, report):
        assert report(context=500_000, expected_remaining=400).restart_net() > 0

    def test_a_context_at_the_handoff_size_has_nothing_to_free(self, report):
        assert report(context=2_000).restart_net() < 0

    def test_a_dearer_opening_makes_restarting_worse(self, report):
        assert (report(opening_cost=5.0).restart_net()
                < report(opening_cost=0.1).restart_net())

    def test_restarting_beats_compacting_at_a_large_context(self, report):
        r = report(context=600_000, expected_remaining=400)
        assert r.restart_net() > r.compaction_net()


class TestVerdict:
    def test_a_short_session_is_told_to_carry_on(self, report):
        verdict, worth = report(context=40_000, expected_remaining=5).context_verdict()
        assert verdict == "carry on"
        assert worth == 0.0

    def test_a_long_full_session_is_told_to_act(self, report):
        verdict, worth = report(context=600_000,
                                expected_remaining=400).context_verdict()
        assert verdict in ("compact", "restart")
        assert worth > 0

    def test_the_worth_is_the_better_of_the_two(self, report):
        r = report(context=600_000, expected_remaining=400)
        _, worth = r.context_verdict()
        assert worth == pytest.approx(max(r.compaction_net(), r.restart_net()))


class TestDuplicateReads:
    def _transcript(self, tmp_path, n=2):
        recs = []
        for i in range(n):
            recs.append({"type": "assistant", "sessionId": "s",
                         "timestamp": f"2026-08-01T10:{i:02d}:00Z",
                         "message": {"id": f"m{i}", "model": "claude-opus-5",
                                     "usage": {"input_tokens": 1,
                                               "cache_read_input_tokens": 30_000,
                                               "cache_creation_input_tokens": 0,
                                               "output_tokens": 100},
                                     "content": [{"type": "tool_use", "id": f"u{i}",
                                                  "name": "Read",
                                                  "input": {"file_path": "/a.py"}}]}})
            recs.append({"type": "user", "sessionId": "s",
                         "message": {"content": [{"type": "tool_result",
                                                  "tool_use_id": f"u{i}",
                                                  "content": "x" * 4_000}]}})
        p = tmp_path / "s.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in recs))
        return p

    def test_a_repeated_read_is_found(self, tmp_path):
        ids, tokens = live.duplicate_reads(self._transcript(tmp_path, 2))
        assert ids == 1
        assert tokens > 0

    def test_a_single_read_is_not(self, tmp_path):
        assert live.duplicate_reads(self._transcript(tmp_path, 1)) == (0, 0)

    def test_no_transcript_is_survivable(self):
        assert live.duplicate_reads(None) == (0, 0)


class TestOpeningFromSession:
    def test_it_uses_the_sessions_own_first_turn(self, make_turn):
        from adder.measure.window.prefix import Opening

        s = Session("s", "p")
        s.turns = [make_turn(read=20_000, write=5_000, uncached=100)]
        op = Opening.from_session(s)
        assert op.measured
        assert op.floor_tokens == s.turns[0].context
        assert op.read_tokens == 20_000

    def test_an_empty_session_falls_back_to_the_prior(self):
        from adder.measure.window.prefix import Opening

        assert not Opening.from_session(Session("s", "p")).measured


class TestTheFloorIsNotFreed:
    """Neither a restart nor a compaction gets below the prompt the session
    started with. Ignoring it priced a restart of a 12.5K context on a 10K floor
    at $13 when about 500 tokens could be freed."""

    def test_a_restart_frees_only_what_is_above_floor_and_handoff(self, report):
        r = report(context=12_510, floor=10_010, expected_remaining=500, opening_cost=0.0)
        floorless = report(context=12_510, floor=0, expected_remaining=500, opening_cost=0.0)
        assert r.restart_net() < floorless.restart_net() / 10
        at_floor = report(context=10_000, floor=10_000, opening_cost=0.0)
        assert at_floor.restart_net() == 0.0

    def test_a_compaction_cannot_shrink_below_the_floor(self, report):
        r = report(context=12_510, floor=12_000, expected_remaining=500)
        assert r.compaction_net() < report(context=12_510, floor=0,
                                           expected_remaining=500).compaction_net()
        assert report(context=10_000, floor=10_000).compaction_net() <= 0

    def test_analyse_carries_the_sessions_floor(self, make_session):
        s = make_session(30, base=20_000, growth=2_000)
        assert live.analyse(s).floor == s.base_context > 0
