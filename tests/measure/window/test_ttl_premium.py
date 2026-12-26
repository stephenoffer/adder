"""The cost of moving 5m writes to 1h is priced off the 5m writes.

`ttl_recommendation` charged the switch at `write_cost / total_written` -- a
blend across both TTL buckets. The 1h tokens in that blend already pay the 2.00x
premium, so the blended rate is above what the 5m tokens actually paid, and the
premium of switching them came out too high. The bias grows with the share
already on 1h, which is backwards: those are the workloads with the least left
to convert and the least reason to be discouraged from converting it.

Priced off `ttl_write_cost["5m"]` instead, which is what that population paid.
"""
from __future__ import annotations

import pytest

from adder.core.trace import Session, Turn
from adder.evaluate.doctor import check_cache
from adder.measure.window.cache import analyse, report, ttl_recommendation

OPUS = "claude-opus-5"


def _turn(ttl, i, *, write=200_000, read=10_000):
    return Turn("s", "p", OPUS, uncached_in=0, cache_read=read, cache_write=write,
                out=100, thinking=0, sidechain=False, ttl=ttl,
                ts=f"2026-08-10T{12 + i // 4:02d}:{(i * 10) % 60:02d}:00Z")


def _mixed_session(n_1h=8, n_5m=4):
    s = Session("s", "p")
    s.turns = ([_turn("1h", i) for i in range(n_1h)]
               + [_turn("5m", i) for i in range(n_1h, n_1h + n_5m)])
    return {"s": s}


class TestWriteSpendIsSplitByTtl:
    def test_both_buckets_are_recorded(self):
        rep = analyse(_mixed_session())
        assert rep.ttl_write_cost["1h"] > 0
        assert rep.ttl_write_cost["5m"] > 0

    def test_the_split_reconciles_with_the_total(self):
        rep = analyse(_mixed_session())
        assert sum(rep.ttl_write_cost.values()) == pytest.approx(rep.write_cost)

    def test_a_1h_token_costs_more_than_a_5m_token(self):
        """The premium the recommendation is about: 2.00x against 1.25x."""
        rep = analyse(_mixed_session())
        per_1h = rep.ttl_write_cost["1h"] / rep.ttl_tokens["1h"]
        per_5m = rep.ttl_write_cost["5m"] / rep.ttl_tokens["5m"]
        assert per_1h == pytest.approx(per_5m * 2.00 / 1.25)


class TestTheBlendedRateWasTheBug:
    def test_the_blend_overstates_what_5m_writes_paid(self):
        rep = analyse(_mixed_session())
        blended = rep.write_cost / sum(rep.ttl_tokens.values())
        actual_5m = rep.ttl_write_cost["5m"] / rep.ttl_tokens["5m"]
        assert blended > actual_5m

    def test_the_overstatement_grows_with_the_1h_share(self):
        """Which is the wrong way round, and why this mattered."""
        def bias(n_1h):
            rep = analyse(_mixed_session(n_1h=n_1h, n_5m=4))
            blended = rep.write_cost / sum(rep.ttl_tokens.values())
            return blended / (rep.ttl_write_cost["5m"] / rep.ttl_tokens["5m"])
        assert bias(16) > bias(8) > bias(2)

    def test_a_pure_5m_workload_has_no_blend_to_get_wrong(self):
        rep = analyse(_mixed_session(n_1h=0, n_5m=6))
        blended = rep.write_cost / sum(rep.ttl_tokens.values())
        actual_5m = rep.ttl_write_cost["5m"] / rep.ttl_tokens["5m"]
        assert blended == pytest.approx(actual_5m)


class TestOneAnswerToTheHourQuestion:
    """`doctor` offered $2,187 for the switch `cache` said would lose money."""

    @staticmethod
    def _gapped(idle: int, busy: int):
        s = Session("s", "p")
        s.turns = [Turn("s", "p", OPUS, 0, 100_000, 0, 1, 0, False, ts="2026-08-10T10:00:00Z")]
        for i in range(idle):           # 20 minutes apart, each one rebuilt
            s.turns.append(Turn("s", "p", OPUS, 0, 0, 100_000, 1, 0, False, ttl="5m",
                                ts=f"2026-08-10T{10 + (i + 1) // 3:02d}:{(i + 1) % 3 * 20:02d}:00Z"))
        for i in range(busy):           # a small write each, never idle
            s.turns.append(Turn("s", "p", OPUS, 0, 100_000, 90_000, 1, 0, False, ttl="5m",
                                ts=f"2026-08-10T{10 + idle // 3:02d}:{idle % 3 * 20 + 1:02d}:{i:02d}Z"))
        return {"s": s}

    def test_a_rebuild_that_would_not_happen_pays_no_premium(self):
        rep = analyse(self._gapped(3, 0))
        assert rep.hour_premium == pytest.approx(0.0)
        assert rep.recoverable == rep.hour_net == rep.expiry > 0
        assert ttl_recommendation(self._gapped(3, 0))[:2] == ("1h", pytest.approx(rep.expiry))

    def test_a_switch_that_costs_more_recovers_nothing(self):
        work = self._gapped(1, 5)
        rep = analyse(work)
        # Opus 5: $5 in, so 1.25x to 2.00x is $3.75 a million on 450K tokens.
        assert rep.hour_premium == pytest.approx(450_000 * 3.75 / 1e6)
        assert rep.expiry == pytest.approx(100_000 * 5.75 / 1e6)
        assert rep.recoverable == 0.0
        assert ttl_recommendation(work)[:2] == ("5m", pytest.approx(-rep.hour_net))
        assert "a 1h TTL costs more" in report(work)

    def test_only_the_5m_part_of_a_write_can_move(self):
        """The 1h part already pays the 1h price, rebuilt or not."""
        assert analyse(_mixed_session(n_1h=4, n_5m=0)).hour_premium == 0.0
        s = self._gapped(1, 0)["s"]
        s.turns[1].cache_write_1h = 70_000      # and 30,000 at 5m
        assert analyse({"s": s}).hour_premium == pytest.approx(0.0)

    @pytest.mark.parametrize("before, read, gap", [(20_000, 0, 10), (100_000, 100_000, 6)])
    def test_what_a_turn_brought_in_was_not_lost(self, before, read, gap):
        """Both advised the 1h TTL. Priced turn by turn, it costs more."""
        def bill(ttl, second):
            a = Turn("s", "p", OPUS, 0, 0, before, 1, 0, False, ttl=ttl,
                     ts="2026-08-10T10:00:00Z")
            b = Turn("s", "p", OPUS, 0, second, before - second + new, 1, 0, False, ttl=ttl,
                     ts=f"2026-08-10T10:{gap:02d}:00Z")
            return Session("s", "p", [a, b])
        new = 120_000 - (before - read)
        now, hour = bill("5m", read), bill("1h", before)
        assert now.cost < hour.cost
        rep = analyse({"s": now})
        assert rep.hour_net == pytest.approx(now.cost - hour.cost)
        assert rep.recoverable == 0.0

    def test_a_mostly_1h_workload_can_still_move_the_rest(self):
        work = _mixed_session(n_1h=60, n_5m=0) | {"t": self._gapped(2, 0)["s"]}
        ttl, saving, _ = ttl_recommendation(work)
        assert analyse(work).ttl_tokens["1h"] > 9 * analyse(work).ttl_tokens["5m"]
        assert ttl == "1h" and saving == pytest.approx(analyse(work).recoverable) and saving > 0

    def test_doctor_gives_the_same_answer(self):
        for work, advised in ((self._gapped(3, 0), True), (self._gapped(1, 5), False)):
            c = check_cache(work, 1.0)
            assert ("1h TTL, and" in c.action) is advised and (c.dollars > 0) is advised
