"""A recorded turn is priced on the day it ran, not on the day you ask.

`prices.py` exists because rates move: Sonnet 5's introductory $2/$10 reverts to
$3/$15 after 2026-08-31. Every rate lookup takes an `on` date and resolves
`None` to *today*, which is right for a forecast and wrong for a measurement.
`Turn.cost()` took that default, so on 1 September every Sonnet turn already on
disk would have started reporting 1.5x what it was actually billed -- a
retroactive change to a measurement of the past, with nothing in the repo having
changed. A confident wrong number is the failure mode this tool exists to avoid.

`cost_on` still prices a whole history at one named date, because "what would
last month cost at today's rates" is a real and different question.
"""
from __future__ import annotations

from datetime import date

import pytest

from adder.core.trace import Session, Turn, iter_file

INTRO = date(2026, 8, 10)      # inside Sonnet 5's introductory window
AFTER = date(2026, 9, 1)       # after it reverts


def _turn(ts="2026-08-10T12:00:00Z", model="claude-sonnet-5"):
    return Turn("s", "p", model, uncached_in=0, cache_read=1_000_000,
                cache_write=0, out=100_000, thinking=0, sidechain=False, ts=ts)


class TestATurnIsPricedOnItsOwnDate:
    def test_the_default_matches_the_date_it_ran(self):
        t = _turn()
        assert t.cost() == pytest.approx(t.cost(INTRO))

    def test_and_does_not_drift_to_the_post_intro_rate(self, scheduled_intro):
        t = _turn()
        assert t.cost() < t.cost(AFTER)

    def test_the_input_side_is_dated_too(self):
        t = _turn()
        assert t.input_cost() == pytest.approx(t.input_cost(INTRO))

    def test_the_output_side_is_dated_too(self):
        t = _turn()
        assert t.output_cost() == pytest.approx(t.output_cost(INTRO))

    def test_an_explicit_date_still_wins(self, scheduled_intro):
        """`cost_on` has to keep working: repricing history is a real question."""
        t = _turn()
        assert t.cost(AFTER) == pytest.approx(t.cost(AFTER))
        assert t.cost(AFTER) > t.cost(INTRO)

    def test_an_undated_turn_falls_back_rather_than_failing(self):
        assert _turn(ts=None).cost() > 0

    def test_a_model_with_no_intro_rate_is_unaffected(self):
        t = _turn(model="claude-opus-5")
        assert t.cost() == pytest.approx(t.cost(AFTER))


class TestSessionTotals:
    def test_a_session_sums_each_turn_at_its_own_date(self):
        s = Session("s", "p")
        s.turns = [_turn(), _turn()]
        assert s.cost == pytest.approx(2 * _turn().cost(INTRO))

    def test_cost_on_reprices_the_whole_history_at_one_date(self, scheduled_intro):
        s = Session("s", "p")
        s.turns = [_turn(), _turn()]
        assert s.cost_on(AFTER) > s.cost


class TestOnePricingPathForARecordedTurn:
    """Every module prices a recorded turn on the same date: the turn's own.

    `Turn.cost()` resolves the turn's date, but a dozen modules priced turns by
    calling `Rates.for_model(t.model, ...)` with `on` left at None -- which
    silently means *today*. While every rate in the table is stable the two
    agree; the day an introductory rate expires they diverge by the size of the
    change, and `validate.replay_reproduces_measured_spend` compares one against
    the other. `Turn.rates()` is the single accessor they now share.
    """

    def test_the_accessor_is_dated_like_cost(self, scheduled_intro):
        t = _turn()
        assert t.rates().inp == t.rates(INTRO).inp
        assert t.rates().inp != t.rates(AFTER).inp

    def test_it_carries_the_turns_own_ttl(self):
        t = _turn()
        assert t.rates().cache_write == t.rates(ttl=t.ttl).cache_write

    def test_the_ttl_override_does_not_move_the_date(self):
        """The simulator asks a different question of the same turn."""
        t = _turn()
        assert t.rates(ttl="1h").inp == t.rates().inp
        assert t.rates(ttl="1h").cache_write > t.rates(ttl="5m").cache_write

    def test_input_cost_agrees_with_the_accessor(self):
        t = _turn()
        expected = (t.uncached_in * t.rates().inp
                    + t.cache_read * t.rates().cache_read
                    + t.cache_write * t.rates().cache_write) / 1_000_000
        assert t.input_cost() == pytest.approx(expected)

    def test_no_module_prices_a_turn_off_the_wall_clock(self):
        """The rule, enforced: `Rates.for_model(t.model, ...)` is not the way."""
        import pathlib
        import re

        root = pathlib.Path(__file__).resolve().parents[2] / "adder"
        bad = []
        # Scanned over the whole file, not line by line: the call is routinely
        # wrapped after the open paren, and a line-anchored pattern walked
        # straight past `Rates.for_model(\n    t.model, ...)` in `plan.py`.
        pat = re.compile(r"(?:Rates\.for_model|\brate)\(\s*t\.model")
        for p in root.rglob("*.py"):
            if "__pycache__" in str(p):
                continue
            src = p.read_text()
            for m in pat.finditer(src):
                line = src[: m.start()].count("\n") + 1
                # Prose mentions the call in backticks; only code counts.
                if "`" in src.splitlines()[line - 1]:
                    continue
                bad.append(f"{p.relative_to(root.parent)}:{line}")
        assert not bad, f"these price a turn without its date; use t.rates(): {bad}"


def _mixed_record(five=100_000, hour=90_000):
    return {"type": "assistant", "sessionId": "s1", "timestamp": "2026-09-01T12:00:00Z",
            "message": {"id": "m1", "model": "claude-opus-5", "usage": {
                "input_tokens": 0, "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": five + hour,
                "cache_creation": {"ephemeral_5m_input_tokens": five,
                                   "ephemeral_1h_input_tokens": hour},
                "output_tokens": 0}}}


class TestAWriteToBothTtlsIsPricedAtBoth:
    """Priced whole at the larger bucket, 100K at 5m + 90K at 1h came to
    $1.1875 on Opus 5 instead of $1.525, and flipped direction with the split."""

    def test_each_bucket_at_its_own_rate(self, tmp_path):
        import json

        from adder.core.trace import iter_file

        f = tmp_path / "s1.jsonl"
        f.write_text(json.dumps(_mixed_record()) + "\n")
        (t,) = list(iter_file(f))
        assert t.cache_write_1h == 90_000
        assert t.cost() == pytest.approx(100_000 * 6.25 / 1e6 + 90_000 * 10.0 / 1e6)
        assert t.input_cost() == pytest.approx(t.cost())

    def test_no_breakdown_prices_the_whole_write_at_its_ttl(self):
        from adder.core.trace import Turn

        t = Turn("s", "p", "claude-opus-5", uncached_in=0, cache_read=0,
                 cache_write=100_000, out=0, thinking=0, sidechain=False,
                 ts="2026-09-01T12:00:00Z", ttl="1h")
        assert t.cache_write_1h is None
        assert t.cost() == pytest.approx(100_000 * 10.0 / 1e6)


class TestTheParseCacheFollowsThePriceList:
    """Cached after unpriced turns were dropped and keyed on mtime and size,
    a file kept its model unknown after `models refresh` or a new
    `.adder/catalog.json`: cached 0 turns, cold 1 turn at $6."""

    def test_a_newly_priced_model_is_re_read(self, tmp_path, monkeypatch):
        import json

        from adder.core import trace

        monkeypatch.setenv("ADDER_TRACE_CACHE", str(tmp_path / "cache.pkl"))
        monkeypatch.setattr(trace, "CACHE_PATH", tmp_path / "cache.pkl")
        d = tmp_path / "proj"
        d.mkdir()
        rec = _mixed_record()
        rec["message"]["model"] = "claude-opus-5"
        (d / "s1.jsonl").write_text(json.dumps(rec) + "\n")
        priced = {"claude-opus-5": False}
        monkeypatch.setattr(trace, "is_priced", lambda m: priced.get(m, True))
        assert trace.load_sessions(tmp_path, use_cache=True) == {}
        priced["claude-opus-5"] = True
        got = trace.load_sessions(tmp_path, use_cache=True)
        assert sum(len(s.turns) for s in got.values()) == 1


LONG_PROMPT_MODEL = "claude-haiku-5-5"


def _long_turn(model=LONG_PROMPT_MODEL, *, read=150_000, geo="", **kw):
    return Turn("s", "p", model, uncached_in=1_000, cache_read=read, cache_write=2_000,
                out=800, thinking=300, sidechain=False, ts="2026-12-20T10:00:00Z",
                geo=geo, **kw)


class TestLongPrompts:
    def test_a_warm_long_turn_bills_at_the_long_rate(self):
        t = _long_turn()
        assert t.cost() == pytest.approx(
            (1_000 * 0.50 + 150_000 * 0.05 + 2_000 * 0.625 + 800 * 2.50) / 1e6)

    def test_every_part_uses_the_same_rate(self):
        t = _long_turn(cache_write_1h=500)
        assert t.input_cost() + t.output_cost() == pytest.approx(t.cost())
        assert t.thinking_cost() == pytest.approx(300 * 2.50 / 1e6)


class TestResidency:
    def test_us_inference_is_a_tenth_more_on_everything(self):
        us, anywhere = _long_turn(geo="us"), _long_turn()
        assert us.cost() == pytest.approx(1.1 * anywhere.cost())
        assert us.output_cost() == pytest.approx(1.1 * anywhere.output_cost())

    @pytest.mark.parametrize("geo,mult", [("us", 1.1), ("global", 1.0),
                                          ("not_available", 1.0), (None, 1.0)])
    def test_it_is_read_off_the_record(self, write_jsonl, geo, mult):
        root = write_jsonl([{
            "type": "assistant", "sessionId": "s", "timestamp": "2026-12-20T10:00:00Z",
            "message": {"id": "m", "model": "claude-opus-5-6",
                        "usage": {"input_tokens": 1_000_000, "output_tokens": 0,
                                  "inference_geo": geo}}}])
        [t] = iter_file(next(root.glob("*.jsonl")))
        assert t.cost() == pytest.approx(4.0 * mult)


def test_fast_mode_with_no_fast_rate_is_unpriced_not_fatal(write_jsonl):
    """One such record used to take the whole report down."""
    from adder.core.trace import load_sessions

    def rec(uid, speed):
        return {"type": "assistant", "sessionId": "s", "timestamp": "2026-12-20T10:00:00Z",
                "message": {"id": uid, "model": "claude-sonnet-5-6",
                            "usage": {"input_tokens": 1_000_000, "speed": speed}}}

    unknown: dict[str, int] = {}
    s = load_sessions(write_jsonl([rec("a", "fast"), rec("b", "standard")]),
                      use_cache=False, unknown=unknown)
    assert unknown == {"fast mode on claude-sonnet-5-6": 1}
    assert s["s"].cost == pytest.approx(2.0)


def test_rewrite_waste_agrees_with_the_turns_own_bill():
    """A US-pinned turn's rebuild was quoted without the 1.1x it was billed."""
    t = Turn("s", "p", "claude-opus-5-6", uncached_in=0, cache_read=0, cache_write=1_000_000,
             out=0, thinking=0, sidechain=False, ts="2026-12-20T10:00:00Z", ttl="5m", geo="us")
    assert t.rewrite_waste() == pytest.approx(t.cost() - 1.1 * 0.20)


@pytest.mark.parametrize("model", ["claude-opus-5-6", "us.anthropic.claude-opus-5-6"])
def test_us_inference_is_surcharged_once(model):
    """A regional Bedrock id is already priced at 1.1x; the field added it again."""
    t = Turn("s", "p", model, uncached_in=1_000_000, cache_read=0, cache_write=0, out=0,
             thinking=0, sidechain=False, ts="2026-12-20T10:00:00Z", geo="us")
    assert t.cost() == pytest.approx(4.4)


def test_rewrite_waste_prices_each_ttl_bucket():
    t = Turn("s", "p", "claude-opus-5-6", uncached_in=0, cache_read=0, cache_write=1_000_000,
             out=0, thinking=0, sidechain=False, ts="2026-12-20T10:00:00Z", ttl="5m",
             cache_write_1h=400_000)
    assert t.rewrite_waste() == pytest.approx(0.6 * 5.0 + 0.4 * 8.0 - 0.20)
