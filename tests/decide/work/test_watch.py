"""When a run is called stuck, and when it is only work."""

from __future__ import annotations

from adder.decide.work.streams import Step, Usage
from adder.decide.work.watch import ANY_IN_A_ROW, SAME_IN_A_ROW, SAME_IN_TOTAL, Watch


def feed(events, window=None) -> list[str]:
    w = Watch(window)
    return [w.see(e) for e in events]


def bad(call: str) -> Step:
    return Step("bash", call, True)


OK = Step("edit", "edit x", False)


def test_the_same_failing_call_in_a_row():
    said = feed([bad("a")] * SAME_IN_A_ROW)
    assert not any(said[:-1]) and "in a row" in said[-1]


def test_a_call_that_worked_starts_the_count_again():
    assert not any(feed([bad("a"), bad("a"), OK, bad("a"), bad("a")]))


def test_fixing_and_testing_again_is_work_until_it_has_failed_five_times():
    said = feed([bad("pytest"), OK] * SAME_IN_TOTAL)
    assert [bool(s) for s in said].index(True) == 2 * SAME_IN_TOTAL - 2


def test_different_calls_that_all_fail():
    said = feed([bad(str(i)) for i in range(ANY_IN_A_ROW)])
    assert not any(said[:-1]) and "tool calls in a row" in said[-1]


def test_a_context_near_the_models_window():
    w = Watch(100_000)
    assert not w.see(Usage(0, 80_000, 1, context=80_000)) and not w.full
    assert "100,000" in w.see(Usage(0, 90_000, 1, context=90_000)) and w.full


def test_an_unknown_window_is_never_full():
    assert not any(feed([Usage(0, 0, 1, context=10**9)]))
