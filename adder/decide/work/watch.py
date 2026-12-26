"""When to take a task away from the model that has it.

A model that is out of its depth in an agent loop seldom says so. It tries the same thing
again, and every try re-reads the whole context. Six released agents were given a stand-in
model that repeats one failing command, and none stopped it.

A rule that fires on ordinary work is worse than none, because the work is paid for twice.
So the limits were set on subagent runs that really happened: over 4,029 of them, picked at
random from one machine, these stop 15 (0.4%). Two failures in a row happen in one run of
eight, so a rule that jumps at the second is not a rule about being stuck.

They say a model is stuck, not that it is wrong. Only a test says that.
"""

from __future__ import annotations

from collections import Counter

from adder.decide.work.streams import Event, Step, Usage

# The same call, failing, with nothing else in between: 0.1% of runs.
SAME_IN_A_ROW = 3
# Different calls, all failing: 0.25% of runs.
ANY_IN_A_ROW = 8
# One call that keeps failing whatever is done in between, such as the tests: 0.07%.
SAME_IN_TOTAL = 5
# How full the model's window may get. Past this an agent compacts or is refused, and a
# model with a bigger window would do neither. An assumption, not a measurement.
FULL = 0.85


class Watch:
    """Follows one run. `see` returns why it should end, or "" to let it go on."""

    def __init__(self, window: int | None) -> None:
        self.window = window or 0
        self.steps = 0
        self.full = False
        self._last = ""
        self._same = self._any = 0
        self._failed: Counter[str] = Counter()

    def see(self, event: Event) -> str:
        if isinstance(event, Usage):
            if self.window and event.context > FULL * self.window:
                self.full = True
                return (f"its context reached {event.context:,} tokens and the model holds "
                        f"{self.window:,}")
            return ""
        if not isinstance(event, Step):
            return ""
        self.steps += 1
        if not event.failed:
            self._last, self._same, self._any = "", 0, 0
            return ""
        self._same = self._same + 1 if event.call == self._last else 1
        self._any += 1
        self._last = event.call
        self._failed[event.call] += 1
        what = f"`{event.call[:120]}`"
        if self._same >= SAME_IN_A_ROW:
            return f"it ran {what} {self._same} times in a row and it failed every time"
        if self._failed[event.call] >= SAME_IN_TOTAL:
            return f"{what} failed {self._failed[event.call]} times"
        if self._any >= ANY_IN_A_ROW:
            return f"{self._any} tool calls in a row failed, the last being {what}"
        return ""
