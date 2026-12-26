"""Re-simulate a session's cost under interventions, to test the composition model.

The headline savings figure assumes the three substitute levers -- terseness,
delegation, splitting -- compose multiplicatively on the residual pool:

    combined = pool * (1 - prod(1 - f_i))

That is an approximation, and it was never checked. This replays each real
session's context trajectory under each intervention and measures the actual
combined saving, so the approximation can be validated or replaced.

Simulation model (each step grounded in a measured claim):
  * context_i = baseline + cumulative admitted content, less what a compaction dropped.
    It was never taken away, so a history whose whole bill was $51,000 simulated to
    $176,127 of reads, and every prediction checked against it looked safely low.
    A compaction is taken to fall where it did and to leave no more than it left.
  * terseness t   -> every turn admits (1 - t*s) as much, where s is the
    measured share of growth that is assistant output
    (`debt.output_share_of_growth`). It used to cut every admission by t, on
    the retracted claim that growth is ~all output; `savings` prices
    terseness at t*s, so the "composition never overstates" check was
    validating a lever `savings` does not use.
  * delegation d  -> a fraction d of admitted content is replaced by a summary
  * splitting M   -> context resets to baseline every M turns
  * cost = sum(context_i) * rate_in * 0.10
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from itertools import pairwise

M_TOK = 1_000_000.0


@dataclass(frozen=True)
class Intervention:
    terseness: float = 0.0        # fraction of output not written
    delegation: float = 0.0       # fraction of admissions moved to a subagent
    summary_ratio: float = 0.10   # what a delegated chunk returns
    split_turns: int | None = None
    # Share of admitted content that is assistant output, the only part
    # terseness touches. `evaluate` fills it from the sessions it is given.
    output_share: float = 1.0

    @property
    def label(self) -> str:
        parts = []
        if self.terseness:
            parts.append(f"terse {self.terseness:.0%}")
        if self.delegation:
            parts.append(f"delegate {self.delegation:.0%}")
        if self.split_turns:
            parts.append(f"split@{self.split_turns}")
        return " + ".join(parts) or "baseline"

    @property
    def pool_fraction(self) -> float:
        """The multiplicative prediction for this intervention."""
        residual = ((1 - self.terseness * self.output_share)
                    * (1 - self.delegation * (1 - self.summary_ratio)))
        return 1 - residual


def admissions(sess) -> tuple[int, list[float]]:
    """(baseline_context, per-turn admitted tokens) from the real trajectory."""
    if not sess.turns:
        return 0, []
    # Main chain only: the climb back out of a delegated run is not an
    # admission to this context. See `plan._admissions`.
    ctxs = [t.context for t in sess.main_turns]
    baseline = sess.base_context
    adm: list[float] = []
    prev = sess.opened.context if sess.opened else ctxs[0]
    for c in ctxs:
        adm.append(float(max(0, c - prev)))
        prev = c
    return baseline, adm


def _left(sess) -> list[float | None]:
    """What each turn's context still held above the baseline, where it had shrunk."""
    ctxs = [t.context for t in sess.main_turns]
    return [None, *(float(max(0, c - sess.base_context)) if c < was else None
                    for was, c in pairwise(ctxs))]


def simulate(sess, iv: Intervention, on: date | None = None) -> float:
    """Total context-read cost for this session under `iv`."""
    if all(t.sidechain for t in sess.turns):
        return 0.0              # subagents only: there is no conversation to replay
    baseline, adm = admissions(sess)
    keep = 1 - iv.pool_fraction

    total = 0.0
    # What the conversation opened with above its smallest context, which a later
    # compaction can put below the opening.
    # Less than that where a fork kept only part of what its parent opened with.
    first = sess.main_turns[0].context
    cum = max(0.0, min(first, sess.opened.context if sess.opened else first) - baseline) * keep
    # Each turn at its own rate: one that changed model was priced whole at its first.
    for i, (t, a, left) in enumerate(zip(sess.main_turns, adm, _left(sess), strict=True)):
        if left is not None:
            cum = min(cum, left * keep)
        if iv.split_turns and i and i % iv.split_turns == 0:
            cum = 0.0                       # fresh session: context back to baseline
        cum += a * keep
        total += (baseline + cum) * t.rates(on).cache_read / M_TOK
    return total


def evaluate(sessions, interventions: list[Intervention],
             on: date | None = None) -> list[tuple[Intervention, float, float]]:
    """(intervention, simulated_saving, multiplicative_prediction) per intervention."""
    import dataclasses

    from adder.measure.spend.debt import output_share_of_growth

    share = output_share_of_growth(sessions)
    base = sum(simulate(s, Intervention(), on) for s in sessions.values())
    out = []
    for iv in interventions:
        iv = dataclasses.replace(iv, output_share=share)
        sim = base - sum(simulate(s, iv, on) for s in sessions.values())
        # Multiplicative prediction, applied to the same addressable pool: the main
        # conversations, which are all `simulate` replays.
        from adder.measure.spend.debt import decompose_read_cost
        _, _, pool = decompose_read_cost(sessions, on, main_only=True)
        pred = pool * iv.pool_fraction
        if iv.split_turns:
            split_only = base - sum(
                simulate(s, Intervention(split_turns=iv.split_turns), on)
                for s in sessions.values())
            f_split = min(1.0, split_only / pool) if pool else 0.0
            pred = pool * (1 - (1 - iv.pool_fraction) * (1 - f_split))
        out.append((iv, sim, pred))
    return out


def report(sessions, on: date | None = None) -> str:
    ivs = [
        Intervention(terseness=0.30),
        Intervention(delegation=0.25),
        Intervention(split_turns=300),
        Intervention(terseness=0.30, delegation=0.25),
        Intervention(terseness=0.30, split_turns=300),
        Intervention(terseness=0.30, delegation=0.25, split_turns=300),
    ]
    rows = evaluate(sessions, ivs, on)
    base = sum(simulate(s, Intervention(), on) for s in sessions.values())
    lines = [f"  Simulated context-read cost, baseline ${base:,.0f}", "",
             f"  {'intervention':<38}{'simulated':>12}{'predicted':>12}{'error':>9}"]
    for iv, sim, pred in rows:
        err = (pred - sim) / sim if sim else 0.0
        lines.append(f"  {iv.label:<38}${sim:>11,.0f}${pred:>11,.0f}{err:>8.0%}")
    worst = max((abs((p - s) / s) if s else 0) for _, s, p in rows)
    lines += ["",
              f"  Largest error in the multiplicative approximation: {worst:.0%}"]
    lines.append("  Under-prediction is the safe direction; over-prediction inflates"
                 if worst else "")
    lines.append("  the headline figure and must be corrected.")
    return "\n".join(ln for ln in lines if ln is not None)


def main(argv: list[str] | None = None) -> int:
    import argparse

    from adder.core.filters import load_named

    ap = argparse.ArgumentParser(prog="adder simulate")
    ap.add_argument("root", nargs="?", default=None,
                    help="transcript directory (default: the `root` setting)")
    ap.add_argument("--json", action="store_true", help="machine-readable")
    from adder.core.filters import root_of as _root_of

    a = ap.parse_args(argv)
    # `root_of`: the argument if one was given, else the `root`
    # setting. Resolved here so two commands cannot disagree
    # about which transcript directory `adder config` names.
    a.root = str(_root_of(a))
    sessions = load_named(a.root)
    if a.json:
        import json

        ivs = [Intervention(terseness=0.30), Intervention(delegation=0.25),
               Intervention(split_turns=300),
               Intervention(terseness=0.30, delegation=0.25),
               Intervention(terseness=0.30, split_turns=300),
               Intervention(terseness=0.30, delegation=0.25, split_turns=300)]
        base = sum(simulate(s, Intervention()) for s in sessions.values())
        rows = evaluate(sessions, ivs)
        print(json.dumps({
            "baseline": round(base, 4),
            "interventions": [
                {"label": iv.label, "simulated": round(sim, 4),
                 "predicted": round(pred, 4),
                 "error": round((pred - sim) / sim, 5) if sim else 0.0}
                for iv, sim, pred in rows
            ],
        }))
        return 0
    print()
    print(report(sessions))
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
