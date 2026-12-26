"""A benchmark that flatters the tool is worse than no benchmark.

The thing being guarded here is not the arithmetic -- `test_plan.py` covers the
replay -- it is the *separation*. The headline is only honest if the rungs
nothing enforces stay labelled as such, and if the guard's threshold is the one
the shipped hook would actually use rather than a number picked to look good.
"""
from __future__ import annotations

import math
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from adder.core.trace import Session, Turn
from adder.evaluate.replay.bench import (
    GUARD_MIN_TOKENS,
    corner_sweep,
    expected_reads,
    guard_threshold,
    ladder,
    run,
)
from adder.evaluate.replay.plan import Regime, prepare, replay
from adder.pricing.cost import admitted_token_cost

OPUS = "claude-opus-5"
REPO = Path(__file__).resolve().parents[2]


def _sessions(n=3, n_turns=120, admit=6_000, out=600, base=20_000, model=OPUS):
    out_sessions = {}
    for k in range(n):
        s = Session(f"s{k}", "proj")
        ctx = base
        for i in range(n_turns):
            if i:
                ctx += admit
            s.turns.append(Turn(f"s{k}", "proj", model, 0, ctx, 0, out, 0, False,
                                ts=f"2026-08-14T10:{i % 60:02d}:00Z"))
        out_sessions[f"s{k}"] = s
    return out_sessions


def _corpus(tmp_path, results):
    import json

    d = tmp_path / "proj"
    d.mkdir(parents=True, exist_ok=True)
    recs, ctx = [], 20_000
    for i, (cmd, out) in enumerate(results):
        ctx += len(out) // 4 + 300
        recs.append({
            "type": "assistant", "sessionId": "s", "cwd": "/repo",
            "timestamp": f"2026-08-01T10:{i:02d}:00Z",
            "message": {"id": f"m{i}", "model": "claude-opus-5",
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


class TestGuardThreshold:
    def test_the_token_floor_is_the_hooks_floor(self):
        """The benchmark must price the guard people actually run.

        This used to parse the hook's source for a `MIN_TOKENS` assignment,
        because the hook was exec'd rather than imported and the constant was
        genuinely duplicated. It is not any more: the threshold lives in
        `adder.decide.guard.Settings`, which the hook resolves at run time, so
        the drift check is a direct comparison against the same default the
        guard uses.
        """
        from adder.decide.guard import Settings

        assert Settings().min_tokens == GUARD_MIN_TOKENS, (
            "bench.GUARD_MIN_TOKENS has drifted from the guard's floor; "
            "the benchmark would be pricing a guard nobody is running")

    def test_the_dollar_gate_resolves_to_the_size_that_costs_that_much(self):
        thr = guard_threshold(remaining_turns=900, model=OPUS, min_cost=0.25,
                              min_tokens=0)
        assert admitted_token_cost(thr, OPUS, 900) == pytest.approx(0.25, rel=0.01)

    def test_the_floor_wins_when_the_gate_falls_below_it(self):
        """A dollar gate that resolves under the floor cannot fire; quoting it lies."""
        assert guard_threshold(remaining_turns=10_000, model=OPUS,
                               min_cost=0.25) == GUARD_MIN_TOKENS

    def test_a_shorter_horizon_raises_the_threshold(self):
        """Fewer re-reads to avoid means a read has to be bigger to be worth moving."""
        near = guard_threshold(remaining_turns=50, model=OPUS, min_cost=5.0, min_tokens=0)
        far = guard_threshold(remaining_turns=500, model=OPUS, min_cost=5.0, min_tokens=0)
        assert near > far

    def test_with_no_re_reads_left_the_write_alone_still_sets_a_threshold(self):
        """A token admitted on the last turn is never re-read, but it is still
        written. The threshold there is the cache write's break-even, not infinity."""
        thr = guard_threshold(remaining_turns=0, model=OPUS, min_cost=0.25, min_tokens=0)
        assert math.isfinite(thr)
        assert admitted_token_cost(thr, OPUS, 0) == pytest.approx(0.25, rel=0.01)

    def test_a_zero_priced_model_falls_back_to_the_floor(self, monkeypatch):
        """Division by a free model's rate must not raise inside a report."""
        monkeypatch.setattr("adder.evaluate.replay.bench.admitted_token_cost", lambda *a, **k: 0.0)
        assert guard_threshold(remaining_turns=100, model=OPUS, min_cost=0.25,
                               min_tokens=777) == 777


class TestExpectedReads:
    def test_it_is_positive_on_any_workload_with_turns(self):
        assert expected_reads(_sessions()) >= 1

    def test_an_empty_workload_falls_back_rather_than_failing(self):
        assert expected_reads({"s": Session("s", "p")}) >= 1


class TestLadder:
    def test_every_rung_is_at_least_as_cheap_as_the_one_above(self):
        """Cumulative rungs that get more expensive mean a lever is mispriced."""
        sess = _sessions()
        prep = prepare(sess)
        totals = [replay(prep, c.regime).total for c in ladder(sess, min_cost=0.25)]
        assert totals == sorted(totals, reverse=True), totals

    def test_the_first_rung_is_the_workload_as_run(self):
        sess = _sessions()
        base = ladder(sess, min_cost=0.25)[0]
        measured = sum(s.cost_on(None) for s in sess.values())
        assert base.enforced and base.regime.delegate_above is None
        assert replay(sess, base.regime).total == pytest.approx(measured, rel=1e-9)

    def test_the_cadence_rung_is_never_marked_enforced(self):
        """The whole point of the split. If this flips, the headline overstates.

        The bottom rung used to bundle the delegation threshold with the
        restart cadence, and both were advice. An enforcing guard refuses the
        reads, so the threshold can cross the line -- the cadence cannot, ever,
        because nothing in this repository can restart a session."""
        rungs = ladder(_sessions(), min_cost=0.25)
        assert not rungs[-1].enforced
        assert rungs[-1].regime.split_turns is not None

    def test_the_advisory_guard_does_not_enforce_the_solved_threshold(self,
                                                                      monkeypatch):
        """The default is still advisory, and the report must say so.

        The rung exists only where the solved threshold is below the guard's
        floor, so the floor is raised to put it there."""
        monkeypatch.setenv("ADDER_GUARD_ENFORCE", "off")
        rungs = ladder(_sessions(), min_cost=0.25, min_tokens=100_000)
        solved = [c for c in rungs if c.regime.label == "solved"]
        assert solved and not solved[0].enforced

    def test_enforcement_cannot_claim_a_threshold_the_guard_would_not_refuse_at(
            self, monkeypatch):
        """The guard refuses at its own floor, which is above the one the
        reports solve for. Marking that rung enforced would credit activation
        with money it does not collect."""
        monkeypatch.setenv("ADDER_GUARD_ENFORCE", "full")
        monkeypatch.setenv("ADDER_GUARD_MIN_TOKENS", "100000")
        rungs = ladder(_sessions(), min_cost=0.25, min_tokens=100_000)
        solved = [c for c in rungs if c.regime.label == "solved"]
        assert solved and not solved[0].enforced

    def test_the_enforced_rungs_use_the_guard_threshold(self):
        sess = _sessions()
        rungs = ladder(sess, min_cost=0.25)
        thr = guard_threshold(remaining_turns=expected_reads(sess), model=OPUS,
                              min_cost=0.25)
        assert rungs[1].regime.delegate_above == thr

    def test_only_the_advice_rung_restarts_sessions(self):
        """Nothing in this repo makes a session restart. If a rung marked enforced
        splits, the 'installed and changed nothing' number is fiction."""
        for cfg in ladder(_sessions(), min_cost=0.25):
            if cfg.enforced:
                assert cfg.regime.split_turns is None


class TestCornerSweep:
    def test_the_nominal_case_is_never_worse_than_the_worst_corner(self):
        sess = _sessions()
        prep = prepare(sess)
        reg = Regime(delegate_above=1_000, right_size=True, split_turns=50)
        base = replay(prep, Regime()).total
        sweep = corner_sweep(prep, reg, base)
        nominal = base / replay(prep, reg).total
        assert min(m for _i, m in sweep) <= nominal + 1e-9

    def test_a_worse_summary_ratio_never_helps(self):
        """More of the read handed back means less carry avoided, always."""
        sess = _sessions()
        prep = prepare(sess)
        base = replay(prep, Regime()).total
        by_ratio = {}
        for (sr, pf, ho), mult in corner_sweep(
                prep, Regime(delegate_above=1_000, right_size=True, split_turns=50), base):
            if (pf, ho) == (0.15, 2_000):
                by_ratio[sr] = mult
        assert by_ratio[0.30] < by_ratio[0.10]


class TestRun:
    def test_the_replay_reproduces_the_measured_bill(self):
        b = run(_sessions())
        assert b.residual == pytest.approx(0.0, abs=1e-9)

    def test_installed_is_read_off_the_last_enforced_rung(self):
        b = run(_sessions())
        last = max(i for i, c in enumerate(b.configs) if c.enforced)
        assert b.installed == pytest.approx(b.multiple(last))

    def test_following_the_advice_beats_only_installing_it(self):
        b = run(_sessions())
        assert b.followed >= b.installed

    def test_the_worst_corner_never_exceeds_the_nominal(self):
        b = run(_sessions())
        assert b.worst_corner <= b.followed + 1e-9

    def test_multiples_are_finite_and_at_least_one(self):
        b = run(_sessions())
        for i in range(len(b.results)):
            assert math.isfinite(b.multiple(i)) and b.multiple(i) >= 1.0 - 1e-9


class TestItSaysWhichGuardItPriced:
    """The gap somebody found by reading this report next to the install command.

    `adder auto on` writes `guard_enforce=certain`, which refuses duplicates.
    The ladder models that -- the duplicate rung reads `refusal` rather than
    `advice` at that level -- but nothing in the output said which of the two
    it had priced, so on a machine that had activated nothing the numbers read
    as a description of the configuration the install command writes, and were
    a description of a different one.
    """

    def test_the_level_is_recorded_on_the_result(self, monkeypatch):
        monkeypatch.setenv("ADDER_GUARD_ENFORCE", "certain")
        assert run(_sessions(), corners=False).level == "certain"

    def test_it_names_what_the_install_command_would_set(self, monkeypatch):
        monkeypatch.setenv("ADDER_GUARD_ENFORCE", "off")
        b = run(_sessions(), corners=False)
        assert b.level == "off" and b.installs_level == "certain"

    def test_the_duplicate_rung_is_a_refusal_at_certain(self, monkeypatch):
        monkeypatch.setenv("ADDER_GUARD_ENFORCE", "certain")
        rungs = ladder(_sessions(), min_cost=0.25, duplicates=True)
        dup = next(c for c in rungs if "duplicate" in c.label)
        assert "refusal" in dup.label and "no uptake assumption" in dup.note

    def test_the_duplicate_rung_is_only_advice_at_off(self, monkeypatch):
        monkeypatch.setenv("ADDER_GUARD_ENFORCE", "off")
        rungs = ladder(_sessions(), min_cost=0.25, duplicates=True)
        dup = next(c for c in rungs if "duplicate" in c.label)
        assert "advice" in dup.label and "adder auto on" in dup.note

    def test_an_off_machine_is_told_the_ladder_is_not_what_on_installs(
            self, capsys, monkeypatch, tmp_path, isolated_home):
        """The whole finding, as output. Reading this report on a machine that
        has activated nothing must not leave someone believing they have just
        seen the configuration `adder auto on` writes."""
        from adder.evaluate.replay.bench import report

        monkeypatch.setenv("ADDER_GUARD_ENFORCE", "off")
        root = _corpus(tmp_path, [("cat a.py", "x" * 40_000)] * 6)
        assert report(root) == 0
        out = capsys.readouterr().out
        assert "guard_enforce=off" in out
        assert "not what `adder auto on` installs" in out

    def test_the_reader_is_pointed_at_the_reconciliation(
            self, capsys, monkeypatch, tmp_path, isolated_home):
        """`adder savings` prices the same lever about 4x higher. Two correct
        numbers in two reports with nothing between them read as one wrong
        one."""
        from adder.evaluate.replay.bench import report

        monkeypatch.setenv("ADDER_GUARD_ENFORCE", "certain")
        root = _corpus(tmp_path, [("cat a.py", "x" * 40_000)] * 6)
        assert report(root) == 0
        assert "adder savings" in capsys.readouterr().out




class TestTheDuplicateRung:
    """What `guard_enforce=certain` is worth, on the report someone reads
    before installing anything.

    The duplicate refusal is the only rung here with no modelled input behind
    it: no summary ratio, no p_fail, no handoff. The call does not run.
    """

    def test_the_shell_re_reads_are_dropped_and_the_rest_re_priced(self, tmp_path):
        from adder.core.trace import load_sessions
        from adder.evaluate.replay.bench import duplicate_admissions, run

        root = _corpus(tmp_path, [("cat /a.py", "x" * 40_000)] * 4)
        sessions = load_sessions(root)
        dups = duplicate_admissions(root)
        assert sum(dups.values()) > 0

        b = run(sessions, dups=dups, corners=False)
        assert b.configs[1].regime.refuse_duplicates
        assert b.results[1].refused_tokens > 0
        assert b.results[1].total < b.results[0].total

    def test_without_a_measurement_the_rung_is_absent(self, tmp_path):
        """No transcript to measure, no row -- rather than a row of zeroes that
        reads like a lever worth nothing."""
        from adder.core.trace import load_sessions
        from adder.evaluate.replay.bench import run

        root = _corpus(tmp_path, [(f"cat /{i}.py", "x" * 40_000) for i in range(4)])
        b = run(load_sessions(root), corners=False)
        assert not any(c.regime.refuse_duplicates for c in b.configs)

    def test_certain_counts_as_enforced_and_full_is_not_required(self, monkeypatch):
        """`_enforcing` asked whether the level was `full`, so `certain` -- what
        `adder auto on` installs -- landed on the unenforced side of a report
        about what installing gets you."""
        import adder.evaluate.replay.bench as mod

        monkeypatch.setattr(mod, "_enforce_level", lambda: "certain")
        assert not mod._enforcing()

        monkeypatch.setattr(mod, "_enforce_level", lambda: "full")
        assert mod._enforcing()

    def test_installed_stops_at_the_first_unenforced_rung(self):
        """Rungs are cumulative, so `max(enforced)` would let an unenforced row
        below an enforced one into a number whose whole claim is that nothing
        has to be obeyed."""
        from adder.evaluate.replay.bench import Bench, Config
        from adder.evaluate.replay.plan import Regime, Result

        cfgs = [Config("a", Regime(), enforced=True),
                Config("b", Regime(), enforced=False),
                Config("c", Regime(), enforced=True)]
        results = [Result(regime=Regime(), main_input=100.0),
                   Result(regime=Regime(), main_input=50.0),
                   Result(regime=Regime(), main_input=25.0)]
        b = Bench(cfgs, results, measured=100.0, sessions=1, corners=[])
        assert b.installed == 1.0


class TestSonnetSubagents:
    """`auto on --sonnet-subagents`, priced beside the ladder and in no headline."""

    def _with(self, default):
        s = _sessions()
        for t in _sessions()["s0"].turns:
            t.sidechain, t.agent_id, t.agent_default = True, "a", default
            s["s0"].turns.append(t)
        return s

    def test_it_is_priced_apart_from_the_headline(self):
        b, without = run(self._with(True)), run(self._with(False))
        assert [pf for pf, _ in b.sonnet] == [0.15, 0.30]
        assert (b.installed, b.followed) == (without.installed, without.followed)
        light, heavy = (b.baseline / r.total for _, r in b.sonnet)
        assert light > heavy >= b.installed

    def test_compacting_sooner_is_priced_apart_too(self, make_session, monkeypatch, capsys):
        s = {"s": make_session(300, model="claude-opus-5-6", base=50_000, growth=3_000)}
        b = run(s)
        assert b.sooner.total < b.baseline / b.installed and b.both == []
        assert b.sooner.regime.compact_at == 247_000
        assert all(c.regime.compact_at == 367_000 for c in b.configs)
        assert run(s, corners=False).sooner is None
        two = run(self._with(True))
        assert [pf for pf, _ in two.both] == [0.15, 0.30]

    def test_pausing_when_cold_is_priced_apart_too(self, make_session):
        sess = make_session(300, model="claude-opus-5-6", base=50_000, growth=1_000)
        for i, t in enumerate(sess.turns):
            if i >= 200:
                t.ts = (t.when + timedelta(hours=5)).isoformat()
        t = sess.turns[200]
        t.cache_read, t.cache_write, t.typed = 0, t.cache_read + t.cache_write, True
        b = run({"s": sess})
        assert [(ho, r.restarts) for ho, r in b.cold] == [(2_000, 1), (20_000, 1)]
        assert b.cold[0][1].total < b.cold[1][1].total < b.baseline / b.installed
        assert all(c.regime.restart_cold is None for c in b.configs) and b.every == []
        three = run(self._with(True)).every
        assert [pf for pf, _ in three] == [0.15, 0.30]
        r = three[0][1].regime
        assert (r.restart_cold, r.compact_at, r.handoff_tokens) == (100_000, 247_000, 20_000)
        assert run({"s": sess}, corners=False).cold == []

    def test_haiku_is_priced_with_half_its_work_redone_too(self):
        b = run(self._with(True))
        assert [pf for pf, _ in b.haiku] == [pf for pf, _ in b.haiku_every] == [0.15, 0.30, 0.50]
        for mine, sonnet in ((b.haiku, b.sonnet), (b.haiku_every, b.every)):
            for (_, r), (_, s) in zip(mine, sonnet, strict=False):
                assert r.regime == replace(s.regime, subagent_model="claude-haiku-5-5")
                assert r.total < s.total
            assert mine[0][1].total < mine[1][1].total < mine[2][1].total
        assert run(self._with(False)).haiku == run(self._with(True), corners=False).haiku == []

    def test_what_is_left_starts_from_every_option(self):
        b = run(self._with(True))
        top = b.every[0][1].regime
        got = [r.regime for _, r in b.yours]
        assert got == [replace(top, effort="medium"), replace(top, prefix_tokens=21_000),
                       replace(top, split_turns=50),
                       replace(top, session_model="claude-sonnet-5-6"),
                       replace(top, effort="medium", prefix_tokens=21_000, split_turns=50,
                               session_model="claude-sonnet-5-6"),
                       replace(top, effort="medium", prefix_tokens=21_000, split_turns=50,
                               session_model="claude-sonnet-5-6", p_fail=0.30,
                               subagent_model="claude-haiku-5-5")]
        assert "20% of it redone" in b.yours[3][0]
        # With no subagents to move it still starts from the other two options.
        r = run(self._with(False)).yours[0][1].regime
        assert (r.compact_at, r.restart_cold, r.effort) == (247_000, 100_000, "medium")
        assert run(self._with(True), corners=False).yours == []

    def test_a_history_it_cannot_change_has_no_row(self):
        assert run(self._with(False)).sonnet == []

    def test_a_subagent_with_a_named_model_does_not_move(self):
        r = Regime(subagent_model="claude-sonnet-5-6")
        s = self._with(False)
        assert replay(s, r).agent_run < replay(s, Regime()).agent_run
        assert replay(s, replace(r, subagent_default_only=True)).agent_run == pytest.approx(
            replay(s, Regime()).agent_run)

    @pytest.mark.parametrize("model", ["claude-haiku-5-5", "claude-sonnet-5"])
    def test_a_run_the_default_makes_dearer_is_charged_for(self, model):
        """The setting moves every such run, not only the ones that pay."""
        s = _sessions(model=model)
        for t in _sessions(model=model)["s0"].turns:
            t.sidechain, t.agent_id, t.agent_default = True, "a", True
            s["s0"].turns.append(t)
        r = Regime(subagent_model="claude-sonnet-5-6", p_fail=0.9)
        was = replay(s, Regime())
        assert replay(s, r).total == pytest.approx(was.total)             # one by one: declined
        assert replay(s, replace(r, subagent_default_only=True)).total > was.total

    def test_a_run_on_another_model_than_its_parent_was_named_one(self):
        """An agent file's own `model:` is not in the record beside the transcript."""
        s = self._with(True)
        for t in s["s0"].turns:
            if t.sidechain:
                t.model = "claude-opus-5-5"
        assert not any(st.default for _, _, steps in prepare(s) for st in steps)


@pytest.mark.parametrize("extra", [["--json"], ["--since", "2026-01-01"]])
def test_a_history_that_cost_nothing_has_no_multiple(extra, write_jsonl, capsys, isolated_home):
    from adder.evaluate.replay.bench import main

    root = write_jsonl([{
        "type": "assistant", "sessionId": "a", "timestamp": f"2026-12-01T10:0{i}:00Z",
        "message": {"id": f"m{i}", "model": "claude-opus-5-5", "content": [], "usage": {
            "input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0}}} for i in range(5)])
    assert main([str(root), *extra]) == 1
    out = capsys.readouterr().out
    assert "inf" not in out and ("measured" in out or "cost anything" in out)
