"""`adder trial`: the tasks are fair, the arms are what adder ships, and nothing
spends money or writes anywhere without being asked."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from adder.evaluate.replay import trial
from adder.evaluate.replay.trial_hard import HARD
from adder.evaluate.replay.trial_tasks import LONG, TASKS


def _lay(root, files):
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


def _suite(root):
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           "tests", "tests_hidden"], cwd=root, capture_output=True).returncode


class TestTheTasksAreFair:
    """A task whose own solution fails, or whose start already passes, scores noise."""

    @pytest.mark.parametrize("task", TASKS + LONG + HARD, ids=lambda t: t.id)
    def test_the_start_fails_and_the_solution_passes(self, task, tmp_path):
        start, solved = tmp_path / "start", tmp_path / "solved"
        for d in (start, solved):
            _lay(d, task.files)
            _lay(d, task.hidden)
        _lay(solved, task.solution)
        assert _suite(start) != 0
        assert _suite(solved) == 0

    @pytest.mark.parametrize("task", TASKS + LONG + HARD, ids=lambda t: t.id)
    def test_the_grader_uses_tests_the_agent_never_saw(self, task):
        assert not set(task.hidden) & set(task.files)
        assert all(p.startswith("tests_hidden/") for p in task.hidden)


class TestTheArms:
    def test_the_baseline_runs_every_part_in_one_session(self):
        multi = next(t for t in TASKS if t.multi)
        (only,) = trial.prompts(multi, trial.ARMS["baseline"])
        assert all(p in only for p in multi.parts)

    def test_an_adder_arm_restarts_per_part_with_a_handoff(self):
        multi = next(t for t in TASKS if t.multi)
        got = trial.prompts(multi, trial.ARMS["adder-sonnet"])
        assert len(got) == len(multi.parts)
        assert "already did" not in got[0] and multi.parts[0] in got[1]

    def test_only_adder_arms_get_the_hooks(self, tmp_path):
        assert trial.settings_for(trial.ARMS["baseline"], tmp_path) == {}
        hooks = trial.settings_for(trial.ARMS["adder-sonnet"], tmp_path)["hooks"]
        assert "PreToolUse" in hooks and "PostToolUse" in hooks

    def test_every_haiku_arm_is_kept_under_its_long_prompt_price(self, tmp_path):
        """Past 100K tokens Haiku 5.5 bills five times as much."""
        for arm in trial.ALL_ARMS.values():
            got = trial.settings_for(arm, tmp_path).get("autoCompactWindow")
            assert got == (100_000 if "haiku" in arm.model else None), arm.name

    def test_every_session_is_capped_and_unpersisted(self, tmp_path):
        cmd = trial.command(trial.ARMS["adder-sonnet"], "x", tmp_path / "s.json", 2.0)
        assert "--no-session-persistence" in cmd
        assert cmd[cmd.index("--max-budget-usd") + 1] == "2.00"
        assert cmd[cmd.index("--effort") + 1] == "medium"


class TestItSpendsNothingUnasked:
    def test_a_dry_run_starts_no_session(self, monkeypatch, capsys):
        monkeypatch.setattr(trial, "run_one", lambda *a, **k: pytest.fail("ran"))
        assert trial.main([]) == 0
        assert "DRY RUN" in capsys.readouterr().out

    def test_run_needs_somewhere_to_write(self, monkeypatch, capsys):
        monkeypatch.setattr(trial, "run_one", lambda *a, **k: pytest.fail("ran"))
        assert trial.main(["--run"]) == 2

    def test_the_budget_stops_the_run(self, monkeypatch, tmp_path, isolated_home):
        calls = []

        def fake(task, arm, rep, **k):
            calls.append(k["spend_left"])
            return trial.Result(task.id, arm.name, rep, True, 3.0, 1, 1, 1.0)

        monkeypatch.setattr(trial, "run_one", fake)
        monkeypatch.setattr(trial.shutil, "which", lambda _: "/bin/claude")
        out = tmp_path / "r.jsonl"
        trial.main(["--run", "--budget", "7", "--out", str(out)])
        assert len(calls) == 3 and calls[-1] == pytest.approx(1.0)
        assert len(out.read_text().splitlines()) == 3


class TestTheReport:
    def _r(self, arm, task, passed, cost):
        return trial.Result(task, arm, 0, passed, cost, 1, 5, 1.0)

    def test_cost_is_compared_on_the_same_tasks(self):
        rs = [self._r("baseline", "a", True, 1.0), self._r("baseline", "b", True, 9.0),
              self._r("adder-sonnet", "a", True, 0.25)]
        text = trial.report(rs)
        assert "4.00x cheaper" in text               # a against a only, not against 10.0

    def test_it_round_trips_through_the_file(self, tmp_path):
        out = tmp_path / "r.jsonl"
        out.write_text(json.dumps(vars(self._r("baseline", "a", False, 0.5))) + "\n")
        assert trial.load(out)[0].cost == 0.5


class TestTheCascade:
    """Cheap first, and the strong model only when the tests a person can see
    still fail. Never decided on the hidden tests."""

    def _fake(self, monkeypatch, visible):
        from types import SimpleNamespace

        models = []

        def run(cmd, **kw):
            models.append(cmd[cmd.index("--model") + 1])
            return SimpleNamespace(stdout=json.dumps({"total_cost_usd": 0.1, "num_turns": 3}))

        monkeypatch.setattr(trial.subprocess, "run", run)
        monkeypatch.setattr(trial, "visible_pass", lambda work: visible)
        monkeypatch.setattr(trial, "grade", lambda work, task: (True, "ok"))
        return models

    def test_it_escalates_only_when_the_visible_tests_fail(self, monkeypatch, tmp_path):
        task = next(t for t in TASKS if not t.multi)
        models = self._fake(monkeypatch, visible=False)
        r = trial.run_one(task, trial.ALL_ARMS["adder-cascade"], 0, workroot=tmp_path)
        assert models == ["claude-haiku-5-5", "claude-sonnet-5-6"]
        assert r.sessions == 2 and r.cost == pytest.approx(0.2) and "escalated" in r.detail

    def test_the_strong_model_does_not_inherit_the_cheap_ones_window(self, monkeypatch, tmp_path):
        from types import SimpleNamespace

        task = next(t for t in TASKS if not t.multi)
        self._fake(monkeypatch, visible=False)
        windows = []

        def run(cmd, **kw):
            with open(cmd[cmd.index("--settings") + 1], encoding="utf-8") as fh:
                windows.append(json.load(fh).get("autoCompactWindow"))
            return SimpleNamespace(stdout=json.dumps({"total_cost_usd": 0.1, "num_turns": 3}))

        monkeypatch.setattr(trial.subprocess, "run", run)
        trial.run_one(task, trial.ALL_ARMS["adder-cascade"], 0, workroot=tmp_path)
        assert windows == [100_000, None]

    def test_a_passing_cheap_run_is_not_escalated(self, monkeypatch, tmp_path):
        task = next(t for t in TASKS if not t.multi)
        models = self._fake(monkeypatch, visible=True)
        trial.run_one(task, trial.ALL_ARMS["adder-cascade"], 0, workroot=tmp_path)
        assert models == ["claude-haiku-5-5"]

    def test_haiku_arms_set_no_effort(self, tmp_path):
        cmd = trial.command(trial.ALL_ARMS["adder-haiku"], "x", tmp_path / "s.json", 1.0)
        assert "--effort" not in cmd


class TestASessionThatTimesOut:
    def test_it_is_charged_at_its_cap(self, monkeypatch, tmp_path):
        """Recorded as free, it let the trial spend past its budget."""
        def run(cmd, **kw):
            raise subprocess.TimeoutExpired(cmd, 1)

        monkeypatch.setattr(trial.subprocess, "run", run)
        monkeypatch.setattr(trial, "grade", lambda work, task: (False, "1 failed"))
        got = trial.run_one(TASKS[0], trial.ARMS["baseline"], 0, cap=1.5, workroot=tmp_path)
        assert got.cost == 1.5 and "cost counted at its cap" in got.detail and not got.passed


class TestTheCheckedArm:
    def test_its_worker_and_its_check_are_really_in_place(self, monkeypatch, tmp_path):
        """An arm missing either is Opus alone, or Haiku that nothing checks."""
        from types import SimpleNamespace

        from adder.decide.hooks import worker_check

        seen = {}

        def run(cmd, **kw):
            seen["cmd"] = cmd
            with open(cmd[cmd.index("--settings") + 1], encoding="utf-8") as fh:
                line = json.load(fh)["hooks"]["SubagentStop"][0]["hooks"][0]["command"]
            work = kw["cwd"]
            assert (work / ".claude" / "agents" / "checked-worker.md").is_file()
            seen["check"] = worker_check.command_for(str(work), Path(shlex.split(line)[-1]))
            return SimpleNamespace(stdout=json.dumps({"total_cost_usd": 0.1, "num_turns": 3}))

        monkeypatch.setattr(trial.subprocess, "run", run)
        monkeypatch.setattr(trial, "grade", lambda work, task: (True, "ok"))
        trial.run_one(TASKS[0], trial.ALL_ARMS["adder-checked"], 0, workroot=tmp_path)
        assert "Agent" in seen["cmd"] and "pytest" in seen["check"][0]


class TestASessionThatDidNotRunIsNotAFailure:
    """A login expired mid-run and 28 sessions came back as $0 errors; scored as
    FAILs they put a 90% quality loss on Haiku that nobody had measured."""

    def _run(self, monkeypatch, tmp_path, out):
        from types import SimpleNamespace

        monkeypatch.setattr(trial.subprocess, "run",
                            lambda cmd, **kw: SimpleNamespace(stdout=json.dumps(out)))
        monkeypatch.setattr(trial, "grade", lambda work, task: (False, "failed"))
        task = next(t for t in TASKS if not t.multi)
        return trial.run_one(task, trial.ARMS["adder-sonnet"], 0, workroot=tmp_path)

    @pytest.mark.parametrize("out", [
        {"is_error": True, "result": "Not logged in · Please run /login",
         "total_cost_usd": 0, "num_turns": 1},
        {"is_error": True, "result": "Credit balance is too low", "total_cost_usd": 0.02,
         "num_turns": 2},
        {}])
    def test_it_stops_the_trial(self, monkeypatch, tmp_path, out):
        with pytest.raises(trial.InfraError):
            self._run(monkeypatch, tmp_path, out)

    def test_a_real_failure_is_still_a_failure(self, monkeypatch, tmp_path):
        r = self._run(monkeypatch, tmp_path, {"is_error": True, "subtype": "error_max_budget_usd",
                                               "result": "", "total_cost_usd": 4.0,
                                               "num_turns": 30})
        assert not r.passed and r.cost == 4.0

    def test_main_records_nothing_and_exits_nonzero(self, monkeypatch, tmp_path,
                                                     isolated_home):
        def boom(*a, **k):
            raise trial.InfraError("logged out")

        monkeypatch.setattr(trial, "run_one", boom)
        monkeypatch.setattr(trial.shutil, "which", lambda _: "/bin/claude")
        out = tmp_path / "r.jsonl"
        assert trial.main(["--run", "--out", str(out)]) == 1
        assert not out.exists() or out.read_text() == ""


def test_a_recorded_run_is_not_repeated(monkeypatch, tmp_path, isolated_home):
    ran = []
    monkeypatch.setattr(trial, "run_one", lambda t, arm, rep, **k: ran.append((t.id, arm.name))
                        or trial.Result(t.id, arm.name, rep, True, 0.1, 1, 1, 1.0))
    monkeypatch.setattr(trial.shutil, "which", lambda _: "/bin/claude")
    out = tmp_path / "r.jsonl"
    out.write_text(json.dumps(vars(trial.Result("deps", "baseline", 0, True, 0.2, 1, 1, 1.0)))
                   + "\n")
    trial.main(["--run", "--tasks", "deps", "--arms", "baseline,adder-sonnet", "--out", str(out)])
    assert ran == [("deps", "adder-sonnet")]
