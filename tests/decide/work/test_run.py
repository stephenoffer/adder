"""`adder work` end to end, with an agent that is a real program on PATH."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import adder
from adder.decide.work.run import RULE, cost_of_usage, main
from adder.decide.work.streams import Usage


def go(capsys, *args) -> tuple[int, dict]:
    code = main(["--json", "--tier", "T1", "do it", *args])
    return code, json.loads(capsys.readouterr().out)


def ran(out) -> list[str]:
    return [a["model"].split("/")[-1] for a in out["attempts"]]


class TestWork:
    def test_the_cheapest_good_model_does_it(self, pi, capsys):
        code, out = go(capsys)
        assert (code, ran(out), out["reply"]) == (0, ["cheap"], "lab/cheap done")
        # 1,000 in at $0.10 and 100 out at $0.50, per million.
        assert out["cost"] == pytest.approx(0.00015) and out["checked"] is False

    def test_a_model_that_is_stuck_is_stopped_and_a_better_one_takes_over(self, pi, capsys):
        pi.plan(cheap="loop")
        code, out = go(capsys)
        assert code == 0 and ran(out)[0] == "cheap" and len(ran(out)) == 2
        assert "3 times in a row" in out["attempts"][0]["stopped"]
        assert not (pi.repo / "looped-to-the-end").exists()
        assert "was stopped" in pi.ran()[1][1] and "was stopped" not in pi.ran()[0][1]

    def test_a_full_context_moves_to_a_bigger_window(self, pi, capsys):
        pi.plan(cheap="full")
        code, out = go(capsys)
        assert (code, ran(out)) == (0, ["cheap", "wide"])

    def test_it_is_not_done_until_the_check_passes(self, pi, capsys):
        pi.plan(best="write")
        code, out = go(capsys, "--check", "test -f done.txt")
        assert code == 0 and ran(out)[0] == "cheap" and ran(out)[-1] == "best"
        assert len(ran(out)) == 3 and "test -f done.txt" in pi.ran()[1][1]

    def test_a_check_that_never_passes_is_a_failure(self, pi, capsys):
        code, out = go(capsys, "--check", "false")
        assert code == 1 and out["ok"] is False and len(ran(out)) == 3

    def test_a_model_the_account_lacks_is_not_a_fair_try(self, pi, capsys):
        pi.plan(cheap="dead", best="write")
        code, out = go(capsys, "--check", "test -f done.txt")
        assert code == 0 and [a["started"] for a in out["attempts"]] == [False, True, True]
        assert "401 no such model" in out["attempts"][0]["stopped"]

    def test_a_time_limit(self, pi, capsys):
        pi.plan(cheap="hang")
        t = time.monotonic()
        code, out = go(capsys, "--timeout", "0.02")
        assert code == 0 and time.monotonic() - t < 15
        assert "had not finished" in out["attempts"][0]["stopped"]

    def test_a_worker_does_not_outlive_the_command_that_started_it(self, pi, tmp_path):
        """The calling agent ends a command that takes too long. The worker went on spending."""
        pi.plan(cheap="hang")
        env = {**os.environ, "PYTHONPATH": str(Path(adder.__file__).parents[1])}
        p = subprocess.Popen([sys.executable, "-m", "adder.decide.work.run", "--tier", "T1", "do it"],
                             env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        until = time.monotonic() + 30
        while not pi.ran() and time.monotonic() < until:
            time.sleep(0.05)
        worker = pi.ran()[0][3]
        p.terminate()
        assert p.wait(20) == 128 + signal.SIGTERM
        with pytest.raises(ProcessLookupError):
            os.kill(worker, 0)

    def test_max_cost_ends_it(self, pi, capsys):
        pi.plan(cheap="loop")
        code, out = go(capsys, "--max-cost", "0.0001")
        assert code == 1 and ran(out) == ["cheap"] and "--max-cost" in out["attempts"][0]["stopped"]

    def test_a_worker_cannot_start_another(self, pi, monkeypatch, capsys):
        go(capsys)
        assert pi.ran()[0][2] == "1"
        monkeypatch.setenv("ADDER_WORK", "1")
        assert main(["do it"]) == 2 and len(pi.ran()) == 1

    def test_the_text_says_when_it_failed(self, pi, capsys):
        assert main(["--tier", "T1", "--check", "false", "do it"]) == 1
        assert "NOT DONE" in capsys.readouterr().out


class TestWithoutRunning:
    def test_list_runs_nothing(self, pi, capsys):
        assert main(["--list", "--tier", "T1"]) == 0
        said = capsys.readouterr().out
        assert "lab/cheap" in said and "no Arena rating" in said and pi.ran() == []

    def test_no_agent_installed(self, isolated_home, monkeypatch, capsys):
        monkeypatch.delenv("ADDER_WORK", raising=False)
        monkeypatch.setenv("PATH", "")
        assert main(["do it"]) == 2 and "PATH" in capsys.readouterr().err

    def test_the_rule_carries_the_check(self, capsys):
        assert main(["--print-rule", "--check", "pytest -q"]) == 0
        assert capsys.readouterr().out.strip() == RULE.format(check=' --check "pytest -q"')

    @pytest.mark.parametrize("args", [[], ["x", "--max-models", "0"], ["x", "--agent", "nope"]])
    def test_bad_arguments(self, args, isolated_home, monkeypatch, capsys):
        monkeypatch.delenv("ADDER_WORK", raising=False)
        with pytest.raises(SystemExit):
            main(args)


def test_no_usage_is_no_cost_rather_than_nothing(cat):
    assert cost_of_usage(cat.get("lab/mid"), []) is None
    assert cost_of_usage(cat.get("lab/mid"), [Usage(1_000_000, 0, 0)]) == pytest.approx(1.0)
