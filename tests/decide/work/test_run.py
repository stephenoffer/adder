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
from adder.decide.work import run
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

    def test_no_second_model_when_the_first_ones_cost_is_unknown(self, pi, capsys):
        pi.plan(cheap="silent")
        code, out = go(capsys, "--max-cost", "5", "--check", "false")
        assert code == 1 and ran(out) == ["cheap"] and out["cost"] is None
        assert "no cost" in out["attempts"][0]["stopped"]

    def test_something_left_running_does_not_make_a_finished_run_unfinished(self, pi, capsys):
        pi.plan(cheap="server")
        t = time.monotonic()
        code, out = go(capsys, "--timeout", "0.2")
        assert code == 0 and ran(out) == ["cheap"] and time.monotonic() - t < 10

    def test_one_that_answered_and_failed_still_spent_something_unknown(self, pi, capsys):
        pi.plan(cheap="answers")
        code, out = go(capsys, "--max-cost", "5")
        assert code == 1 and ran(out) == ["cheap"]

    def test_the_total_includes_one_that_was_billed_and_failed(self, pi, capsys):
        pi.plan(cheap="refuses")
        code, out = go(capsys)
        assert code == 0 and out["cost"] == pytest.approx(sum(a["cost"] for a in out["attempts"]))

    def test_a_last_line_with_no_end_is_read(self, pi, capsys):
        pi.plan(cheap="unended")
        code, out = go(capsys)
        assert (code, ran(out), out["reply"]) == (0, ["cheap"], "last words")
        assert out["cost"] == pytest.approx(0.00015)

    @pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
    def test_ended_during_the_check_is_not_success(self, pi, sig):
        p = self.start("--check", "touch checking; sleep 30")
        self.until(lambda: (pi.repo / "checking").exists())
        p.send_signal(sig)
        assert p.wait(20) == 128 + sig

    def test_told_to_stop_twice_it_still_ends_the_worker(self, pi):
        pi.plan(cheap="stubborn")
        p = self.start()
        self.until(pi.ran)
        time.sleep(0.5)
        p.terminate()
        time.sleep(0.5)
        p.terminate()
        p.wait(20)
        time.sleep(0.2)
        with pytest.raises(ProcessLookupError):
            os.kill(pi.ran()[0][3], 0)

    @staticmethod
    def until(ready, seconds=30):
        end = time.monotonic() + seconds
        while not ready() and time.monotonic() < end:
            time.sleep(0.05)
        assert ready()

    @staticmethod
    def start(*args):
        env = {**os.environ, "PYTHONPATH": str(Path(adder.__file__).parents[1])}
        return subprocess.Popen(
            [sys.executable, "-m", "adder.decide.work.run", "--tier", "T1", "do it", *args],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def test_a_worker_cannot_start_another(self, pi, monkeypatch, capsys):
        go(capsys)
        assert pi.ran()[0][2] == "1"
        monkeypatch.setenv("ADDER_WORK", "1")
        assert main(["do it"]) == 2 and len(pi.ran()) == 1

    def test_the_text_says_when_it_failed(self, pi, capsys):
        assert main(["--tier", "T1", "--check", "false", "do it"]) == 1
        assert "NOT DONE" in capsys.readouterr().out


@pytest.mark.skipif(os.name != "posix", reason="/bin/sh")
def test_output_already_here_is_read_however_long_the_reading_takes(monkeypatch):
    monkeypatch.setattr(run, "GRACE_S", 0.3)
    p = subprocess.Popen(["/bin/sh", "-c", "yes x | head -c 400000; printf last"],
                         stdout=subprocess.PIPE)
    got = []
    for line in run._lines(p):
        if len(got) % 30_000 == 0:          # several times, all but the first after its end
            time.sleep(0.5)
        got.append(line)
    p.wait()
    assert len(got) == 200_001 and got[-1] == "last"


def test_a_run_that_ended_in_time_is_not_late_while_it_is_being_read(pi, cat, monkeypatch):
    read = run.events
    monkeypatch.setattr(run, "events", lambda *a: time.sleep(3) or read(*a))
    got = run.attempt(option(cat), "do it", timeout=2)
    assert (got.why, got.said) == ("", "lab/mid done")


def option(cat, agent="pi"):
    from adder.decide.work.available import Option

    return Option(agent, "lab/mid", cat.get("lab/mid"), 1, 0, 0, 0, 0)


def test_told_to_stop_while_the_agent_is_starting_it_still_ends_it(pi, cat, monkeypatch):
    pi.plan(mid="hang")
    started = []
    popen = subprocess.Popen

    def then_a_signal(*a, **k):
        started.append(popen(*a, **k))
        run._STOPS(signal.SIGTERM)
        return started[0]

    monkeypatch.setattr(run.subprocess, "Popen", then_a_signal)
    with pytest.raises(SystemExit) as e:
        run.attempt(option(cat), "do it")
    assert e.value.code == 128 + signal.SIGTERM and started[0].poll() is not None


def test_what_a_check_printed_cannot_stop_the_next_model_starting(pi, capsys):
    code, out = go(capsys, "--check", "printf 'a\\0b'; exit 1")
    assert code == 1 and [a["started"] for a in out["attempts"]] == [True, True, True]


def test_an_agent_that_cannot_be_given_the_task_leaves_stopping_as_it_was(pi, cat):
    got = run.attempt(option(cat), "do\0it")
    assert not got.started and run._STOPS.held is None


@pytest.mark.skipif(os.name != "posix", reason="SIGHUP")
def test_a_signal_already_ignored_stays_ignored():
    was = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with run._ended_with_us():
            assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
            assert signal.getsignal(signal.SIGTERM) is run._STOPS
    finally:
        signal.signal(signal.SIGHUP, was)


@pytest.fixture
def codex(tmp_path, monkeypatch, pi):
    """Put a `codex` on PATH that prints these records and ends with this code."""
    def make(code, *rows):
        script = tmp_path / "bin" / "codex"
        script.write_text(f"#!{sys.executable}\nimport sys\nprint({chr(10).join(map(json.dumps, rows))!r})\n"
                          f"sys.exit({code})\n")
        script.chmod(0o755)
    return make


def test_one_that_failed_after_it_began_may_have_been_billed(codex, cat):
    codex(1, {"type": "item.completed", "item": {"type": "reasoning"}}, {"type": "turn.failed"})
    two = [option(cat, "codex"), option(cat)]
    ok, tried = run.work("do it", two, max_cost=1.0)
    assert not ok and len(tried) == 1 and "no cost" in tried[0].why


def test_finished_work_is_not_called_unfinished_over_a_bill_that_came_with_it(codex, cat):
    codex(0, {"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}},
          {"type": "turn.completed", "usage": {"input_tokens": 9_000_000, "output_tokens": 1}})
    ok, tried = run.work("do it", [option(cat, "codex"), option(cat)], max_cost=1.0)
    assert ok and len(tried) == 1 and tried[0].cost > 1


def test_an_hours_cache_is_priced_as_one():
    from adder.pricing.catalog import load

    opus = load().get("claude-opus-5-6")            # $4 in: $5 for five minutes, $8 for an hour
    assert cost_of_usage(opus, [Usage(0, 0, 0, 1_000_000)]) == pytest.approx(5.0)
    assert cost_of_usage(opus, [Usage(0, 0, 0, 1_000_000, hour=1_000_000)]) == pytest.approx(8.0)


@pytest.mark.parametrize("bill, cost", [(0.0, 0.0006), (0.5, 0.5)])
def test_a_bill_of_nothing_does_not_undo_reported_tokens(pi, cat, monkeypatch, bill, cost):
    from adder.decide.work.streams import Billed

    monkeypatch.setattr(run, "events", lambda line, *_: [Usage(100, 0, 100), Billed(bill)])
    assert run.attempt(option(cat), "do it").cost == pytest.approx(cost)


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
    assert cost_of_usage(cat.get("lab/mid"), [Usage(0, 0, 0)]) is None
    assert cost_of_usage(cat.get("lab/mid"), [Usage(1_000_000, 0, 0)]) == pytest.approx(1.0)
