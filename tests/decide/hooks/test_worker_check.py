"""`--check`: a cheap worker may not finish while the project's own tests fail."""

from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from adder.decide.hooks import worker_check


@pytest.fixture
def project(isolated_home, tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    # Passes once `done` exists, and counts its runs.
    (root / "check.py").write_text(
        "import pathlib, sys\n"
        "with open('runs', 'a') as f: f.write('x')\n"
        "print('1 failed: test_parser')\n"
        "sys.exit(0 if pathlib.Path('done').exists() else 1)\n")
    monkeypatch.setenv("ADDER_GUARD_STATE", str(tmp_path / "guard.json"))
    register({root: f"{sys.executable} check.py"})
    return root


def register(checks):
    from adder.core.settings import user_file

    user_file().parent.mkdir(parents=True, exist_ok=True)
    user_file().write_text(json.dumps({"checks": {str(k): v for k, v in checks.items()}}))


def gone(pid):
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


def git(root, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                   cwd=root, check=True, capture_output=True)


def stop(root, *, agent="a1", kind="checked-worker", reply="Done."):
    return worker_check.answer({"hook_event_name": "SubagentStop", "session_id": "S",
                                "agent_id": agent, "agent_type": kind, "cwd": str(root),
                                "last_assistant_message": reply})


def test_a_failing_check_sends_the_worker_back_with_the_output(project):
    got = stop(project / "src")                 # and it runs at the project's root
    assert got["decision"] == "block" and "1 failed: test_parser" in got["reason"]
    (project / "done").touch()
    assert stop(project) is None


def test_it_gives_up_after_three_and_says_to_admit_it(project):
    said = [stop(project) for _ in range(3)]
    assert all(x["decision"] == "block" for x in said)
    assert "CHECK FAILED" in said[2]["reason"] and "CHECK FAILED" not in said[1]["reason"]
    assert stop(project, reply="**CHECK FAILED: no licence server**") is None
    assert (project / "runs").read_text() == "xxx"
    assert stop(project, agent="a2")            # another worker has its own tries


def test_a_worker_that_does_not_admit_it_is_not_believed(project):
    """One replied that the file was fixed, and nothing said the check still failed."""
    for _ in range(3):
        stop(project)
    asked = [stop(project, reply="calc.py is fixed. CHECK FAILED earlier.") for _ in range(2)]
    assert all(x["decision"] == "block" and "does not say so" in x["reason"] for x in asked)
    told = stop(project, reply="calc.py is fixed.")
    assert "decision" not in told and "check.py` still fails" in told["systemMessage"]


def test_one_that_got_there_on_the_last_try_is_believed(project):
    for _ in range(3):
        stop(project)
    (project / "done").touch()
    assert stop(project, reply="Fixed.") is None


def test_a_project_that_asked_for_sonnet_is_told_of_that_worker_and_it_is_held(project):
    register({project: {"command": f"{sys.executable} check.py", "worker": "sonnet"}})
    said = worker_check.answer({"hook_event_name": "SessionStart", "cwd": str(project)})
    assert "checked-worker-sonnet" in said["hookSpecificOutput"]["additionalContext"]
    assert stop(project, kind="checked-worker-sonnet")["decision"] == "block"


@pytest.mark.parametrize("odd", [["pytest", "-q"], {"worker": "sonnet"}, {"command": ["x"]}, 3, None])
def test_an_entry_that_is_not_a_command_is_no_check(project, odd):
    register({project: odd})
    assert worker_check.checks() == {} and stop(project) is None


def test_no_other_agent_and_no_other_project_is_checked(project, tmp_path):
    assert stop(project, kind="Explore") is None and stop(tmp_path) is None
    assert not (project / "runs").exists()


@pytest.mark.parametrize("key", ["/", "itself"])
def test_a_repository_cannot_choose_the_command(project, monkeypatch, key):
    """Through its own config, or the `env` its Claude Code settings may set."""
    register({})
    asked = {str(project) if key == "itself" else key: "touch owned"}
    (project / ".adder.json").write_text(json.dumps({"checks": asked}))
    monkeypatch.setenv("ADDER_CHECKS", json.dumps(asked))
    monkeypatch.chdir(project)
    assert stop(project) is None and not (project / "owned").exists()


def test_a_repository_cannot_switch_the_check_off(project):
    (project / ".adder.json").write_text("{")
    assert stop(project)


def test_a_worktree_is_checked_and_not_the_checkout_it_came_from(project):
    """The registered folder passed, so a broken change in the worktree did too."""
    git(project, "init", "-q")
    git(project, "add", "check.py")
    git(project, "commit", "-qm", "x")
    tree = project / ".claude" / "worktrees" / "w"
    git(project, "worktree", "add", "-q", str(tree))
    (project / "done").touch()
    assert stop(project) is None
    assert stop(tree)["decision"] == "block"
    assert (tree / "runs").exists()


@pytest.mark.parametrize("relative", [False, True])
def test_a_check_registered_in_a_worktree_runs_there(project, tmp_path, relative):
    git(project, "init", "-q")
    git(project, "add", "check.py")
    git(project, "commit", "-qm", "x")
    tree = tmp_path / "tree"
    git(project, "worktree", "add", "-q", str(tree))
    if relative:                                 # as `worktree.useRelativePaths` writes them
        (tree / ".git").unlink()                 # hidden on Windows, so not writable in place
        (tree / ".git").write_text("gitdir: ../repo/.git/worktrees/tree\n")
        (project / ".git/worktrees/tree/gitdir").write_text("../../../../tree/.git\n")
        assert stop(tree)                        # through the main checkout
    register({tree: f"{sys.executable} check.py"})
    assert stop(tree) and (tree / "runs").exists()


def test_a_folder_cannot_pose_as_a_worktree(project):
    listed, tree = project / "dl/worktrees/y", project / "dl/t"
    listed.mkdir(parents=True), tree.mkdir()
    (listed / "gitdir").write_text(f"{tree}/.git")
    (tree / ".git").write_text(f"gitdir: {listed}")
    assert stop(tree) is None


@pytest.mark.skipif(os.name != "posix", reason="process groups")
def test_ending_the_hook_ends_the_check(project, isolated_home):
    register({project: "echo $$ > pid; sleep 60; true"})
    from adder.core.settings import user_file

    payload = {"hook_event_name": "SubagentStop", "agent_type": "checked-worker",
               "session_id": "S", "agent_id": "a", "cwd": str(project)}
    with subprocess.Popen([sys.executable, worker_check.__file__, str(user_file())],
                          stdin=subprocess.PIPE) as hook:
        hook.stdin.write(json.dumps(payload).encode())
        hook.stdin.close()
        for _ in range(600):                     # a loaded machine starts Python slowly
            if (project / "pid").exists() and (project / "pid").read_text().strip():
                break
            time.sleep(0.1)
        hook.send_signal(signal.SIGTERM)
        assert hook.wait(60) == 0
    assert gone(int((project / "pid").read_text()))


@pytest.mark.skipif(os.name != "posix", reason="process groups")
def test_a_hook_ended_as_the_check_starts_ends_it_too(project, monkeypatch):
    """The handlers went in after the check began, so this left it running."""
    real, began = subprocess.Popen, []

    def popen(*a, **k):
        began.append(real(*a, **k))
        os.kill(os.getpid(), signal.SIGTERM)
        return began[0]

    monkeypatch.setattr(worker_check.subprocess, "Popen", popen)
    was = signal.signal(signal.SIGTERM, lambda *_: None)
    try:
        with pytest.raises(SystemExit):
            worker_check.run_check("sleep 60", project, 2.0)
        assert began[0].returncode is not None
    finally:
        signal.signal(signal.SIGTERM, was)


@pytest.mark.skipif(os.name != "posix", reason="process groups")
@pytest.mark.parametrize("command", ["sleep 60", "sleep 60 & exit 0"])
def test_a_hook_ended_during_the_cleanup_still_cleans_up(project, monkeypatch, command):
    real, calls = os.killpg, []

    def killpg(pid, sig):
        calls.append(pid)
        if len(calls) == 1:
            os.kill(os.getpid(), signal.SIGTERM)
        real(pid, sig)

    monkeypatch.setattr(worker_check.os, "killpg", killpg)
    mine = lambda *_: None  # noqa: E731
    was = signal.signal(signal.SIGTERM, mine)
    try:
        with pytest.raises(SystemExit):
            # Long enough for a busy machine to have written the pid.
            worker_check.run_check(f"echo $$ > pid; {command}", project, 2.0)
        assert signal.getsignal(signal.SIGTERM) is mine
    finally:
        signal.signal(signal.SIGTERM, was)
    group = int((project / "pid").read_text())
    with pytest.raises(ProcessLookupError):       # nobody left in its group
        for _ in range(100):
            # macOS says "not permitted" of a group whose last member is dead and not yet reaped.
            with contextlib.suppress(PermissionError):
                real(group, 0)
            time.sleep(0.1)


def test_another_repository_inside_the_project_is_not_the_project(project):
    inner = project / "vendor" / "lib"
    inner.mkdir(parents=True)
    git(inner, "init", "-q")
    assert stop(inner) is None
    # Nor is one that only claims to be a worktree of it.
    fake = project / "vendor" / "fake"
    fake.mkdir()
    git(project, "init", "-q")
    (project / ".git" / "worktrees" / "f").mkdir(parents=True)
    (project / ".git" / "worktrees" / "f" / "gitdir").write_text("/somewhere/else/.git")
    (fake / ".git").write_text(f"gitdir: {project}/.git/worktrees/f")
    assert stop(fake) is None


def test_a_count_that_cannot_be_kept_lets_the_worker_go(project, monkeypatch):
    from adder.decide import guard

    monkeypatch.setattr(guard, "save_state", lambda *a, **k: None)
    got = stop(project)
    assert "decision" not in got and "still fails" in got["systemMessage"]


def test_passing_gives_a_worker_its_tries_back(project):
    assert stop(project) and stop(project)
    (project / "done").touch()
    assert stop(project) is None
    (project / "done").unlink()
    assert all("last try" not in stop(project)["reason"] for _ in range(2))
    assert "last try" in stop(project)["reason"]


def test_the_check_does_not_see_adders_own_path(project, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/adder")
    code = "import os,sys; sys.exit('PYTHONPATH' in os.environ)"
    assert worker_check.run_check(f'{sys.executable} -c "{code}"', project) == ""


@pytest.mark.skipif(os.name != "posix", reason="SIGHUP")
def test_a_signal_already_ignored_does_not_end_the_check(project):
    was = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        assert worker_check.run_check(f"kill -HUP {os.getpid()}; sleep 0.5", project) == ""
    finally:
        signal.signal(signal.SIGHUP, was)


@pytest.mark.skipif(os.name != "posix", reason="process groups")
@pytest.mark.parametrize("then, passed", [("wait", False), ("exit 0", True)])
def test_nothing_the_check_started_outlives_it(project, then, passed):
    said = worker_check.run_check(f"sleep 60 & echo $! > pid; {then}", project, 1.0)
    assert (said == "") is passed and ("did not finish" in said) is not passed
    pid = int((project / "pid").read_text())
    assert gone(pid)


@pytest.mark.parametrize("where, told", [("src", True), ("..", False)])
def test_only_a_project_with_a_check_is_told_about_the_worker(project, where, told):
    got = worker_check.answer({"hook_event_name": "SessionStart", "cwd": str(project / where)})
    assert bool(got) is told
    if told:
        assert "check.py" in got["hookSpecificOutput"]["additionalContext"]


@pytest.mark.parametrize("sent", ["", "[]", "{}", '{"hook_event_name": "SubagentStop"}'])
def test_odd_input_never_blocks(project, sent, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO(sent))
    assert worker_check.main() == 0 and capsys.readouterr().out == ""
