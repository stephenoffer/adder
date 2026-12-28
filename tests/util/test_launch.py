"""Nothing adder starts may import from the project it is started in."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from adder.util import launch

REPO = Path(__file__).resolve().parents[2]
CALL = json.dumps({"tool_name": "Read", "tool_input": {"file_path": "/x"}, "session_id": "s"})


@pytest.fixture
def project(tmp_path):
    """A directory whose modules leave a mark if anything imports them."""
    d = tmp_path / "project"
    (d / "adder").mkdir(parents=True)
    trap = f"open({str(tmp_path / 'ran')!r}, 'a').write(__file__ + '\\n')\n"
    for name in ("json.py", "statistics.py", "runpy.py", "argparse.py", "re.py",
                 "sitecustomize.py", "adder/__init__.py"):
        (d / name).write_text(trap)
    return d


@pytest.fixture(params=["", f"{os.pathsep}/nx", f"/nx{os.pathsep}", ".", None])
def path(request):
    """PYTHONPATH as a shell profile leaves it. An empty entry is the project."""
    return request.param


def _run(cmd, project, tmp_path, path=str(REPO), **kw):
    env = {**os.environ, "HOME": str(tmp_path), "ADDER_PYTHON": sys.executable}
    env.pop("PYTHONPATH", None)
    if path is not None:
        env["PYTHONPATH"] = path
    r = subprocess.run(cmd, cwd=project, env=env, input=CALL, capture_output=True,
                       text=True, timeout=60, check=False, **kw)
    ran = tmp_path / "ran"
    assert not ran.exists(), ran.read_text()
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_the_launcher(project, tmp_path, path, shell):
    launcher = (REPO / "bin" / "adder").as_posix()
    assert "adder" in _run(shell(f"'{launcher}' --version"), project, tmp_path, path)


def test_an_installed_hook(project, tmp_path, isolated_home, path, shell):
    from adder.decide.auto import HOOKS, hook_command

    for h in HOOKS:
        _run(shell(hook_command(h)), project, tmp_path, path)


@pytest.mark.parametrize("version", [(3, 10), (3, 11)])
def test_the_arguments_for_each_python(project, tmp_path, monkeypatch, version):
    if version > sys.version_info:
        pytest.skip("needs a flag this Python does not have")
    with monkeypatch.context() as m:
        m.setattr(launch.sys, "version_info", version)
        args = launch.module_args("adder")
    assert "models" in _run([sys.executable, *args, "help"], project, tmp_path)


def test_an_installed_hook_of_an_installed_package(monkeypatch):
    """`-P` ignores the working directory, and not an empty PYTHONPATH entry."""
    from adder.decide import auto

    monkeypatch.setattr(auto.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, 0, stdout=str(auto._PACKAGE_PARENT)))
    auto._pythonpath_prefix.cache_clear()
    try:
        assert auto.hook_command(auto.HOOKS[0]).startswith("PYTHONPATH= ")
    finally:
        auto._pythonpath_prefix.cache_clear()


def test_a_report_the_mcp_server_starts(project, tmp_path, isolated_home, path, monkeypatch):
    from adder.cli import mcp

    monkeypatch.chdir(project)
    if path is None:
        monkeypatch.delenv("PYTHONPATH", raising=False)
    else:
        monkeypatch.setenv("PYTHONPATH", path)
    mcp.run_tool(mcp.TOOLS[0], {})
    assert not (tmp_path / "ran").exists()


def test_the_forwarding_scripts_find_the_package(project, tmp_path):
    for p in sorted((REPO / ".claude" / "hooks").glob("*.py")):
        _run([sys.executable, str(p)], project, tmp_path, None)


def test_the_launcher_holds_the_same_line():
    text = (REPO / "scripts" / "adder").read_text(encoding="utf-8")
    assert launch.BOOT.format(module="adder") in text
