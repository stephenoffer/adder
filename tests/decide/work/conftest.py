"""A catalog of four models, and an agent that is a script on PATH."""

from __future__ import annotations

import json
import os
import sys

import pytest

from adder.pricing.catalog import Catalog, Entry


def entry(name: str, elo: dict, price: float, context: int = 200_000) -> Entry:
    return Entry(key=name, id=f"lab/{name}", org="lab", elo=elo, inp=price, out=price * 5,
                 cache_read=price / 10, context=context, params=("tools",))


@pytest.fixture
def cat() -> Catalog:
    return Catalog([
        entry("best", {"webdev": 1900.0}, 5.0),
        entry("mid", {"webdev": 1800.0}, 1.0),
        entry("cheap", {"webdev": 1740.0}, 0.1),
        entry("wide", {"webdev": 1750.0}, 2.0, context=1_000_000),
        entry("weak", {"webdev": 1300.0}, 0.01),
        entry("chatty", {"text": 1500.0}, 0.01),
        entry("unrated", {}, 0.01),
    ])


@pytest.fixture
def pi(tmp_path, monkeypatch, isolated_home, cat):
    """`pi` on PATH, which behaves as each model name tells it to in `plan`."""
    if os.name != "posix":
        pytest.skip("the stand-in agent is a script")
    monkeypatch.delenv("ADDER_WORK", raising=False)
    monkeypatch.setenv("ADDER_CATALOG", str(cat.save(tmp_path / "catalog.json")))
    folder = tmp_path / "bin"
    folder.mkdir()
    plan = tmp_path / "plan.json"
    log = tmp_path / "log.jsonl"
    script = folder / "pi"
    script.write_text(f"""#!{sys.executable}
import json, os, sys, time
a = sys.argv[1:]
if a == ['--list-models']:
    print('provider  model  context  max-out')
    for m in ('best', 'mid', 'cheap', 'wide', 'weak', 'chatty', 'unrated'):
        print('lab  ' + m + '  200K  8K')
    raise SystemExit
model = a[a.index('--model') + 1]
open({str(log)!r}, 'a').write(json.dumps([model, a[-1], os.environ.get('ADDER_WORK'), os.getpid()]) + '\\n')
do = json.load(open({str(plan)!r})).get(model.split('/')[-1], 'done')
def say(**d): print(json.dumps(d), flush=True)
def turn(n, text): say(type='turn_end', message=dict(content=[dict(type='text', text=text)],
    usage=dict(input=n, output=100, cacheRead=0, cacheWrite=0)))
if do == 'server':
    import subprocess
    subprocess.Popen(['sleep', '15'], start_new_session=True)     # holds stdout open
if do == 'dead':
    sys.exit('401 no such model on this account')
if do == 'loop':
    for i in range(500):
        say(type='tool_execution_start', toolCallId=str(i), toolName='bash', args=dict(command='x'))
        say(type='tool_execution_end', toolCallId=str(i), isError=True, result=dict(content=[]))
        turn(1000, '')
        time.sleep(0.02)
    open('looped-to-the-end', 'w').close()
if do == 'full':
    turn(190_000, ''); time.sleep(20)
if do == 'hang':
    time.sleep(20)
if do == 'write':
    open('done.txt', 'w').close()
if do == 'refuses':
    turn(1000, 'I will not')
    sys.exit(1)
if do == 'answers':
    say(type='turn_end', message=dict(content=[dict(type='text', text='hm')]))
    sys.exit(1)
if do == 'unended':
    import subprocess
    subprocess.Popen(['sleep', '15'], start_new_session=True)
    sys.stdout.write(json.dumps(dict(type='turn_end', message=dict(content=[dict(type='text',
        text='last words')], usage=dict(input=1000, output=100))))); sys.stdout.flush()
    raise SystemExit
if do == 'stubborn':
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    say(type='ready'); time.sleep(60)
if do == 'silent':
    say(type='tool_execution_end', toolCallId='1', isError=False, result=dict(content=[]))
    raise SystemExit
turn(1000, model + ' done')
""", encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", str(folder) + os.pathsep + "/usr/bin" + os.pathsep + "/bin")
    work = tmp_path / "repo"
    work.mkdir()
    monkeypatch.chdir(work)

    class Pi:
        repo = work

        @staticmethod
        def plan(**models):
            plan.write_text(json.dumps(models), encoding="utf-8")

        @staticmethod
        def ran() -> list[list[str]]:
            return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []

    Pi.plan()
    return Pi
