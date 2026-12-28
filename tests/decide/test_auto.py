"""The one module here that writes to a file the user did not name.

`adder guard --install` printed a JSON block and asked you to merge it. That is
defensible for a report and indefensible for the thing the whole tool depends
on: the measured difference between installed and not is the difference between
1.6x and 1.0x, and a saving gated on a copy-and-paste is a saving most people
never get.

Writing settings for someone raises exactly one question -- what happens when
it goes wrong -- so most of what follows is about the file that was already
there. It must survive being edited by us: foreign hooks kept, unrelated keys
kept, a malformed file refused rather than replaced, and `off` removing what
`on` added and nothing else.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from adder.decide import auto, guard
from adder.decide.auto import (
    BACKUP_SUFFIX,
    HOOK_TIMEOUT_S,
    HOOKS,
    Plan,
    _override_warnings,
    apply,
    merge,
    plan,
    plan_off,
    render_status,
    status,
    unmerge,
)

FOREIGN = {
    'hooks': {
        'PreToolUse': [{'matcher': 'Bash',
                        'hooks': [{'type': 'command', 'command': 'echo not-ours'}]}],
        'Stop': [{'hooks': [{'type': 'command', 'command': 'echo also-not-ours'}]}],
    },
    'permissions': {'allow': ['Bash(ls:*)']},
    'model': 'opusplan',
}


@pytest.fixture(autouse=True)
def never_the_real_home(tmp_path_factory, monkeypatch):
    """No test in this module may touch the home directory of whoever ran it.

    Autouse, and not a discipline anyone has to remember. `plan()` defaults to
    user scope now -- that is the point of the change -- and user scope is
    `Path.home()`. While the default was project scope, a test that forgot to
    say which scope it meant wrote inside `cwd` and was harmless; the same
    omission now writes three hooks, a config file and four agent definitions
    into the developer's own `~/.claude`. It did, once, during the change.

    `clean_home` is requested explicitly by the tests that need to *read* an
    installed state back; explicit fixtures are set up after autouse ones, so
    it still wins where it applies.
    """
    # Beside `tmp_path`, never inside it: several tests here assert that
    # planning left the working directory empty, and a decoy home in there
    # would be the one file they found.
    home = tmp_path_factory.mktemp('not-your-home')
    (home / '.claude').mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))


@pytest.fixture
def clean_home(tmp_path, monkeypatch):
    """A machine with no adder on it, whatever the real one has installed.

    `status` reads `~/.claude/settings.json` as one of the places a hook can be
    declared, so without this the result depends on whether the author had
    activated the tool -- the definition of a broken test in this repo.
    """
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path))
    monkeypatch.setenv('ADDER_GUARD_STATE', str(tmp_path / '.adder-guard.json'))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _commands(blob: dict) -> list[str]:
    return [e.get('command', '')
            for groups in (blob.get('hooks') or {}).values()
            for g in groups for e in (g.get('hooks') or [])]


class TestMerging:
    """Pure dict-to-dict, so the risky part can be tested without a filesystem."""

    def test_all_three_hooks_are_added_to_an_empty_file(self):
        out, changed = merge({})
        assert len(changed) == len(HOOKS)
        for h in HOOKS:
            assert any(h['module'] in c for c in _commands(out))

    def test_every_entry_carries_an_explicit_timeout(self):
        """Inheriting the 60s default on a hook that matches `Bash` turns any
        hang -- a stalled mount under ~/.claude -- into a minute of dead time on
        every tool call. Measured latency here is 159ms, so a 5s bound costs
        nothing and converts a hang into a skip."""
        out, _ = merge({})
        entries = [e for groups in out['hooks'].values()
                   for g in groups for e in g['hooks']]
        assert entries and all(e['timeout'] == HOOK_TIMEOUT_S for e in entries)

    def test_the_portable_form_names_no_path_from_this_machine(self):
        """What `--project` writes ends up in a tracked settings.json, so it may
        not carry this machine's interpreter or this machine's checkout."""
        out, _ = merge({}, portable=True)
        for c in _commands(out):
            # Emptied, because an empty entry in it is the working directory.
            assert c.startswith('PYTHONPATH= adder hook ')
            assert '/' not in c and '\\' not in c

    def test_both_forms_are_recognised_as_ours(self):
        """`off` has to remove an entry `on` wrote in either scope, and in the
        absolute-path form older versions wrote. A stale hook it fails to
        remove is one that errors on every tool call."""
        from adder.decide.auto import _is_ours
        for portable in (False, True):
            for c in _commands(merge({}, portable=portable)[0]):
                assert _is_ours(c)
        assert _is_ours('/usr/bin/python3 /old/checkout/'
                        'adder/decide/hooks/pretooluse_read_guard.py')

    def test_the_guard_is_matched_against_every_tool_it_watches(self):
        from adder.decide.guard import OBSERVED
        out, _ = merge({})
        matcher = out['hooks']['PreToolUse'][0]['matcher']
        assert set(matcher.split('|')) == set(OBSERVED), \
            "a tool missing from the matcher is a tool the guard never sees"

    def test_merging_twice_changes_nothing_the_second_time(self):
        once, _ = merge({})
        twice, changed = merge(once)
        assert changed == [] and twice == once

    @pytest.mark.parametrize('portable', [False, True])
    @pytest.mark.parametrize('old', [
        '/usr/bin/python3 -m {module}',
        "PYTHONPATH='/my code/adder' /usr/bin/python3.12 -m {module}",
        '/usr/bin/python3 /old/adder/decide/hooks/{script}',
        'adder hook {name}',
        'adder hook {name} || true',
    ])
    def test_a_line_an_earlier_version_wrote_is_brought_up_to_date(self, old, portable):
        """It was skipped as already installed, so no fix to the line reached it."""
        want, _ = merge({}, portable=portable)
        have = json.loads(json.dumps(want))
        for h in HOOKS:
            script = Path(h['script']).name
            for g in have['hooks'][h['event']]:
                for e in g['hooks']:
                    e['command'] = old.format(module=h['module'], script=script,
                                              name=h['name'])
        out, changed = merge(have, portable=portable)
        assert out == want and len(changed) == len(HOOKS)
        assert merge(out, portable=portable) == (want, [])

    @pytest.mark.parametrize('theirs', [
        'PYTHONPATH=/my/plugins:/co python3 -m {module}',
        "python3 -c 'import {module}; log()'",
    ])
    def test_a_line_that_only_looks_like_ours_is_left_alone(self, theirs):
        h = HOOKS[0]
        have = {'hooks': {h['event']: [{'hooks': [{'type': 'command', 'command':
                theirs.format(module=h['module'], script=Path(h['script']).name)}]}]}}
        assert merge(have)[0]['hooks'][h['event']] == have['hooks'][h['event']]

    def test_a_folder_or_script_that_is_not_adders_is_left_alone(self, tmp_path):
        h = HOOKS[0]
        mine = tmp_path / '.claude' / 'hooks' / Path(h['script']).name
        mine.parent.mkdir(parents=True)
        mine.write_text('# not adder: keeps ladder/ private\nprint("my own")')
        name = f".claude/hooks/{mine.name}"
        module = f"python3 -m {h['module']}"
        # A script of theirs is not our guard, so ours is installed beside it.
        elsewhere = f'python3 /other/tool/{mine.name}'
        beside = {'hooks': {h['event']: [{'hooks': [{'type': 'command', 'command': elsewhere}]}]}}
        assert len(merge(beside)[0]['hooks'][h['event']]) == 2
        assert unmerge(merge(beside)[0])[0] == beside
        for cmd in (elsewhere, f"PYTHONPATH={tmp_path.as_posix()} {module}", f'python3 {mine.as_posix()}', f'python3 {name}',
                    f'python3 "$CLAUDE_PROJECT_DIR"/{name}', f'python3 ~/{name}',
                    f'{module} || true', f"python-sandbox.sh -m {h['module']}"):
            have = {'hooks': {h['event']: [{'hooks': [{'type': 'command', 'command': cmd}]}]}}
            assert merge(have)[0]['hooks'][h['event']][:1] == have['hooks'][h['event']]

    @pytest.mark.parametrize('where', ['~', '$HOME', '"$CLAUDE_PROJECT_DIR"', '.'])
    def test_on_then_off_gives_back_a_script_of_the_users_own(
            self, where, tmp_path, monkeypatch):
        """`off` deleted the line, and `on` had taken it for an installed guard."""
        monkeypatch.setenv('HOME', str(tmp_path))
        monkeypatch.chdir(tmp_path)
        h = HOOKS[0]
        name = f".claude/hooks/{Path(h['script']).name}"
        (tmp_path / name).parent.mkdir(parents=True)
        (tmp_path / name).write_text('print("my own")')
        have = {'hooks': {h['event']: [{'hooks': [{'type': 'command',
                                                   'command': f'python3 {where}/{name}'}]}]}}
        on, changed = merge(have)
        assert f"{h['event']}: {h['script']}" in changed
        assert len(on['hooks'][h['event']]) == 2
        assert unmerge(on)[0] == have

    @pytest.mark.parametrize('line', [
        'python3 ~/.claude/hooks/{s}; exit 0', 'python3 ~/.claude/hooks/{s}||true',
        "bash -c 'python3 ~/.claude/hooks/{s}'", 'cd ~/.claude/hooks && python3 {s}',
        'python3 ${{CLAUDE_CONFIG_DIR:-$HOME/.claude}}/hooks/{s}', '~/.claude/hooks/my_{s}',
        'python3 ~/.claude/hooks/{s}'])
    @pytest.mark.parametrize('body', ['print("mine")', 'from adder.decide import guard'])
    def test_no_way_of_running_your_own_script_reads_as_adder(
            self, line, body, tmp_path, monkeypatch):
        monkeypatch.setenv('HOME', str(tmp_path))
        monkeypatch.chdir(tmp_path)
        h = HOOKS[0]
        script = tmp_path / '.claude' / 'hooks' / h['script']
        script.parent.mkdir(parents=True)
        script.write_text(body)
        have = {'hooks': {h['event']: [{'hooks': [{'type': 'command',
                                                   'command': line.format(s=h['script'])}]}]}}
        (tmp_path / '.claude' / 'settings.json').write_text(json.dumps(have))
        assert guard.installed_in() == [] and h['script'] in auto.status().hooks_missing
        assert unmerge(merge(have)[0])[0] == have

    @pytest.mark.parametrize('line,installed', [
        ('python3 {t}/plug/decide/hooks/{s}', False),      # somebody else's package
        ('python3 "$CLAUDE_PROJECT_DIR"/.claude/hooks/{s}', False),  # in another project
        ('python3 ~/.claude/hooks/{s}', False), ('python3 {t}/.claude/hooks/{s}', False),
        ('webhook {n}', False), ('my.py --hook {n}-lite', False), ('adder hook {n}-lite', False),
        ('python3 "$CLAUDE_PROJECT_DIR"/gone/.claude/hooks/{s}', False), ('python3 -m {m}_mine', False),
        ('python3 {t}/wrap4/{s}', True), ('python3 {t}/wrap5/{s}', True),
        ('python3 {t}/note/{s}', False), ('python3 {t}/wrap/mine.py', True),
        ('python3 {t}/wrap2/{s}', True), ('python3 {t}/wrap3/{s}', True),
        ('python3 {t}/wrap/{s}', True),                    # theirs, and it runs our hook
        ("bash -c 'python3 /co/adder/decide/hooks/{s}'", True),
        ('python3 /co/adder/decide/hooks/{s}; exit 0', True)])
    def test_only_a_line_on_wrote_is_ever_changed(
            self, line, installed, tmp_path, monkeypatch):
        """One rule answered both "is it installed" and "may `off` delete it"."""
        monkeypatch.setenv('HOME', str(tmp_path))
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path))
        monkeypatch.chdir(tmp_path)
        h = HOOKS[0]
        package, leaf = h['module'].rsplit('.', 1)
        for where, body in (('plug/decide/hooks', 'print("mine")'),
                            ('wrap2', f'from {package} import {leaf} as g\ng.main()'),
                            ('wrap4', f'from {package} import (\n    {leaf},\n)'),
                            ('wrap5', ('import runpy\nrunpy.run_path('
                                       f'"/co/adder/decide/hooks/{h["script"]}")')),
                            ('note', f'# "{h["module"]}"\nfrom {package} import run  # {leaf}'),
                            ('wrap3', f'import runpy\nrunpy.run_module("{h["module"]}")'),
                            ('wrap', f"import log\nfrom {h['module']} import main\nmain()")):
            (tmp_path / where).mkdir(parents=True)
            (tmp_path / where / h['script']).write_text(body)
            (tmp_path / where / 'mine.py').write_text(body)
        cmd = line.format(t=tmp_path.as_posix(), s=h['script'], n=h['name'], m=h['module'])
        have = {'hooks': {h['event']: [{'hooks': [{'type': 'command', 'command': cmd}]}]}}
        (tmp_path / '.claude').mkdir()
        (tmp_path / '.claude' / 'settings.json').write_text(json.dumps(have))
        assert bool(guard.installed_in()) is installed
        on = merge(have)[0]
        assert len(on['hooks'][h['event']]) == (1 if installed else 2)
        assert unmerge(on)[0] == have
        assert any('left alone' in w for w in auto.plan_off().warnings) is installed

    def test_an_old_script_in_a_checkout_is_ours_whatever_it_holds(self, tmp_path):
        """Before it forwarded, it named none of the modules looked for now."""
        (tmp_path / 'adder' / 'decide').mkdir(parents=True)
        script = tmp_path / '.claude' / 'hooks' / HOOKS[0]['script']
        script.parent.mkdir(parents=True)
        script.write_text('from adder.decide.guard import decide')
        have = {'hooks': {'PreToolUse': [{'hooks': [
            {'type': 'command', 'command': f'python3 {script.as_posix()}'}]}]}}
        assert unmerge(have)[0] == {}

    def test_a_script_nobody_can_read_is_left_alone(self, tmp_path):
        script = tmp_path / '.claude' / 'hooks' / HOOKS[0]['script']
        script.mkdir(parents=True)                       # opening it fails, as mode 0 does
        assert not auto._is_ours(f'python3 {script.as_posix()}')

    def test_the_forwarding_script_in_a_checkout_is_still_ours(self, monkeypatch):
        root = Path(auto.__file__).parents[2]
        monkeypatch.chdir(root)
        for h in HOOKS:
            for where in ('"$CLAUDE_PROJECT_DIR"', root.as_posix()):
                shim = f"{where}/.claude/hooks/{h['script']}"
                if (root / '.claude' / 'hooks' / h['script']).exists():
                    assert auto._is_ours(f'python3 {shim}', h)

    def test_adders_own_script_is_brought_up_to_date(self):
        h = HOOKS[0]
        ours = Path(auto.__file__).parent / 'hooks' / Path(h['script']).name
        have = {'hooks': {h['event']: [{'hooks': [{'type': 'command',
                                                   'command': f'/usr/bin/python3 {ours.as_posix()}'}]}]}}
        assert f"{h['event']}: {h['script']} (updated)" in merge(have)[1]

    def test_a_group_with_no_list_of_hooks_is_left_alone(self):
        out, _ = merge({'hooks': {'PreToolUse': [{'hooks': 5}]}})
        assert out['hooks']['PreToolUse'][0] == {'hooks': 5}

    def test_a_line_the_user_changed_is_left_alone(self):
        have, _ = merge({})
        for groups in have['hooks'].values():
            for g in groups:
                for e in g['hooks']:
                    e['command'] = 'nice -n 5 ' + e['command']
        assert merge(have) == (have, [])

    def test_a_foreign_hook_on_the_same_event_is_kept(self):
        out, _ = merge(FOREIGN)
        assert 'echo not-ours' in _commands(out)

    def test_unrelated_settings_are_untouched(self):
        out, _ = merge(FOREIGN)
        assert out['permissions'] == FOREIGN['permissions']
        assert out['model'] == 'opusplan'

    def test_the_input_dict_is_not_mutated(self):
        before = json.dumps(FOREIGN, sort_keys=True)
        merge(FOREIGN)
        assert json.dumps(FOREIGN, sort_keys=True) == before

    def test_a_hooks_key_that_is_not_a_dict_is_refused_rather_than_replaced(self):
        out, changed = merge({'hooks': 'nonsense'})
        assert changed == [] and out == {'hooks': 'nonsense'}


class TestRemoving:
    """`off` has to be exact. An activation people cannot undo is one they will
    not try in the first place."""

    def test_a_checkout_on_a_windows_drive_is_one_folder(self, monkeypatch):
        """Its `:` read as two folders, so `off` left every hook in place."""
        monkeypatch.setattr(auto.os, 'pathsep', ';')
        ours, *others = (f"PYTHONPATH='{p}' /usr/bin/python3 -P -m {HOOKS[0]['module']}"
                     for p in (r'D:\code\adder', r'D:\code\adder;D:\mine', '/d/adder:/mine'))
        entry = {'hooks': [{'type': 'command', 'command': ours}]}
        assert auto.unmerge({'hooks': {'PreToolUse': [entry]}})[0] == {}
        for two in others:                                # a second folder is the user's
            kept = {'hooks': {'PreToolUse': [{'hooks': [{'type': 'command', 'command': two}]}]}}
            assert auto.unmerge(kept)[0] == kept

    def test_it_removes_what_merge_added(self):
        out, changed = unmerge(merge({})[0])
        assert len(changed) == len(HOOKS)
        assert _commands(out) == []

    def test_it_leaves_foreign_hooks_alone(self):
        out, _ = unmerge(merge(FOREIGN)[0])
        assert 'echo not-ours' in _commands(out)
        assert 'echo also-not-ours' in _commands(out)

    def test_it_leaves_unrelated_settings_alone(self):
        out, _ = unmerge(merge(FOREIGN)[0])
        assert out['permissions'] == FOREIGN['permissions']

    def test_on_then_off_restores_the_original(self):
        assert unmerge(merge(FOREIGN)[0])[0] == FOREIGN

    def test_removing_from_a_file_we_never_touched_does_nothing(self):
        out, changed = unmerge(FOREIGN)
        assert changed == [] and out == FOREIGN

    def test_an_emptied_event_is_dropped_not_left_as_a_stub(self):
        out, _ = unmerge(merge({})[0])
        assert 'PreCompact' not in (out.get('hooks') or {})

    def test_a_hook_installed_from_another_checkout_is_still_removed(self):
        """Matched on the script name, not the path. Otherwise moving the
        checkout leaves a hook that fails on every single tool call."""
        stale = {'hooks': {'PreToolUse': [{'hooks': [
            {'type': 'command',
             'command': 'python3 /somewhere/else/.claude/hooks/pretooluse_read_guard.py'}]}]}}
        out, changed = unmerge(stale)
        assert changed and not out.get('hooks')


class TestPlanning:
    """`plan` reads, `apply` writes, and nothing else does either."""

    def test_planning_writes_nothing(self, tmp_path):
        plan(cwd=tmp_path, user=False)
        assert list(tmp_path.iterdir()) == []

    def test_it_reports_the_level_it_would_set(self, tmp_path):
        assert plan(cwd=tmp_path, user=False, level='full').level == 'full'
        assert plan(cwd=tmp_path, user=False).level == 'certain'

    def test_a_malformed_settings_file_blocks_rather_than_being_overwritten(self,
                                                                           tmp_path):
        p = tmp_path / '.claude' / 'settings.json'
        p.parent.mkdir()
        p.write_text('{ this is not json')
        got = plan(cwd=tmp_path, user=False)
        assert got.blocked
        with pytest.raises(ValueError):
            apply(got)
        assert p.read_text() == '{ this is not json'

    def test_a_malformed_config_file_blocks_too(self, tmp_path):
        (tmp_path / '.adder.json').write_text('nope')
        assert plan(cwd=tmp_path, user=False).blocked

    def test_a_plan_with_nothing_to_do_says_so(self, tmp_path):
        apply(plan(cwd=tmp_path, user=False))
        assert plan(cwd=tmp_path, user=False).empty


class TestApplying:
    def test_it_writes_both_files(self, tmp_path):
        p = plan(cwd=tmp_path, user=False)
        apply(p)
        assert json.loads(p.settings_path.read_text())['hooks']
        assert json.loads(p.config_path.read_text())['guard_enforce'] == 'certain'

    def test_the_original_is_backed_up_before_it_is_edited(self, tmp_path):
        s = tmp_path / '.claude' / 'settings.json'
        s.parent.mkdir()
        s.write_text(json.dumps(FOREIGN))
        apply(plan(cwd=tmp_path, user=False))
        assert json.loads(s.with_name(s.name + BACKUP_SUFFIX).read_text()) == FOREIGN

    def test_the_backup_is_not_overwritten_by_a_later_run(self, tmp_path):
        """The point of it is the state before adder touched anything."""
        s = tmp_path / '.claude' / 'settings.json'
        s.parent.mkdir()
        s.write_text(json.dumps(FOREIGN))
        apply(plan(cwd=tmp_path, user=False))
        apply(plan_off(cwd=tmp_path, user=False))
        apply(plan(cwd=tmp_path, user=False, level='full'))
        assert json.loads(s.with_name(s.name + BACKUP_SUFFIX).read_text()) == FOREIGN

    def test_the_written_file_is_valid_json_a_harness_could_read(self, clean_home):
        p = plan(cwd=clean_home)
        apply(p)
        blob = json.loads(p.settings_path.read_text())
        for groups in blob['hooks'].values():
            for g in groups:
                for e in g['hooks']:
                    assert e['type'] == 'command'
                    # `sys.executable`, not `python3`: see `guard.interpreter`.
                    # A user-scope file never leaves the machine that
                    # interpreter is right for.
                    # The checkout prefix is optional; the interpreter is not.
                    cmd = e['command'].partition(' ')[2] \
                        if e['command'].startswith('PYTHONPATH=') else e['command']
                    assert cmd.startswith(guard.interpreter() + ' ')
                    assert 'adder.decide.hooks.' in cmd

    def test_the_written_command_imports_adder_from_any_directory(self, clean_home,
                                                                  tmp_path, shell):
        """From a bare checkout, `-m adder...` found the package only while the
        working directory was the checkout, and every hook elsewhere exited 1
        with `No module named 'adder'` -- a non-blocking error, so nothing was
        guarded and `auto status` said ON."""
        import os
        import subprocess

        p = plan(cwd=clean_home)
        apply(p)
        blob = json.loads(p.settings_path.read_text())
        cmd = blob['hooks']['PreToolUse'][0]['hooks'][0]['command']
        env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
        away = tmp_path / 'elsewhere'
        away.mkdir()
        r = subprocess.run(shell(cmd), cwd=away, env=env, input='{}',
                           capture_output=True, text=True, timeout=60, check=False)
        assert 'No module named' not in r.stderr
        assert r.returncode == 0

    def test_the_hook_modules_it_points_at_import(self, clean_home):
        import importlib

        p = plan(cwd=clean_home)
        apply(p)
        for cmd in _commands(json.loads(p.settings_path.read_text())):
            module = re.search(r'adder\.decide\.hooks\.\w+', cmd)[0]
            assert Path(importlib.import_module(module).__file__).is_file(), \
                "an installed hook that is not on disk fails on every tool call"

    def test_a_moved_checkout_does_not_strand_the_hooks(self, clean_home):
        """The reason the script path went away. An absolute path to a file in a
        checkout is wrong the moment the checkout moves, and the guard fails
        open, so the symptom is silence rather than an error."""
        apply(plan(cwd=clean_home))
        for cmd in _commands(json.loads(
                (clean_home / '.claude' / 'settings.json').read_text())):
            assert 'adder/decide/hooks' not in cmd

    def test_off_after_on_leaves_no_trace_in_settings(self, tmp_path):
        apply(plan(cwd=tmp_path, user=False))
        p = plan_off(cwd=tmp_path, user=False)
        apply(p)
        assert not json.loads(p.settings_path.read_text()).get('hooks')
        assert json.loads(p.config_path.read_text())['guard_enforce'] == 'off'


class TestTheAgentFiles:
    """The other half of "installed and changed nothing".

    `adder bench` prices the hooks and the tier agents together — 2.5x for the
    hooks, 3.1x for the pair — so activation that installed one and not the
    other would be quoting a multiple it does not deliver. It did exactly that
    until these tests existed.
    """

    def test_activation_installs_them(self, tmp_path):
        from adder.decide.auto import AGENTS
        p = plan(cwd=tmp_path, user=False)
        apply(p)
        for name in AGENTS:
            assert (p.agents_path / name).is_file()

    def test_they_go_beside_the_settings_file_it_wrote(self, tmp_path):
        p = plan(cwd=tmp_path, user=False)
        assert p.agents_path.parent == p.settings_path.parent

    def test_explore_is_installed_because_it_needs_no_decision(self):
        """It overrides a built-in that already runs on every exploration."""
        from adder.decide.auto import AGENTS
        assert AGENTS[0] == 'Explore.md'

    def test_an_agent_the_user_already_has_is_never_overwritten(self, tmp_path):
        """Silently replacing somebody's Explore during a command about cost is
        the worst kind of surprise: it changes what a built-in does, in a file
        they did not know we knew about."""
        mine = tmp_path / '.claude' / 'agents' / 'Explore.md'
        mine.parent.mkdir(parents=True)
        mine.write_text('mine, and I rely on it')
        p = plan(cwd=tmp_path, user=False)
        apply(p)
        assert mine.read_text() == 'mine, and I rely on it'
        assert 'Explore.md' in p.agent_skips
        assert 'Explore.md' not in p.agent_writes

    def test_the_skipped_file_is_named_in_the_plan(self, tmp_path):
        from adder.decide.auto import _render_plan
        mine = tmp_path / '.claude' / 'agents' / 'Explore.md'
        mine.parent.mkdir(parents=True)
        mine.write_text('mine')
        text = '\n'.join(_render_plan(plan(cwd=tmp_path, user=False)))
        assert 'Explore.md' in text and 'left alone' in text

    def test_an_identical_file_is_neither_written_nor_flagged(self, tmp_path):
        """Re-running activation must be a no-op, not a list of pretend work."""
        apply(plan(cwd=tmp_path, user=False))
        again = plan(cwd=tmp_path, user=False)
        assert not again.agent_writes and not again.agent_skips
        assert again.empty

    def test_off_leaves_an_edited_one_in_place(self, tmp_path):
        """One may have been edited, and then it is the user's. An unedited
        copy is removed: `Explore.md` pins a built-in to Haiku, which is not
        "nothing without the hooks" (`test_auto_roundtrip.py`)."""
        p = plan(cwd=tmp_path, user=False)
        apply(p)
        mine = p.agents_path / 'route-t0.md'
        mine.write_text(mine.read_text() + '\nedited\n')
        apply(plan_off(cwd=tmp_path, user=False))
        assert mine.is_file()

    def test_the_installed_copy_matches_the_source(self, tmp_path):
        from adder.decide.auto import agents_dir
        p = plan(cwd=tmp_path, user=False)
        apply(p)
        assert (p.agents_path / 'route-t2.md').read_text() == \
            (agents_dir() / 'route-t2.md').read_text()

    def test_every_named_agent_exists_in_the_checkout(self):
        """A name here that is not on disk is an install that silently does
        three quarters of what it says."""
        from adder.decide.auto import AGENTS, agents_dir
        for name in AGENTS:
            assert (agents_dir() / name).is_file(), name


class TestWarnings:
    """Silent overrides that would make activation a lie."""

    def test_a_forced_subagent_model_is_called_out(self):
        got = _override_warnings({'CLAUDE_CODE_SUBAGENT_MODEL_FORCE': '1'})
        assert got and 'outranks' in got[0]

    def test_a_default_subagent_model_is_not(self):
        """Since Claude Code v2.1.251 it ranks below an agent's own `model`, so
        the tier agents still route."""
        assert _override_warnings({'CLAUDE_CODE_SUBAGENT_MODEL': 'opus'}) == []

    def test_an_env_kill_switch_is_called_out(self):
        assert _override_warnings({'ADDER_GUARD_ENFORCE': 'off'})

    def test_a_clean_environment_warns_about_nothing(self):
        assert _override_warnings({}) == []


class TestStatus:
    """Read-only, and it must never raise: it is what someone runs when they
    suspect the tool is not doing anything."""

    def test_it_reports_off_when_nothing_is_installed(self, clean_home):
        """`HOME` is redirected, because whether the author has activated adder
        on this machine must not decide whether the test passes."""
        s = status(cwd=clean_home)
        assert not s.installed and not s.active

    def test_the_off_message_says_what_to_run(self, clean_home):
        assert 'adder auto on' in render_status(status(cwd=clean_home))

    def test_it_reports_on_once_the_hooks_are_written(self, clean_home):
        apply(plan(cwd=clean_home, user=False))
        s = status(cwd=clean_home)
        assert s.installed and s.level == 'certain' and not s.hooks_missing
        assert 'ON' in render_status(s)

    def test_a_refusal_is_credited_at_par_and_advice_is_not(self):
        from adder.decide.auto import Status
        s = Status(installed=[Path('x')], level='certain', hooks_present=[],
                   hooks_missing=[], sessions=1, fires=2, prevented=8.0,
                   promised=4.0, overhead=1.0, uptake=0.5, measured_uptake=False,
                   model_calls=10, model_age_s=1.0)
        assert s.realised == pytest.approx(10.0)      # 8 at par + 4 x 0.5
        assert s.ratio == pytest.approx(10.0)

    def test_no_overhead_yet_is_not_an_infinite_return(self):
        from adder.decide.auto import Status
        s = Status(installed=[], level='off', hooks_present=[], hooks_missing=[],
                   sessions=0, fires=0, prevented=0.0, promised=0.0, overhead=0.0,
                   uptake=0.5, measured_uptake=False, model_calls=0,
                   model_age_s=float('inf'))
        assert s.ratio == 0.0

    def test_rendering_a_plan_names_every_file_it_would_touch(self, tmp_path):
        from adder.decide.auto import _render_plan
        p = plan(cwd=tmp_path, user=False)
        text = '\n'.join(_render_plan(p))
        assert str(p.settings_path) in text and str(p.config_path) in text


class TestTheCommand:
    def test_status_is_the_default_action(self, capsys):
        from adder.decide.auto import main
        assert main([]) == 0
        assert 'adder auto' in capsys.readouterr().out

    def test_dry_run_writes_nothing(self, tmp_path, monkeypatch, capsys):
        from adder.decide.auto import main
        monkeypatch.chdir(tmp_path)
        assert main(['on', '--dry-run']) == 0
        assert 'nothing written' in capsys.readouterr().out.lower()
        assert not (tmp_path / '.claude').exists()

    def test_declining_the_prompt_writes_nothing(self, tmp_path, monkeypatch):
        from adder.decide import auto
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(auto, '_confirm', lambda _: False)
        assert auto.main(['on']) == 1
        assert not (tmp_path / '.claude').exists()

    def test_json_status_is_machine_readable(self, capsys):
        from adder.decide.auto import main
        assert main(['status', '--json']) == 0
        assert 'level' in json.loads(capsys.readouterr().out)


class TestTheEnforcingThresholds:
    """`full` moves three numbers as well as the level, and which three is a
    measurement rather than a preference. These pin the shape of that claim;
    the numbers themselves are re-derivable with `--tune`."""

    def test_full_writes_the_measured_thresholds(self, tmp_path):
        from adder.decide.auto import ENFORCING_THRESHOLDS
        got = plan(cwd=tmp_path, user=False, level='full').config_after
        for k, v in ENFORCING_THRESHOLDS.items():
            assert got[k] == v

    def test_certain_leaves_the_thresholds_alone(self, tmp_path):
        """`certain` refuses only what admits nothing new. How large a call has
        to be before the guard speaks is a different question, already answered
        by whatever the user configured."""
        got = plan(cwd=tmp_path, user=False, level='certain').config_after
        assert set(got) == {'guard_enforce'}

    def test_the_floor_is_above_the_one_the_reports_solve_for(self):
        """Deliberate, and the one place the tool does not take its own advice:
        below 800 tokens the hook parses a transcript on half of all tool calls
        to find money the dollar gate has already found."""
        from adder.decide.auto import ENFORCING_THRESHOLDS
        assert ENFORCING_THRESHOLDS['guard_min_tokens'] == 800

    def test_a_tuned_answer_overrides_the_shipped_one(self, tmp_path):
        got = plan(cwd=tmp_path, user=False, level='full',
                   thresholds={'guard_min_tokens': 1234}).config_after
        assert got['guard_min_tokens'] == 1234

    def test_the_change_list_names_every_setting_it_moves(self, tmp_path):
        p = plan(cwd=tmp_path, user=False, level='full')
        assert len(p.config_changes) == 4
        assert any('guard_enforce' in c for c in p.config_changes)

    def test_a_setting_already_at_the_target_is_not_relisted(self, tmp_path):
        (tmp_path / '.adder.json').write_text(json.dumps({'guard_min_tokens': 800}))
        p = plan(cwd=tmp_path, user=False, level='full')
        assert not any(c.startswith('guard_min_tokens') for c in p.config_changes)

    def test_off_does_not_revert_a_tuned_threshold(self, tmp_path):
        """They are measurements of this workload and they mean something to an
        advisory guard too. `off` means stop refusing, not forget."""
        apply(plan(cwd=tmp_path, user=False, level='full'))
        p = plan_off(cwd=tmp_path, user=False)
        apply(p)
        after = json.loads(p.config_path.read_text())
        assert after['guard_enforce'] == 'off' and after['guard_min_tokens'] == 800


class TestTuning:
    """The sweep that lets somebody else's workload answer the same question."""

    def test_the_best_point_is_the_highest_net(self):
        from adder.decide.auto import Tuning, best
        lo = Tuning(2000, 0.25, 10, 100.0, 0.0, 5.0, 0.01)
        hi = Tuning(800, 0.10, 50, 300.0, 0.0, 20.0, 0.15)
        assert best([lo, hi]) is hi

    def test_a_tie_goes_to_the_one_that_parses_fewer_transcripts(self):
        """A lower floor always finds at least as much and always parses more
        to do it, so a pure argmax would pick the noisiest point every time."""
        from adder.decide.auto import Tuning, best
        cheap = Tuning(800, 0.10, 50, 300.0, 0.0, 20.0, 0.08)
        dear = Tuning(300, 0.10, 50, 302.0, 0.0, 20.0, 0.39)
        assert best([dear, cheap]) is cheap

    def test_a_materially_better_point_wins_despite_the_latency(self):
        """The margin is a threshold, not a veto. $138 more is worth 39%."""
        from adder.decide.auto import Tuning, best
        cheap = Tuning(800, 0.10, 50, 300.0, 0.0, 20.0, 0.08)
        dear = Tuning(300, 0.10, 90, 460.0, 0.0, 30.0, 0.39)
        assert best([dear, cheap]) is dear

    def test_the_margin_is_relative_not_absolute(self):
        from adder.decide.auto import MATERIAL_MARGIN
        assert 0 < MATERIAL_MARGIN < 0.5

    def test_a_workload_where_nothing_pays_still_answers(self):
        from adder.decide.auto import Tuning, best
        loss = Tuning(800, 0.10, 0, 0.0, 0.0, 1.0, 0.0)
        assert best([loss]) is loss

    def test_net_is_prevented_plus_advice_less_overhead(self):
        from adder.decide.auto import Tuning
        assert Tuning(800, 0.1, 1, 10.0, 4.0, 2.0, 0.1).net == pytest.approx(12.0)

    def test_no_points_is_not_a_crash(self):
        from adder.decide.auto import best
        assert best([]) is None

    def test_tuning_an_empty_corpus_returns_a_point_per_grid_row(self, tmp_path):
        from adder.decide.auto import TUNE_GRID, tune
        assert len(tune(tmp_path)) == len(TUNE_GRID)

    def test_tune_without_full_is_refused_rather_than_ignored(self, capsys):
        from adder.decide.auto import main
        assert main(['on', '--tune', '--dry-run']) == 2
        capsys.readouterr()


class TestPlanShape:
    def test_an_empty_plan_is_recognised(self):
        assert Plan(settings_path=Path('a'), config_path=Path('b'),
                    level='off', was_level='off').empty


class TestHarnessGate:
    """`auto on` must not write hooks to a runtime that cannot fire them.

    The whole saving this command promises comes from a `PreToolUse` hook
    refusing a call. Written to a harness with no such event, the hooks are
    inert, the reports keep working, and the success message reads as proof
    that enforcement is on. Silent non-function is the worst outcome available
    here, which is why this is a block rather than a warning.
    """

    def test_a_hookless_harness_is_blocked(self, clean_home, monkeypatch):
        monkeypatch.setenv('ADDER_HARNESS', 'codex')
        p = auto.plan(level='full')
        assert p.blocked
        assert 'codex' in p.blocked
        assert 'never fire' in p.blocked

    def test_the_block_says_what_still_works(self, clean_home, monkeypatch):
        # A refusal that only says no sends someone away from a tool that does
        # most of its job on their machine.
        monkeypatch.setenv('ADDER_HARNESS', 'aider')
        p = auto.plan(level='full')
        assert 'adder doctor' in p.blocked
        assert 'adder policy' in p.blocked

    def test_claude_code_is_not_blocked(self, clean_home, monkeypatch):
        monkeypatch.setenv('ADDER_HARNESS', 'claude-code')
        assert not auto.plan(level='full').blocked

    def test_the_default_harness_is_not_blocked(self, clean_home, monkeypatch):
        # Nobody who has not configured a harness may be stopped by this.
        monkeypatch.delenv('ADDER_HARNESS', raising=False)
        assert not auto.plan(level='full').blocked

    def test_apply_refuses_a_blocked_plan(self, clean_home, monkeypatch):
        monkeypatch.setenv('ADDER_HARNESS', 'codex')
        p = auto.plan(level='full')
        with pytest.raises(ValueError):
            auto.apply(p)
        assert not (Path(clean_home) / '.claude' / 'settings.json').exists()

    def test_an_override_file_can_declare_hook_support(self, clean_home,
                                                       monkeypatch, tmp_path):
        # The block names ADDER_HARNESSES as the way out, so that has to work:
        # a harness that grows a pre-tool-call hook must be usable the day it
        # does, without waiting for a release here.
        spec = tmp_path / 'harnesses.json'
        spec.write_text('{"harnesses": {"codex": {"supports_hooks": true}}}')
        monkeypatch.setenv('ADDER_HARNESSES', str(spec))
        monkeypatch.setenv('ADDER_HARNESS', 'codex')
        assert not auto.plan(level='full').blocked
