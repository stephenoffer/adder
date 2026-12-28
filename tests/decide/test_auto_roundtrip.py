"""`auto off` gives back the files `auto on` found, and takes away what it wrote.

Three ways it did not. `unmerge` deleted an event list or a `hooks` object the
user already had empty, so the result was not the file that was there before.
Every write re-serialised the file at indent 2 with non-ASCII escaped, so even
a correct removal showed up as a whole-file diff. And the agent files stayed
behind as costing "nothing without the hooks", when `Explore.md` overrides a
built-in and pins every exploration to Haiku.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from adder.decide.auto import (
    AGENTS,
    RECORD,
    SUBAGENT_KEY,
    WINDOW,
    WINDOW_KEY,
    agents_dir,
    apply,
    main,
    merge,
    plan,
    plan_off,
    unmerge,
)
from adder.decide.auto import (
    status as auto_status,
)


@pytest.fixture(autouse=True)
def home(tmp_path_factory, monkeypatch):
    h = tmp_path_factory.mktemp('not-your-home')
    (h / '.claude').mkdir()
    monkeypatch.setenv('HOME', str(h))
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: h))
    return h


class TestUnmerge:
    def test_an_event_the_user_left_empty_survives(self):
        mine = {'hooks': {'Stop': []}}
        assert unmerge(merge(mine)[0])[0] == mine

    def test_a_group_of_the_users_with_no_hooks_survives(self):
        mine = {'hooks': {'PreToolUse': [{'matcher': 'Read', 'hooks': []}]}}
        assert unmerge(merge(mine)[0])[0] == mine


class TestTheFileComesBackByteForByte:
    ORIGINAL = ('{\n    "hooks": {\n        "Stop": []\n    },\n'
                '    "env": {"NAME": "Zoë"},\n'
                '    "permissions": {"allow": ["Bash(ls:*)"]}\n}\n')

    def test_on_then_off(self, tmp_path):
        settings = tmp_path / '.claude' / 'settings.json'
        settings.parent.mkdir()
        settings.write_text(self.ORIGINAL, encoding='utf-8')
        apply(plan(cwd=tmp_path, user=False))
        assert settings.read_text(encoding='utf-8') != self.ORIGINAL
        assert '\\u00eb' not in settings.read_text(encoding='utf-8')
        apply(plan_off(cwd=tmp_path, user=False))
        assert settings.read_text(encoding='utf-8') == self.ORIGINAL


class TestTheAgentFilesGo:
    def test_off_removes_the_copies_on_wrote(self, tmp_path):
        p = plan(cwd=tmp_path, user=False)
        apply(p)
        assert (p.agents_path / 'Explore.md').is_file()
        off = plan_off(cwd=tmp_path, user=False)
        assert sorted(off.agent_removes) == sorted(
            n for n in AGENTS if (agents_dir() / n).is_file())
        apply(off)
        assert not any((p.agents_path / n).exists() for n in AGENTS)

    def test_an_edited_copy_stays(self, tmp_path):
        p = plan(cwd=tmp_path, user=False)
        apply(p)
        mine = p.agents_path / 'Explore.md'
        mine.write_text(mine.read_text() + '\nmy own note\n')
        off = plan_off(cwd=tmp_path, user=False)
        assert 'Explore.md' not in off.agent_removes
        apply(off)
        assert mine.read_text().endswith('my own note\n')


class TestOnlyWhatThisInstallWrote:
    def test_identical_files_with_no_install_are_not_removed(self, tmp_path):
        """A team can commit the shipped files; this repository tracks a mirror
        of them. Identical is not proof `on` wrote them."""
        (tmp_path / '.claude' / 'agents').mkdir(parents=True)
        for n in AGENTS:
            src = agents_dir() / n
            if src.is_file():
                (tmp_path / '.claude' / 'agents' / n).write_bytes(src.read_bytes())
        off = plan_off(cwd=tmp_path, user=False)
        assert off.hook_changes == [] and off.agent_removes == [] and off.skill_removes == []


class TestAnOldPortableLineIsUpgraded:
    def test_a_committed_bare_line_gains_the_fail_open(self):
        old = {'hooks': {'PreToolUse': [{'hooks': [
            {'type': 'command', 'command': 'adder hook read-guard'}]}]}}
        out, changed = merge(old, portable=True)
        cmds = [e['command'] for g in out['hooks']['PreToolUse'] for e in g['hooks']]
        assert cmds == ['PYTHONPATH= adder hook read-guard || true']
        assert any('updated' in c for c in changed)
        assert merge(out, portable=True)[1] == []           # and only once


def test_off_makes_no_backup_of_what_on_created(tmp_path):
    """`on` created the config from nothing; `off` backed that up as if it
    were the user's original."""
    apply(plan(cwd=tmp_path, user=False))
    off = plan_off(cwd=tmp_path, user=False)
    apply(off)
    assert not off.config_path.with_name(off.config_path.name + '.adder.bak').exists()


class TestCompactSooner:
    """The other setting with no script name in it, kept by the same record."""

    @pytest.fixture
    def path(self, home):
        path = home / '.claude' / 'settings.json'
        path.write_text('{\n  "model": "opus"\n}\n', encoding='utf-8')
        return path

    def test_it_is_opt_in_and_off_takes_it_back(self, path, tmp_path):
        was = path.read_text(encoding='utf-8')
        apply(plan(cwd=tmp_path, env={}))
        assert WINDOW_KEY not in json.loads(path.read_text())
        apply(plan(cwd=tmp_path, compact=True, env={}))
        assert json.loads(path.read_text())[WINDOW_KEY] == WINDOW >= 100_000
        apply(plan_off(cwd=tmp_path))
        assert path.read_text(encoding='utf-8') == was

    def test_the_two_settings_can_be_added_on_different_days(self, path, tmp_path):
        """The second record replaced the first, and `off` left a setting behind."""
        was = path.read_text(encoding='utf-8')
        apply(plan(cwd=tmp_path, subagents='sonnet', env={}))
        apply(plan(cwd=tmp_path, compact=True, env={}))
        now = json.loads(path.read_text())
        assert now[WINDOW_KEY] == WINDOW and now['env'][SUBAGENT_KEY] == 'sonnet'
        apply(plan_off(cwd=tmp_path))
        assert path.read_text(encoding='utf-8') == was

    @pytest.mark.parametrize('text,env', [
        ('{"autoCompactWindow": 500000}', {}),
        ('{"modelSettings": {"claude-opus-5-6": {"autoCompactWindow": 200000}}}', {}),
        ('{"env": {"CLAUDE_CODE_AUTO_COMPACT_WINDOW": "200k"}}', {}),
        ('{"modelSettings": 5}', {'CLAUDE_CODE_AUTO_COMPACT_WINDOW': '200000'})])
    def test_a_window_the_user_chose_is_left_alone(self, path, tmp_path, text, env):
        path.write_text(text, encoding='utf-8')
        p = plan(cwd=tmp_path, compact=True, env=env)
        assert p.setting_changes == {} and any('left alone' in w for w in p.warnings)
        apply(p)
        apply(plan_off(cwd=tmp_path))
        assert json.loads(path.read_text()) == json.loads(text)

    def test_a_window_changed_since_stays(self, path, tmp_path):
        apply(plan(cwd=tmp_path, compact=True, env={}))
        blob = {**json.loads(path.read_text()), WINDOW_KEY: 150_000}
        path.write_text(json.dumps(blob))
        apply(plan_off(cwd=tmp_path))
        assert json.loads(path.read_text())[WINDOW_KEY] == 150_000

    def test_a_shared_file_and_a_shadow_run_never_get_it(self, tmp_path, capsys):
        p = plan(cwd=tmp_path, user=False, compact=True, env={})
        assert p.setting_changes == {} and WINDOW_KEY not in p.settings_after
        assert main(['on', '--compact-sooner', '--shadow']) == 2


class TestPauseCold:
    def test_on_sets_it_and_off_clears_it(self, home, tmp_path):
        apply(plan(cwd=tmp_path, env={}))
        p = plan(cwd=tmp_path, pause=True, env={})
        assert p.setting_changes == {} and p.config_changes == ['pause_cold: unset -> True']
        apply(p)
        assert json.loads(p.config_path.read_text())['pause_cold'] is True
        # Turning something else on later does not turn it off.
        apply(plan(cwd=tmp_path, compact=True, env={}))
        assert json.loads(p.config_path.read_text())['pause_cold'] is True
        apply(plan_off(cwd=tmp_path))
        assert json.loads(p.config_path.read_text())['pause_cold'] is False

    def test_a_shared_file_and_a_shadow_run_never_get_it(self, tmp_path, capsys):
        p = plan(cwd=tmp_path, user=False, pause=True, env={})
        assert 'pause_cold' not in p.config_after and any('held' in w for w in p.warnings)
        assert main(['on', '--pause-cold', '--shadow']) == 2


class TestSonnetSubagents:
    """The one setting `on` writes that carries no script name, so `off` can
    only know it is ours from the record beside it."""

    ORIGINAL = '{\n    "env": {"NAME": "Zoë"}\n}\n'

    def settings(self, home, text=ORIGINAL):
        path = home / '.claude' / 'settings.json'
        path.write_text(text, encoding='utf-8')
        return path

    def on(self, tmp_path, env=None):
        p = plan(cwd=tmp_path, subagents='sonnet', env=env or {})
        apply(p)
        return p

    def test_it_is_opt_in(self, home, tmp_path):
        path = self.settings(home)
        apply(plan(cwd=tmp_path, env={}))
        assert json.loads(path.read_text(encoding='utf-8'))['env'] == {'NAME': 'Zoë'}

    def test_on_then_off(self, home, tmp_path):
        path = self.settings(home)
        p = self.on(tmp_path)
        assert json.loads(path.read_text(encoding='utf-8'))['env'] == {'NAME': 'Zoë', SUBAGENT_KEY: 'sonnet'}
        apply(plan_off(cwd=tmp_path))
        assert path.read_text(encoding='utf-8') == self.ORIGINAL
        assert RECORD not in json.loads(p.config_path.read_text())

    def test_it_can_be_added_to_an_install_already_there(self, home, tmp_path):
        path = self.settings(home)
        apply(plan(cwd=tmp_path, env={}))
        p = plan(cwd=tmp_path, subagents='sonnet', env={})
        assert not p.empty and p.hook_changes == [] and p.config_changes == []
        apply(p)
        apply(plan(cwd=tmp_path, env={}))                # a plain `on` keeps the record
        apply(plan_off(cwd=tmp_path))
        assert path.read_text(encoding='utf-8') == self.ORIGINAL

    @pytest.mark.parametrize('text,env', [
        ('{"env": {"CLAUDE_CODE_SUBAGENT_MODEL": "sonnet"}}', {}),
        ('{}', {SUBAGENT_KEY: 'opus'})])
    def test_a_model_the_user_chose_is_left_alone_both_ways(self, home, tmp_path, text, env):
        path = self.settings(home, text)
        p = self.on(tmp_path, env)
        assert p.setting_changes == {} and any('left alone' in w for w in p.warnings)
        apply(plan_off(cwd=tmp_path))
        assert json.loads(path.read_text()) == json.loads(text)

    def test_a_value_only_in_the_shell_is_never_taken_for_ours(self, home, tmp_path):
        """The record said `sonnet`, so a `sonnet` moved to the shell was overridden."""
        path = self.settings(home)
        self.on(tmp_path)
        path.write_text(self.ORIGINAL, encoding='utf-8')
        p = plan(cwd=tmp_path, subagents='haiku', env={SUBAGENT_KEY: 'sonnet'})
        assert p.setting_changes == {}
        assert any('left alone' in w and 'new terminal' in w for w in p.warnings)

    def test_a_value_changed_since_stays(self, home, tmp_path):
        path = self.settings(home)
        self.on(tmp_path)
        blob = json.loads(path.read_text())
        blob['env'][SUBAGENT_KEY] = 'haiku'
        path.write_text(json.dumps(blob))
        apply(plan_off(cwd=tmp_path))
        assert json.loads(path.read_text())['env'][SUBAGENT_KEY] == 'haiku'

    def test_off_waits_for_a_settings_file_it_can_read(self, home, tmp_path):
        """It went ahead, dropped the record, and left the model behind for good."""
        path = self.settings(home)
        self.on(tmp_path)
        good = path.read_text(encoding='utf-8')
        path.write_text(good + ',', encoding='utf-8')
        off = plan_off(cwd=tmp_path)
        assert 'not valid JSON' in off.blocked
        with pytest.raises(ValueError):
            apply(off)
        path.write_text(good, encoding='utf-8')
        apply(plan_off(cwd=tmp_path))
        assert path.read_text(encoding='utf-8') == self.ORIGINAL

    def test_a_shared_file_never_gets_it(self, tmp_path):
        p = plan(cwd=tmp_path, user=False, subagents='sonnet', env={})
        assert p.setting_changes == {} and SUBAGENT_KEY not in json.dumps(p.settings_after)

    def test_the_command_shows_it_before_writing(self, home, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv(SUBAGENT_KEY, raising=False)
        assert main(['on', '--sonnet-subagents', '--dry-run']) == 0
        assert f'{SUBAGENT_KEY}: sonnet' in capsys.readouterr().out
        assert not (home / '.claude' / 'settings.json').exists()
        assert main(['on', '--sonnet-subagents', '--shadow']) == 2
        assert main(['on', '--haiku-subagents', '--dry-run']) == 0
        out = capsys.readouterr().out
        assert f'{SUBAGENT_KEY}: haiku' in out and 'run on Haiku' in out
        with pytest.raises(SystemExit):
            main(['on', '--haiku-subagents', '--sonnet-subagents', '--dry-run'])

    def test_one_cheap_model_can_replace_the_other(self, home, tmp_path):
        """Only the one `on` set itself, and `off` still restores the original."""
        path = self.settings(home)
        self.on(tmp_path)
        apply(plan(cwd=tmp_path, subagents='haiku', env={SUBAGENT_KEY: 'sonnet'}))
        assert json.loads(path.read_text())['env'][SUBAGENT_KEY] == 'haiku'
        assert plan(cwd=tmp_path, subagents='haiku', env={}).setting_changes == {}
        apply(plan_off(cwd=tmp_path))
        assert path.read_text(encoding='utf-8') == self.ORIGINAL


class TestCheck:
    def test_on_keeps_the_command_by_project_and_off_takes_it_all_back(self, home, tmp_path):
        a, b = tmp_path / 'a', tmp_path / 'b'
        a.mkdir(), b.mkdir()
        apply(plan(cwd=a, check='make test', env={}))
        p = plan(cwd=b, check='npm test', env={})
        apply(p)
        kept = json.loads(p.config_path.read_text())['checks']
        assert kept == {str(a.resolve()): 'make test', str(b.resolve()): 'npm test'}
        assert (p.agents_path / 'checked-worker.md').is_file()
        apply(plan_off(cwd=b))
        assert json.loads(p.config_path.read_text())['checks'] == {}
        assert not (p.agents_path / 'checked-worker.md').exists()

    def test_each_project_can_have_its_own_worker_and_off_removes_both(self, home, tmp_path):
        a, b = tmp_path / 'a', tmp_path / 'b'
        a.mkdir(), b.mkdir()
        p = plan(cwd=a, check='make test', worker='sonnet', env={})
        apply(p)
        assert not (p.agents_path / 'checked-worker.md').exists()
        text = (p.agents_path / 'checked-worker-sonnet.md').read_text()
        assert 'name: checked-worker-sonnet\n' in text and 'model: sonnet\n' in text
        assert 'haiku' not in text.lower()
        apply(plan(cwd=b, check='npm test', env={}))
        assert (p.agents_path / 'checked-worker.md').is_file()
        assert plan(cwd=b, env={}).empty                    # a later `on` keeps both
        apply(plan_off(cwd=b))
        assert not list(p.agents_path.glob('checked-worker*'))

    @pytest.mark.parametrize('shared', [False, True])
    def test_an_older_install_comes_to_check_the_new_worker(self, home, tmp_path, shared):
        """Its matcher named one worker, so the other finished with nothing checking it."""
        p = plan(cwd=tmp_path, check='make test', env={})
        apply(p)
        blob = json.loads(p.settings_path.read_text())
        group = blob['hooks']['SubagentStop'][0]
        group['matcher'] = 'checked-worker'
        theirs = {'type': 'command', 'command': 'say done'}
        if shared:
            group['hooks'].append(theirs)
        p.settings_path.write_text(json.dumps(blob))
        p = plan(cwd=tmp_path, check='make test', worker='sonnet', env={})
        assert any('now for' in c for c in p.hook_changes)
        apply(p)
        groups = json.loads(p.settings_path.read_text())['hooks']['SubagentStop']
        assert groups[-1]['matcher'] == 'checked-worker|checked-worker-sonnet'
        assert 'worker_check' in groups[-1]['hooks'][0]['command'] and len(groups[-1]['hooks']) == 1
        if shared:
            assert groups[0] == {'matcher': 'checked-worker', 'hooks': [theirs]}
        assert plan(cwd=tmp_path, env={}).empty

    def test_two_copies_of_the_check_become_one(self, home, tmp_path):
        """Each would run the suite, at once and in one folder."""
        p = plan(cwd=tmp_path, check='make test', env={})
        apply(p)
        blob = json.loads(p.settings_path.read_text())
        (group,) = blob['hooks']['SubagentStop']
        blob['hooks']['SubagentStop'] = [{**group, 'matcher': 'checked-worker'}, 'odd', group]
        p.settings_path.write_text(json.dumps(blob))
        apply(plan(cwd=tmp_path, env={}))
        assert json.loads(p.settings_path.read_text())['hooks']['SubagentStop'] == ['odd', group]
        assert plan(cwd=tmp_path, env={}).empty

    @pytest.mark.parametrize('odd', [{'command': ['x'], 'worker': 'sonnet'}, ['x'], 5, True])
    def test_no_worker_is_installed_for_an_entry_that_is_no_check(self, home, tmp_path, odd):
        (home / '.claude').mkdir(exist_ok=True)
        (home / '.claude' / 'adder.json').write_text(json.dumps({'checks': {'/x': odd}}))
        assert not [n for n in plan(cwd=tmp_path, env={}).agent_writes if 'checked' in n]

    def test_changing_the_command_keeps_the_projects_worker(self, home, tmp_path):
        apply(plan(cwd=tmp_path, check='make test', worker='sonnet', env={}))
        kept = plan(cwd=tmp_path, check='make all', env={}).config_after['checks']
        assert kept == {str(tmp_path.resolve()): {'command': 'make all', 'worker': 'sonnet'}}
        back = plan(cwd=tmp_path, check='make all', worker='haiku', env={}).config_after['checks']
        assert back == {str(tmp_path.resolve()): 'make all'}

    def test_a_worker_needs_a_check(self, tmp_path, capsys):
        assert main(['on', '--worker', 'sonnet']) == 2

    def test_the_worker_is_not_installed_without_a_check(self, tmp_path):
        assert 'checked-worker.md' not in plan(cwd=tmp_path, env={}).agent_writes

    def test_a_shared_file_and_a_shadow_run_never_get_it(self, tmp_path, capsys):
        p = plan(cwd=tmp_path, user=False, check='make test', env={})
        assert 'checks' not in p.config_after and 'checked-worker.md' not in p.agent_writes
        assert any('own config' in w for w in p.warnings)
        assert main(['on', '--check', 'make test', '--shadow']) == 2

    def test_only_a_check_installs_its_hooks_and_a_later_on_keeps_them(self, home, tmp_path):
        assert 'SubagentStop' not in plan(cwd=tmp_path, env={}).settings_after['hooks']
        apply(plan(cwd=tmp_path, check='make test', env={}))
        assert plan(cwd=tmp_path, env={}).empty
        # The plugin has its own, which an update of it cannot leave pointing nowhere.
        p = plan(cwd=tmp_path, plugin=True, env={})
        assert 'hooks' not in p.settings_after and p.config_after['checks']
        (group,) = plan(cwd=tmp_path, env={}).settings_after['hooks']['SubagentStop']
        assert group['matcher'] == 'checked-worker|checked-worker-sonnet' and group['hooks'][0]['timeout'] == 600

    def test_status_sees_when_nothing_checks_the_worker(self, home, tmp_path):
        apply(plan(cwd=tmp_path, env={}))
        assert auto_status(cwd=tmp_path).active and not auto_status(cwd=tmp_path).checks
        apply(p := plan(cwd=tmp_path, check='make test', env={}))
        assert auto_status(cwd=tmp_path).active
        blob = json.loads(p.settings_path.read_text())
        del blob['hooks']['SubagentStop']
        p.settings_path.write_text(json.dumps(blob))
        s = auto_status(cwd=tmp_path)
        assert not s.active and s.hooks_missing == ['worker_check.py (SubagentStop)']
        p.settings_path.write_text('{"hooks": [1]}')
        assert not auto_status(cwd=tmp_path).active           # odd, and never an error

    def test_a_check_for_part_of_a_repository_says_so(self, home, tmp_path):
        (tmp_path / '.git').mkdir()
        (tmp_path / 'sub').mkdir()
        assert any('covers sessions' in w for w in
                   plan(cwd=tmp_path / 'sub', check='x', env={}).warnings)
        assert not any('covers sessions' in w for w in
                       plan(cwd=tmp_path, check='x', env={}).warnings)
