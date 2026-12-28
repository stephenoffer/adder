"""`adder auto`: turn the thing on, in one command, and say what it now does.

Everything else in this repository is a report you have to run. The parts that
act without being asked -- the PreToolUse guard, the PreCompact learner, the
prompt advisor -- were shipped as a JSON block you were expected to merge into
`settings.json` yourself, plus a `--learn` you were expected to remember. The
tool's own benchmark measured the result: **1.6x installed, 6.4x if you follow
what the reports say**, and it said in as many words that nothing enforced the
gap. A saving that depends on the user pasting configuration is a saving most
users do not get.

So this writes the configuration, and it is the only module here that writes
anything outside a path the user named. Three rules follow from that, and each
one is a test:

* **It shows the change before it makes it.** `plan()` is pure and returns the
  exact before/after; `apply()` is the only function that touches disk.
* **It backs up what it edits**, once, next to the original.
* **It is reversible.** `adder auto off` removes precisely what `on` added and
  leaves anything it did not write alone. An activation you cannot undo is one
  people will not try.

What it deliberately does not do is start a background process. Nothing here
runs on a timer or holds a socket: "in the background" means the hooks the
harness already calls, on events it already fires, costing nothing when there
is nothing to say. A daemon would be a second thing to trust, and the whole
argument of this tool is that the cheapest work is the work that does not
happen.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from adder.core.settings import PROJECT_FILE, project_file, user_file
from adder.decide import guard
from adder.util.launch import BOOT, module_args

if TYPE_CHECKING:
    import argparse

# The three hooks, in the order they matter. `event` is the Claude Code hook
# event; `matcher` is only meaningful for PreToolUse.
#
# The advisor is included because the largest measured lever -- splitting a
# session -- is the one no hook can take on its own. It is the only lever here
# that still ends in a human deciding, so the least the tool can do is put the
# price in front of them at the moment it applies.
HOOKS: tuple[dict, ...] = (
    {'script': 'pretooluse_read_guard.py', 'name': 'read-guard',
     'module': 'adder.decide.hooks.pretooluse_read_guard', 'event': 'PreToolUse',
     'matcher': '|'.join(guard.OBSERVED),
     'does': 'prices, and can refuse, a call before its result lands in context'},
    {'script': 'posttooluse_confirm.py', 'name': 'read-confirm',
     'module': 'adder.decide.hooks.posttooluse_confirm', 'event': 'PostToolUse',
     'matcher': 'Read|Bash',
     'does': 'counts a read as in context only once its whole result has landed'},
    {'script': 'precompact_learn.py', 'name': 'compact-learn',
     'module': 'adder.decide.hooks.precompact_learn', 'event': 'PreCompact',
     'matcher': '',
     'does': 'forgets what compaction drops, and re-learns result sizes'},
    {'script': 'session_cost_advisor.py', 'name': 'cost-advisor',
     'module': 'adder.decide.hooks.session_cost_advisor', 'event': 'UserPromptSubmit',
     'matcher': '',
     'does': 'prices compaction against a restart, once a session is expensive'},
)
# Installed by `--check`, and only for as long as a project has one. The plugin
# always declares them, and with no check they do nothing: written to settings.json
# from a plugin they would name the folder of the version that wrote them, and go
# quiet, with workers unchecked, when an update replaced it.
CHECK_HOOKS: tuple[dict, ...] = (
    {'script': 'worker_check.py', 'name': 'worker-check',
     'module': 'adder.decide.hooks.worker_check', 'event': 'SessionStart',
     'matcher': '',
     'does': 'tells a session in a project with a check about the checked worker'},
    {'script': 'worker_check.py', 'name': 'worker-check',
     'module': 'adder.decide.hooks.worker_check', 'event': 'SubagentStop',
     'matcher': 'checked-worker|checked-worker-sonnet', 'timeout': 600,
     'does': 'runs your check before that worker may finish'},
)
BACKUP_SUFFIX = '.adder.bak'
# Seconds each hook entry is given. Written explicitly rather than inherited,
# and the number is not a guess: the read guard is the slow one, it matches
# `Bash`, and it measures 159ms flat here even on the path that parses a
# transcript. Claude Code's default is 60s, so without this a hook that hangs
# -- a stalled NFS mount under `~/.claude`, a state file on a dead volume --
# stalls every tool call in the session for a minute before the harness gives
# up. At 5s the same hang costs five seconds once and then skips, which is what
# a component that fails open should do with time as well as with errors.
HOOK_TIMEOUT_S = 5
# The agent definitions, which are the other half of "installed and changed
# nothing". `adder bench` prices the hooks and these together and the pair is
# what its headline multiple means -- on the author's history nearly all of the
# 1.02x is the tier files, so activation that installed one
# and not the other would be quoting a number it does not deliver.
#
# `Explore` is first because it is the one that needs no routing decision from
# anybody: it overrides a built-in that already runs on every exploration, and
# exploration is read-heavy work in a throwaway context, which is the one place
# a cheap model costs nothing in cache.
AGENTS: tuple[str, ...] = ('Explore.md', 'route-t0.md', 'route-t1.md', 'route-t2.md')
# Installed by `--check` alone: without a check it is a cheap model nobody verifies.
WORKER = 'checked-worker.md'
# The same agent on Sonnet. Made from WORKER rather than shipped, so the two cannot
# drift and the plugin does not list an agent hardly anyone asked for.
WORKER_SONNET = 'checked-worker-sonnet.md'
CHECKS_KEY = 'checks'
# The skills, keyed by their directory in the package and mapped to the name
# they are installed under. Two names because two installers read the same
# files: the plugin namespaces a skill by its directory (`/adder:doctor`), and a
# copy in `~/.claude/skills` is named by the directory it is copied to, where
# the prefix is what keeps `/doctor` from colliding with somebody else's.
# `route` installs as plain `adder` because `/adder` is the name the docs and
# three releases of muscle memory use.
SKILLS: dict[str, str] = {'route': 'adder', 'doctor': 'adder-doctor',
                          'context': 'adder-context', 'init': 'adder-init'}

# The thresholds an enforcing guard runs at, and why they are not the advisory
# ones. All three were swept with `guard.replay` over 595,470 recorded tool calls
# on the author's machine; `adder auto on --tune` re-derives them from yours, which
# is the only reason it is honest to ship them as constants.
#
#   floor   fires    gate   refusals   prevented   overhead     net   parses
#   2,000      15   $0.25        855        $328      $3.72    $338      15%
#     800      60   $0.25        892        $341      $3.94    $352      46%
#     800      60   $0.10      7,039        $969     $31.84    $957      45%
#     800     200   $0.10      8,177      $1,121     $37.85  $1,107      45%
#     800   1,000   $0.10      8,177      $1,121     $37.85  $1,107      45%
#     300     200   $0.10      8,178      $1,121     $37.88  $1,107      65%
#
# An upper bound: a replay does not charge the turn that issues the replacement.
# The $0.25 gate exists to stop the guard *interrupting* over small change, and a
# refusal is not an interruption, so under enforcement it comes down to $0.10. The
# 15-fire ceiling was sized for a guard that talks; past 200 nothing more is found.
# A floor under 800 finds nothing more either, and parses a transcript more often.
ENFORCING_THRESHOLDS: dict[str, float | int] = {
    'guard_min_tokens': 800,
    'guard_min_cost': 0.10,
    'guard_max_fires': 200,
}
# What `--tune` sweeps. Deliberately small: each point is a full replay of
# every recorded tool call, and the shape of the answer is a plateau rather
# than a peak, so four well-chosen points find it. The last one is the
# latency trade, included so the report can show what it would buy.
TUNE_GRID: tuple[tuple[int, float], ...] = (
    (2000, 0.25), (800, 0.25), (800, 0.10), (300, 0.10))
# How much better a point has to be before it is worth tripling the share of
# tool calls that stop to parse a transcript. Within this margin the sweep
# prefers the quieter setting, because the difference is inside the precision
# of the size model that produced it.
MATERIAL_MARGIN = 0.05
# What `--sonnet-subagents` and `--haiku-subagents` set in `settings.json`: the model for
# subagents that name none. Opt-in, because each trades capability for price.
SUBAGENT_KEY = 'CLAUDE_CODE_SUBAGENT_MODEL'
# What `--compact-sooner` sets: Claude Code compacts when a context nears this many
# tokens, about 33K short of it, and near 400K when nothing is set. It is the part
# of the restart lever that needs nobody. It was left out for saving only 2-4%,
# which is more than the whole default install does. Opt-in, because a compaction
# can drop something the agent then has to read again.
WINDOW_KEY = 'autoCompactWindow'
WINDOW = 280_000
WINDOW_ENV = 'CLAUDE_CODE_AUTO_COMPACT_WINDOW'
# What `--pause-cold` sets. adder's own setting, so it goes in adder's file.
PAUSE_KEY = 'pause_cold'
# Where `.adder.json` records what `on` set, so `off` removes that and never a
# value the user chose. A setting has no script name in it to recognise.
RECORD = 'auto_wrote'


def hooks_dir(repo: Path | None = None) -> Path:
    """Where the hook scripts live -- inside the package, wherever it is installed."""
    return guard.hook_path(repo).parent


def agents_dir(repo: Path | None = None) -> Path:
    """Where the agent definitions live. Beside the hooks, and for the same reason.

    Both used to be read out of `.claude/` in the checkout root, which meant
    activation from a `pip install` found neither: it wrote three hooks pointing
    at absent files and copied zero agents, while reporting a plan that looked
    complete. `agent_plan` skips a source that is not there, so the missing half
    of the headline multiple was silent as well as absent.
    """
    return hooks_dir(repo).parent / 'agents'


def skills_dir(repo: Path | None = None) -> Path:
    """Where the skills live: in the package, so a wheel carries them.

    They were in `.claude/skills/` for as long as the hooks were in
    `.claude/hooks/`, with the same result one release later: `pip install`
    delivered a tool whose reports the agent could not reach without the user
    typing the command themselves.
    """
    return hooks_dir(repo).parent / 'skills'


def skill_plan(target: Path, *, repo: Path | None = None) -> tuple[list[str], list[str]]:
    """Which skills would be copied into `target`, and which are left alone.

    The same never-overwrite rule as `agent_plan`, for the same reason. Names
    returned are the installed names, `<name>/SKILL.md` under `target`.
    """
    write, skip = [], []
    for src_name, name in SKILLS.items():
        src = skills_dir(repo) / src_name / 'SKILL.md'
        if not src.is_file():
            continue
        dst = target / name / 'SKILL.md'
        if not dst.exists():
            write.append(name)
        elif dst.read_text(encoding='utf-8', errors='replace') != \
                src.read_text(encoding='utf-8', errors='replace'):
            skip.append(name)
    return write, skip


def skill_removals(target: Path, *, repo: Path | None = None) -> list[str]:
    """Installed skills that are still exactly what we shipped.

    Unlike the agent files, `off` does remove these. A skill's description is
    resident in every session whether or not it is ever used, so leaving four
    of them behind is a small per-turn charge for a tool the user just turned
    off. A copy that differs has been edited and is somebody's now; it stays.
    """
    out = []
    for src_name, name in SKILLS.items():
        src = skills_dir(repo) / src_name / 'SKILL.md'
        dst = target / name / 'SKILL.md'
        try:
            if dst.read_bytes() == src.read_bytes():
                out.append(name)
        except OSError:
            continue
    return out


def agent_removals(target: Path, *, repo: Path | None = None) -> list[str]:
    """Installed agent files that are still exactly what we shipped.

    They used to stay behind on `off` as costing "nothing without the hooks".
    That was not true of `Explore.md`: it overrides a built-in and pins every
    exploration to Haiku, which is a change of model, hooks or no hooks, and
    `off` is documented as reversing `on`. A copy that differs is somebody's
    now and stays, by the same rule as the skills.
    """
    out = []
    for name in (*AGENTS, WORKER, WORKER_SONNET):
        try:
            if (target / name).read_text(encoding='utf-8', errors='replace') == agent_text(name, repo):
                out.append(name)
        except OSError:
            continue
    return out


def agent_text(name: str, repo: Path | None = None) -> str:
    """What we install under this name. OSError if the package has no such file."""
    if name != WORKER_SONNET:
        return (agents_dir(repo) / name).read_text(encoding='utf-8', errors='replace')
    return (agent_text(WORKER, repo)
            .replace('name: checked-worker\n', 'name: checked-worker-sonnet\n', 1)
            .replace('model: haiku\n', 'model: sonnet\n', 1))


def plugin_enabled(cwd: Path | str | None = None) -> bool:
    """Is the adder Claude Code plugin enabled here? Read-only; never raises.

    It matters because plugin hooks and `settings.json` hooks are merged with
    no deduplication: the same guard declared in both places runs twice on
    every tool call, charges its overhead twice, and counts every refusal
    twice in the ledger `auto status` reports. The detection lives in
    `core.claude`, because routing needs it too.
    """
    from adder.core.claude import plugin_enabled as _enabled

    return _enabled(cwd)


def plugin_hooks() -> dict:
    """The plugin's `hooks/hooks.json`, derived from `HOOKS` and `CHECK_HOOKS`.

    Checked in rather than generated at install, because a plugin is a
    directory Claude Code reads and there is no install step to run code in.
    A test compares the file to this, so the two cannot drift: a matcher that
    grew a tool here and not there would leave plugin users unguarded on it.
    The command goes through the plugin's own `bin/adder`, which finds a
    Python new enough to run the package without anything installed.
    """
    hooks: dict[str, list] = {}
    for h in (*HOOKS, *CHECK_HOOKS):
        group: dict = {'hooks': [{
            'type': 'command',
            'command': f'"${{CLAUDE_PLUGIN_ROOT}}/bin/{ADDER_EXE}" hook {h["name"]}',
            'timeout': h.get('timeout', HOOK_TIMEOUT_S)}]}
        if h['matcher']:
            group = {'matcher': h['matcher'], **group}
        hooks.setdefault(str(h['event']), []).append(group)
    return {'hooks': hooks}


def double_registered(cwd: Path | str | None = None) -> list[Path]:
    """Settings files that declare our hooks while the plugin also does."""
    return guard.installed_in(cwd) if plugin_enabled(cwd) else []


def _workers(checks: object) -> tuple[str, ...]:
    """The worker files the registered checks need."""
    from adder.decide.hooks.worker_check import entry

    known = map(entry, checks.values() if isinstance(checks, dict) else ())
    agents = {found[1] for found in known if found}
    return tuple(name for name in (WORKER, WORKER_SONNET) if name.removesuffix('.md') in agents)


def agent_plan(target: Path, *, repo: Path | None = None,
               names: tuple[str, ...] = AGENTS) -> tuple[list[str], list[str]]:
    """Which agent files would be written, and which are left alone.

    Never overwrites. A user may have their own `Explore` they rely on, and
    silently replacing it during a command whose subject is cost would be the
    worst kind of surprise -- it changes what a built-in does, in a file they
    did not know we knew about. An existing file is reported and skipped, and
    the report says so rather than pretending the install was complete.
    """
    write, skip = [], []
    for name in names:
        try:
            text = agent_text(name, repo)
        except OSError:
            continue
        dst = target / name
        if not dst.exists():
            write.append(name)
        elif dst.read_text(encoding='utf-8', errors='replace') != text:
            skip.append(name)
    return write, skip


ADDER_EXE = 'adder'
# Not `adder-cli`: PyPI has no such package until the first upload (docs/releasing.md), and
# a name nobody holds is one anybody can take.
INSTALL_FROM = 'git+https://github.com/stephenoffer/adder'


def console_script() -> str | None:
    """Path to an `adder` executable on PATH, or None.

    Only used to decide whether a project-scope install can honestly write the
    portable command form. A `.claude/settings.json` that names `adder` and is
    committed only works for contributors who have `adder-cli` installed, and
    the one machine we can check that on is this one.
    """
    return shutil.which(ADDER_EXE)


def hook_command(h: dict, repo: Path | None = None, *, portable: bool = False) -> str:
    """The shell command that runs one hook.

    Two forms, and the choice is the difference between a file that stays on
    this machine and a file that gets committed.

    A **user-scope** install writes `<sys.executable> -P -m adder.decide.hooks.X`.
    The interpreter is absolute on purpose -- `guard.interpreter` explains why
    a bare `python3` is wrong, and on macOS it is routinely a 3.9 that cannot
    import this package at all -- and `~/.claude/settings.json` never leaves
    the machine that interpreter is correct for. What it no longer carries is
    the absolute path of the *script*, so a checkout that moves, or a
    reinstall, does not leave three hooks pointing at nothing.

    A **project-scope** install writes `adder hook X`, which resolves through
    PATH to each contributor's own console script -- and a console script
    carries its own interpreter in its shebang, so the portable form is the
    correct-interpreter form too. It costs an `adder.cli` import per tool call,
    which is why it is not what user scope gets.
    """
    if portable:
        # `|| true` because this line gets committed and then run by whatever
        # adder each contributor has. One from before `adder hook` existed exits
        # 2 on the unknown command, and to Claude Code 2 is "block": every Read
        # and Bash refused, every prompt erased. No hook here signals through its
        # exit status -- a refusal is JSON on stdout -- so nothing is lost.
        return f"PYTHONPATH= {ADDER_EXE} hook {h['name']} || true"
    interp = guard.interpreter()
    return f"{_pythonpath_prefix(interp)}{interp} {shlex.join(module_args(h['module']))}"


# `adder/decide/auto.py` -> the directory `import adder` has to find.
_PACKAGE_PARENT = Path(__file__).resolve().parents[2]


@functools.lru_cache(maxsize=4)
def _pythonpath_prefix(interp: str) -> str:
    """`PYTHONPATH=<checkout> ` when `interp` cannot find this package alone.

    `-P -m adder...` imports from the interpreter's own path alone. From a
    checkout with no `pip install`, which CLAUDE.md says must work, that does
    not find the package, and every hook exited 1 with `No module named 'adder'`,
    a non-blocking error, so no call was ever guarded and `auto status` still
    said ON. Asked once, at install time, of a fresh interpreter started away
    from the checkout -- and a different copy of adder counts as not found,
    since the hooks have to run the one that wrote them.
    """
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    probe = ("import adder, os; "
             "print(os.path.dirname(os.path.dirname(os.path.abspath(adder.__file__))))")
    try:
        r = subprocess.run([interp, "-c", probe], cwd=os.path.abspath(os.sep), env=env,
                           capture_output=True, text=True, timeout=20, check=False)
        found = Path(r.stdout.strip()).resolve() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        found = None
    if found == _PACKAGE_PARENT:
        return "PYTHONPATH= "       # an empty entry in it is the working directory
    return f"PYTHONPATH={shlex.quote(str(_PACKAGE_PARENT))} "


def _is_ours(command: str, *only: dict) -> bool:
    """Does this hook command run one of our hooks, in any form, whoever wrote it?"""
    return any(guard.runs_hook(str(command), h['script'], h['module'], h['name'])
               for h in only or (*HOOKS, *CHECK_HOOKS))


def _as_written(command: str, h: dict) -> bool:
    """Is this a line some version of `on` wrote for `h`, and nothing else?

    The only lines `on` may rewrite and `off` may delete.

    One with anything added to it is the user's, and is left alone. So is a script
    that shares our name but does not run adder, or that cannot be told apart
    because its path needs the shell or the working directory: `on` never wrote one.
    """
    try:
        words = shlex.split(command)
    except ValueError:
        return False
    if words and words[0].startswith("PYTHONPATH="):
        entries = words[0].partition("=")[2]
        where = Path(entries)
        # Only ever one checkout, or nothing. It may have moved since. The `:` of a Windows
        # drive read as two, and `off` left every hook it had been asked to remove. Any
        # other `:` is a second folder there too, since the shell is Git Bash.
        folder = re.sub(r"^[A-Za-z]:(?=[\\/])", "", entries) if os.pathsep == ";" else entries
        if ":" in folder or os.pathsep in folder or (
                str(where) != "." and where.is_dir() and not (where / "adder" / "decide").is_dir()):
            return False
        words = words[1:]
    portable = [ADDER_EXE, "hook", h["name"]]
    if words in (portable, [*portable, "||", "true"]):
        return True
    if not words or not re.fullmatch(r"python[\d.]*t?(\.exe)?", Path(words[0]).name.lower()):
        return False
    rest = words[1:]
    if len(rest) == 1 and not Path(rest[0]).root:          # `/x` has no drive on Windows
        return False
    return (rest in (["-m", h["module"]], ["-P", "-m", h["module"]])
            or rest == ["-c", BOOT.format(module=h["module"])]
            or (len(rest) == 1 and Path(rest[0]).name == Path(str(h["script"])).name
                and guard.ships_hook(Path(rest[0]))))


def _written_by_us(command: str) -> bool:
    return any(_as_written(str(command), h) for h in (*HOOKS, *CHECK_HOOKS))


def _read_json(path: Path) -> dict:
    """A settings file as a dict. Anything unreadable is treated as absent.

    Not `{}` on a *parse* failure -- see `merge`. Returning empty for a file
    that exists but is malformed would mean overwriting somebody's settings
    with only ours, which is the worst thing this module could do.
    """
    try:
        blob = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return blob if isinstance(blob, dict) else {}


def _parses(path: Path) -> bool:
    """Is this file safe to edit -- absent, or present and valid JSON?"""
    if not path.exists():
        return True
    try:
        return isinstance(json.loads(path.read_text(encoding='utf-8')), dict)
    except (OSError, ValueError):
        return False


def merge(settings: dict, *, repo: Path | None = None, portable: bool = False,
          which: tuple[dict, ...] = HOOKS) -> tuple[dict, list[str]]:
    """Settings with our hooks added. Returns the new dict and what changed.

    Pure, and it never reorders or drops anything it did not add: the file
    belongs to the user and may hold hooks from three other tools. A hook that is
    already declared is only brought up to date, so running `on` twice is the
    same as running it once.
    """
    out = json.loads(json.dumps(settings)) if settings else {}
    changed: list[str] = []
    hooks = out.setdefault('hooks', {})
    if not isinstance(hooks, dict):
        return settings, []
    for h in which:
        event = str(h['event'])
        groups = hooks.setdefault(event, [])
        if not isinstance(groups, list):
            continue
        mine = [entry for g in groups if isinstance(g, dict)
                and isinstance(g.get('hooks'), list)
                for entry in g['hooks']
                if isinstance(entry, dict) and _is_ours(entry.get('command', ''))]
        if mine:
            # A line from an earlier version is upgraded in place. Skipping it as
            # already installed left exactly the installs each fix was for: a
            # portable line that could exit 2 and block every call, and an `-m`
            # that imports from the project it runs in.
            now = hook_command(h, repo, portable=portable)
            for entry in mine:
                was = str(entry.get('command', ''))
                if was != now and _as_written(was, h):
                    entry['command'] = now
                    changed.append(f"{event}: {h['script']} (updated)")
            if h in CHECK_HOOKS and h['matcher'] and _rematch(groups, h):
                changed.append(f"{event}: {h['script']} (now for {h['matcher']})")
            continue
        group: dict = {'hooks': [{'type': 'command',
                                  'command': hook_command(h, repo, portable=portable),
                                  'timeout': h.get('timeout', HOOK_TIMEOUT_S)}]}
        if h['matcher']:
            group = {'matcher': h['matcher'], **group}
        groups.append(group)
        changed.append(f"{event}: {h['script']}")
    return out, changed


def _rematch(groups: list, h: dict) -> bool:
    """Bring the matcher of the line that checks a worker up to date. Did it change?

    An old one names fewer workers, and the rest finished unchecked while `status` said
    all was well. The read guard's is left alone: narrowing that is a user's choice,
    and costs them a saving and nothing else.
    """
    ours = []
    for g in groups:
        for e in (g.get('hooks') if isinstance(g, dict) and isinstance(g.get('hooks'), list) else ()):
            if isinstance(e, dict) and _as_written(str(e.get('command', '')), h):
                ours.append((g, e))
    if not ours or (len(ours) == 1 and ours[0][0].get('matcher') == h['matcher']):
        return False
    # One line, in a group of its own. Two would run the suite twice at once.
    for g, e in ours:
        g['hooks'] = [x for x in g['hooks'] if x is not e]
    groups[:] = [g for g in groups if not any(g is held and not g['hooks'] for held, _ in ours)]
    groups.append({'matcher': h['matcher'], 'hooks': [ours[0][1]]})
    return True


def unmerge(settings: dict) -> tuple[dict, list[str]]:
    """Settings without the lines `on` wrote, and nothing else touched."""
    out = json.loads(json.dumps(settings)) if settings else {}
    changed: list[str] = []
    hooks = out.get('hooks')
    if not isinstance(hooks, dict):
        return out, []
    # Only what this removal emptied is deleted. An event list, or a `hooks`
    # object, that was already empty is the user's, and deleting it too meant
    # `on` then `off` did not give back the file that was there before.
    emptied = False
    for event, groups in list(hooks.items()):
        if not isinstance(groups, list):
            continue
        kept_groups = []
        removed_here = False
        for g in groups:
            if not isinstance(g, dict):
                kept_groups.append(g)
                continue
            entries = g.get('hooks')
            if not isinstance(entries, list):
                kept_groups.append(g)
                continue
            kept = [e for e in entries
                    if not (isinstance(e, dict) and _written_by_us(e.get('command', '')))]
            for e in entries:
                if isinstance(e, dict) and _written_by_us(e.get('command', '')):
                    changed.append(f"{event}: {Path(str(e.get('command'))).name}")
            if len(kept) == len(entries):
                kept_groups.append(g)
                continue
            removed_here = True
            if not kept:
                continue                      # the group held nothing else
            kept_groups.append({**g, 'hooks': kept})
        if kept_groups or not removed_here:
            hooks[event] = kept_groups
        else:
            hooks.pop(event)                  # do not leave an empty event behind
            emptied = True
    if not hooks and emptied:
        out.pop('hooks', None)
    return out, changed


def _env_of(settings: dict) -> dict:
    env = settings.get('env')
    return env if isinstance(env, dict) else {}


def add_subagent_model(settings: dict, env: dict[str, str], model: str,
                       ours: object = None) -> tuple[dict, dict, list[str]]:
    """`settings` with subagents defaulting to `model`: (after, what was set, notes).

    Only where nothing is set already, in the file or the environment, except `ours`,
    what an earlier `on` set: a model somebody chose is left alone, and the plan says so.
    """
    out = json.loads(json.dumps(settings))
    had = _env_of(out).get(SUBAGENT_KEY)
    if not had and env.get(SUBAGENT_KEY):
        return out, {}, [(f'{SUBAGENT_KEY} is {env[SUBAGENT_KEY]!r} in this shell, not in '
                          'settings.json; left alone. If you did not set it, an open session '
                          'may have: run this again from a new terminal.')]
    if had and (had == model or had != ours):
        return out, {}, [f'{SUBAGENT_KEY} is already {had!r}; left alone.']
    if not isinstance(out.setdefault('env', {}), dict):
        return out, {}, ['`env` in settings.json is not an object; subagent model not set.']
    out['env'][SUBAGENT_KEY] = model
    return out, {SUBAGENT_KEY: model}, []


def add_compact_window(settings: dict, env: dict[str, str]) -> tuple[dict, dict, list[str]]:
    """`settings` compacting sooner: (after, what was set, notes).

    As above: a window somebody chose stays. `/autocompact` saves one per model
    under `modelSettings`, and that one would outrank this.
    """
    out = json.loads(json.dumps(settings))
    models = out.get('modelSettings')
    if WINDOW_KEY in out:
        return out, {}, [f'{WINDOW_KEY} is already {out[WINDOW_KEY]!r}; left alone.']
    chosen = [{**env, **_env_of(out)}.get(WINDOW_ENV),
              *(m.get(WINDOW_KEY) for m in (models.values() if isinstance(models, dict) else ())
                if isinstance(m, dict))]
    had = next((c for c in chosen if c), None)
    if had:
        return out, {}, [f'an auto-compact window is already set ({had}); left alone.']
    out[WINDOW_KEY] = WINDOW
    return out, {WINDOW_KEY: WINDOW}, []


def remove_settings(settings: dict, wrote: object) -> tuple[dict, dict]:
    """`settings` without what `on` recorded setting: (after, removed).

    A value that no longer matches the record was changed since, and stays.
    """
    out = json.loads(json.dumps(settings))
    env, removed = _env_of(out), {}
    for key, where in ((SUBAGENT_KEY, env), (WINDOW_KEY, out)):
        mine = wrote.get(key) if isinstance(wrote, dict) else None
        if mine and where.get(key) == mine:
            del where[key]
            removed[key] = mine
    if SUBAGENT_KEY in removed and not env:
        del out['env']
    return out, removed


@dataclass
class Tuning:
    """One point of the threshold sweep, priced against recorded calls."""
    min_tokens: int
    min_cost: float
    refusals: int
    prevented: float
    promised: float
    overhead: float
    parse_rate: float

    @property
    def net(self) -> float:
        return self.prevented + self.promised - self.overhead


def tune(root=None, *, level: str = 'full', grid=TUNE_GRID) -> list[Tuning]:
    """Re-derive the enforcing thresholds from this machine's own transcripts.

    The shipped constants are a measurement of one workload. Somebody whose
    sessions are short, or who reads few large files, has a different answer --
    and the guard's whole argument against the version that preceded it was
    that it assumed a number instead of measuring one. This is that argument
    applied to its own configuration.

    Expensive on purpose: every point replays every recorded tool call, so it
    is a flag on activation and never something a report does behind your back.
    """
    out = []
    for min_tokens, min_cost in grid:
        # `replace`, not a re-construction from a hand-listed set of fields.
        # The hand-listed version dropped every field added after it was
        # written -- `guard_narrow`, `guard_route`, and now the per-tool floors
        # -- so the sweep silently priced a guard configured differently from
        # the one being tuned.
        cfg = replace(guard.Settings.resolve(), min_tokens=min_tokens,
                      min_cost=min_cost, enforce=level,
                      max_fires=int(ENFORCING_THRESHOLDS['guard_max_fires']))
        r = guard.replay(root, cfg=cfg)
        out.append(Tuning(min_tokens=min_tokens, min_cost=min_cost,
                          refusals=r.refusals, prevented=r.prevented,
                          promised=r.saving, overhead=r.overhead,
                          parse_rate=r.lookup_rate))
    return out


def best(points: list[Tuning]) -> Tuning | None:
    """The highest net, unless a quieter setting is within a rounding error of it.

    Not cosmetic. The lowest floor in the grid always finds at least as much
    money as the one above it and always parses more transcripts to do it, so
    a pure argmax over net would pick the noisiest setting every time, however
    small the margin. `MATERIAL_MARGIN` is the answer to "how much more money
    is worth tripling the latency", and inside it the difference is smaller
    than the precision of the size model that produced it anyway.

    Latency is not dollars. It matters because a hook people uninstall saves
    nothing, which is the same reason the guard prices its own sentences.
    """
    if not points:
        return None
    top = max(points, key=lambda t: t.net)
    if top.net <= 0:
        return top
    contenders = [t for t in points if t.net >= top.net * (1 - MATERIAL_MARGIN)]
    return sorted(contenders, key=lambda t: (t.parse_rate, -t.net))[0]


@dataclass
class Plan:
    """What activation would change, computed before anything is written."""
    settings_path: Path
    config_path: Path
    hook_changes: list[str] = field(default_factory=list)
    # Claude Code settings beside the hooks that this sets, or that `off` removes.
    setting_changes: dict = field(default_factory=dict)
    agents_path: Path = Path()
    agent_writes: list[str] = field(default_factory=list)
    agent_skips: list[str] = field(default_factory=list)
    skills_path: Path = Path()
    skill_writes: list[str] = field(default_factory=list)
    skill_skips: list[str] = field(default_factory=list)
    skill_removes: list[str] = field(default_factory=list)
    agent_removes: list[str] = field(default_factory=list)
    # The plugin supplies the hooks, the tier agents and the skills, so `on`
    # writes only what a plugin cannot: the level, and the `Explore` override.
    plugin: bool = False
    repo: Path | None = None
    user: bool = True
    level: str = 'certain'
    was_level: str = 'off'
    settings_after: dict = field(default_factory=dict)
    config_after: dict = field(default_factory=dict)
    config_before: dict = field(default_factory=dict)
    blocked: str = ''
    warnings: list[str] = field(default_factory=list)

    @property
    def config_changes(self) -> list[str]:
        """Every setting whose value this plan would change, as `k: old -> new`."""
        return [f'{k}: {self.config_before.get(k, "unset")} -> {v}'
                for k, v in sorted(self.config_after.items())
                if k != RECORD and self.config_before.get(k) != v]

    @property
    def empty(self) -> bool:
        return not self.hook_changes and not self.config_changes \
            and not self.setting_changes \
            and not self.agent_writes and not self.skill_writes \
            and not self.skill_removes and not self.agent_removes


def _override_warnings(env: dict[str, str] | None = None) -> list[str]:
    """Environment that would quietly defeat what we are about to install.

    `CLAUDE_CODE_SUBAGENT_MODEL_FORCE` puts one model on every subagent, so the
    tier agents route nothing. `CLAUDE_CODE_SUBAGENT_MODEL` alone did that too
    until Claude Code v2.1.251; it is now only the default for agents that name
    no model, so it no longer earns a warning.
    """
    env = os.environ if env is None else env
    out = []
    if env.get('CLAUDE_CODE_SUBAGENT_MODEL_FORCE') == '1':
        out.append('CLAUDE_CODE_SUBAGENT_MODEL_FORCE is set; it outranks agent '
                   'frontmatter, so delegated steps will not be routed.')
    if str(env.get('ADDER_GUARD_ENFORCE', '')).strip().lower() in ('off', '0', 'false'):
        out.append('ADDER_GUARD_ENFORCE is set to off in the environment, which '
                   'beats the config file this writes.')
    return out


def _tracked(base: Path, path: Path) -> bool:
    """Is this path inside a git working tree? Cheap, and never raises.

    Not `git ls-files`: the interesting case is a file that does not exist yet,
    so what matters is whether the directory it lands in is under version
    control, not whether it is already tracked.
    """
    try:
        path = path.resolve()
    except (OSError, ValueError):
        return False
    for parent in (base, *base.parents):
        if (parent / '.git').exists():
            try:
                path.relative_to(parent)
            except ValueError:
                return False
            return True
    return False


def _ignored(base: Path, name: str) -> bool:
    """Does some `.gitignore` at or above `base` name this file? Text match only.

    Deliberately crude, and the failure direction is a warning nobody needed
    rather than a warning nobody got.
    """
    for parent in (base, *base.parents):
        gi = parent / '.gitignore'
        try:
            if name in gi.read_text(encoding='utf-8', errors='replace'):
                return True
        except OSError:
            continue
        if (parent / '.git').exists():
            break
    return False


def _scope_warnings(base: Path, settings_path: Path, config_path: Path, *,
                    user: bool) -> list[str]:
    """What a project-scope install is about to put in somebody's repository.

    Silence here was the actual problem. The write was announced -- `plan`
    prints every path -- but not what those paths *are*: a hooks block inside a
    tracked settings file is configuration every other contributor inherits
    without asking for it, and two of the three files have no `.gitignore`
    entry anywhere.
    """
    if user:
        return []
    out: list[str] = []
    if _tracked(base, settings_path):
        out.append(f'{settings_path} is inside a git working tree. Hooks '
                   'declared there run for every contributor who checks this '
                   'branch out, and under `bypassPermissions` the hooks are '
                   'the only guardrail. `adder auto on` without `--project` '
                   'writes to ~/.claude instead.')
    untracked = [p.name for p in (config_path, settings_path.with_name(
        settings_path.name + BACKUP_SUFFIX)) if _tracked(base, p)
        and not _ignored(base, p.name)]
    if untracked:
        out.append('nothing ignores ' + ', '.join(untracked) + ' — add them to '
                   '.gitignore, or they land in the next commit.')
    if not console_script():
        out.append(f'no `{ADDER_EXE}` on PATH here, and a project-scope install '
                   'writes `adder hook ...` so that it works on machines other '
                   f'than this one. Install with `uv tool install {INSTALL_FROM}` (or '
                   'add the console script to PATH) before committing this.')
    return out


def _ephemeral(exe: str) -> bool:
    """Is this interpreter inside a throwaway environment (`uvx`, `pipx run`)?

    Both keep the environment in a cache they are free to collect. A user-scope
    install writes `sys.executable` into every hook, so activating from one of
    them works today and fails on every tool call the day the cache is pruned.
    """
    parts = [p.lower() for p in Path(exe).parts]
    uvx = 'uv' in parts and any(p.startswith('archive-v') for p in parts)
    pipx_run = 'pipx' in parts and any('cache' in p for p in parts)
    return uvx or pipx_run


def _interpreter_warnings(*, user: bool, plugin: bool, exe: str | None = None) -> list[str]:
    """The interpreter a user-scope hook will be pinned to, when it will not last."""
    import sys

    exe = sys.executable if exe is None else exe
    if not user or plugin or not _ephemeral(exe):
        return []
    return [(f'this adder runs from a temporary environment ({exe}), and the hooks '
             f'would be pinned to it. Install it to stay: `uv tool install {INSTALL_FROM}` '
             'or `pipx install` the same, then run this again.')]


def _with_session_settings(settings: dict, config: dict, env: dict[str, str] | None, *,
                           user: bool, subagents: str, compact: bool
                           ) -> tuple[dict, dict, list[str]]:
    """The settings with the model and window options in them, what was written, and notes."""
    after, wrote, notes = settings, {}, []
    record = config.get(RECORD)
    ours = record.get(SUBAGENT_KEY) if isinstance(record, dict) else None
    subagent_model = functools.partial(add_subagent_model, model=subagents, ours=ours)
    for asked, add, what in ((subagents, subagent_model, 'subagent model'),
                             (compact, add_compact_window, 'auto-compact window')):
        if asked and user:
            after, did, said = add(after, dict(os.environ if env is None else env))
            wrote, notes = {**wrote, **did}, notes + said
        elif asked:
            notes.append(f"the {what} is yours, not the repository's, so --project "
                         'does not write it.')
    return after, wrote, notes


def _with_own_choices(config: dict, base: Path, *, user: bool, pause: bool, check: str,
                      worker: str) -> tuple[dict, list[str]]:
    """The config with `--pause-cold` and `--check` in it, and what to tell the user.

    Both are one person's choices, so at project scope they are declined, not written.
    """
    tuned, notes = dict(config), []
    if pause and user:
        tuned[PAUSE_KEY] = True
    elif pause:
        notes.append("whether your prompts are held is yours, not the repository's, so "
                     '--project does not write it.')
    if check and user:
        before = tuned.get(CHECKS_KEY)
        had = before.get(str(base)) if isinstance(before, dict) else None
        worker = worker or (str(had.get('worker') or '') if isinstance(had, dict) else '')
        tuned[CHECKS_KEY] = {**(before if isinstance(before, dict) else {}), str(base):
                             {'command': check, 'worker': worker} if worker == 'sonnet' else check}
        if not (base / '.git').exists() and any((d / '.git').exists() for d in base.parents):
            notes.append(f'the check covers sessions started in {base} or below it, and not the '
                         'rest of the repository. Run this from the top of it to cover it all.')
    elif check:
        notes.append("the check runs on your machine, so it is kept in your own config. "
                     '--project does not write it.')
    return tuned, notes


def _no_hooks_here() -> str:
    """Why the configured harness would never fire these hooks, or '' when it would."""
    # `plan` writes Claude Code's hook block, and a hook block is only worth
    # writing to something that fires hooks. This command used to
    # write it whatever was driving: a Codex or Aider user configured their
    # harness, ran `auto on --full`, got a success message and three hooks
    # nothing would ever call. Silent non-function is the worst outcome
    # available here, because the reports keep working and look like proof
    # that it is on.
    from adder.core import harness as _harness
    from adder.core import settings as _settings
    from adder.decide.hooks import dialect

    h = _harness.get(_settings.get('harness'))
    if h.supports_hooks:
        return ''
    agent = h.name.split('-')[0]
    if agent in dialect.AGENTS:
        return (
            f"harness is {h.name!r}, which has its own hook file. This command writes "
            f"Claude Code's,\n"
            f"    so these would never fire.\n"
            f"    `adder hook --print-config {agent}` prints the block to paste. It "
            f"refuses a re-read of\n"
            f"    a file the context already holds.\n"
            + ("    Add `--check COMMAND --worker MODEL` for a worker your tests check.\n"
               if agent in dialect.CHECKERS else "") +
            "    If this is a Claude Code machine, set harness=claude-code "
            "in .adder.json or ADDER_HARNESS")
    return (
        f"harness is {h.name!r}, which does not run pre-tool-call hooks, "
        f"so these would never fire.\n"
        f"    The reports all work on {h.name} — `adder doctor`, `trace`, "
        f"`savings`, `carry` — and\n"
        f"    so does `adder policy` for placement. Enforcement needs a "
        f"harness that can refuse\n"
        f"    a tool call.\n"
        f"    If {h.name} does run hooks, describe it with ADDER_HARNESSES "
        f"and set supports_hooks;\n"
        f"    if this is a Claude Code machine, set harness=claude-code "
        f"in .adder.json or ADDER_HARNESS")


def plan(*, cwd: Path | str | None = None, level: str = 'certain', user: bool = True,
         repo: Path | None = None, env: dict[str, str] | None = None,
         thresholds: dict | None = None, plugin: bool | None = None,
         subagents: str = '', compact: bool = False, pause: bool = False,
         check: str = '', worker: str = '') -> Plan:
    """What `on` would do. Pure with respect to disk: it reads, never writes.

    `user` defaults to True, and the default moved. Project scope wrote three
    hooks and four agent definitions into `.claude/`, which is commonly tracked
    in git -- so the default install put a third-party hook inside somebody's
    committed security perimeter, and on a repository running
    `bypassPermissions` the hooks *are* the perimeter. It also dropped
    `.adder.json` and a `settings.json.adder.bak` into the tree, neither of
    which any `.gitignore` knows about.

    None of that is wrong to do deliberately; it is wrong to do by default, for
    a tool whose entire argument is that the cheapest work is the work that does
    not happen. `--project` still does it, and now says what it is touching.

    With the plugin enabled, `on` writes no hooks and instead removes any it
    wrote before, because the plugin already declares them and a second copy
    runs every hook twice. `plugin` overrides the detection, for tests.

    `subagents` is the model for subagents that name none, `sonnet` or `haiku`. User scope
    only: in a tracked file it would choose the model for everyone on the repository.
    `compact` sets a smaller auto-compact window, under the same rule. `pause`
    holds a prompt that would rebuild a large expired cache, and is the user's too.
    `check` is the command that tests the project at `cwd`; it installs the worker,
    on the model `worker` names, or the one this project already had.
    """
    base = Path(cwd or os.getcwd()).resolve()
    only_here = False
    if plugin is None:
        plugin = plugin_enabled(base)
        # Asked from the home folder, only the user-wide settings answer.
        only_here = user and plugin and not plugin_enabled(Path.home())
    settings_path = ((Path.home() / '.claude' / 'settings.json') if user
                     else base / '.claude' / 'settings.json')
    config_path = user_file() if user else (project_file(base) or base / PROJECT_FILE)
    current = _read_json(settings_path)
    after, changes = (unmerge(current) if plugin
                      else merge(current, repo=repo, portable=not user))
    config = _read_json(config_path)
    was = str(config.get('guard_enforce', 'off'))
    notes = []
    if only_here and changes:
        # These also serve every project the plugin is not enabled in. Removing
        # them from here left those with a checked worker that nothing checked.
        after, changes = current, []
        notes.append('the plugin is enabled in this project only, so your user-wide hooks stay for '
                     'the others, and each runs twice here. Enable the plugin user-wide, then '
                     'run this again to remove them.')
    after, wrote, said = _with_session_settings(
        after, config, env, user=user, subagents=subagents, compact=compact)
    notes += said
    tuned, said = _with_own_choices(config, base, user=user, pause=pause, check=check,
                                    worker=worker)
    notes += said
    # `full` moves the thresholds as well as the level. `certain` deliberately
    # does not: it refuses only the calls that admit nothing new, and how large
    # a call has to be before the guard *speaks* is a separate question that
    # the user's existing configuration already answers.
    if level == 'full':
        tuned.update(ENFORCING_THRESHOLDS if thresholds is None else thresholds)
    if wrote:
        before = tuned.get(RECORD)
        tuned[RECORD] = {**(before if isinstance(before, dict) else {}), **wrote}
    if user and tuned.get(CHECKS_KEY):
        if level == 'shadow':
            notes.append('your --check stays on: shadow is about the read guard. `adder auto off` '
                         'turns off both.')
        if not plugin:
            after, more = merge(after, repo=repo, which=CHECK_HOOKS)
            changes = changes + more
    agents_path = settings_path.parent / 'agents'
    # A plugin cannot override a built-in agent -- its agents are namespaced
    # `adder:route-t0` -- so `Explore` is the one thing activation still has to
    # copy when the plugin supplies the rest.
    writes, skips = agent_plan(agents_path, repo=repo,
                               names=(AGENTS[:1] if plugin else AGENTS)
                               + (_workers(tuned.get(CHECKS_KEY)) if user else ()))
    skills_path = settings_path.parent / 'skills'
    skill_writes, skill_skips = ([], []) if plugin else skill_plan(skills_path, repo=repo)
    p = Plan(settings_path=settings_path, config_path=config_path, hook_changes=changes,
             setting_changes=wrote,
             agents_path=agents_path, agent_writes=writes, agent_skips=skips,
             skills_path=skills_path, skill_writes=skill_writes, skill_skips=skill_skips,
             plugin=plugin, repo=repo,
             level=level, was_level=was, settings_after=after,
             config_after={**tuned, 'guard_enforce': level}, config_before=config,
             user=user, warnings=notes + _override_warnings(env) + _scope_warnings(
                 base, settings_path, config_path, user=user)
             + _interpreter_warnings(user=user, plugin=plugin))
    if not _parses(settings_path):
        p.blocked = f'{settings_path} exists but is not valid JSON; fix it first'
    elif not _parses(config_path):
        p.blocked = f'{config_path} exists but is not valid JSON; fix it first'
    else:
        p.blocked = _no_hooks_here()
    return p


def plan_off(*, cwd: Path | str | None = None, user: bool = True) -> Plan:
    """What `off` would do."""
    base = Path(cwd or os.getcwd()).resolve()
    settings_path = ((Path.home() / '.claude' / 'settings.json') if user
                     else base / '.claude' / 'settings.json')
    config_path = user_file() if user else (project_file(base) or base / PROJECT_FILE)
    after, changes = unmerge(_read_json(settings_path))
    config = _read_json(config_path)
    after, removed = remove_settings(after, config.get(RECORD))
    # Only the level is reset. The thresholds `--full` wrote are left where
    # they are: they are measurements of this workload, they are meaningful to
    # an advisory guard too, and silently reverting a number the user may since
    # have tuned by hand is not what "off" should mean.
    # Agent and skill files are removed only while they are byte-identical to
    # what we shipped (an edited one is the user's), and only when this `off`
    # is reversing an install: it removes our hooks, or `on` set the level.
    # Identical is not proof we wrote them. A team can commit the same files,
    # and this repository tracks a mirror of them in `.claude/`, which a bare
    # `auto off --project` here would have deleted with no hook in sight.
    agents_path = settings_path.parent / 'agents'
    skills_path = settings_path.parent / 'skills'
    was = str(config.get('guard_enforce', 'off'))
    ours = bool(changes) or was != 'off'
    # An unreadable settings file reads as empty, so nothing would be removed from
    # it while the record of what `on` set there was thrown away.
    bad = next((p for p in (settings_path, config_path) if not _parses(p)), None)
    left = [f'left alone, because `on` did not write it, though it runs adder: {c}'
            for c in guard.commands(after) if _is_ours(c)]
    return Plan(settings_path=settings_path, config_path=config_path,
                blocked=f'{bad} exists but is not valid JSON; fix it first' if bad else '',
                warnings=left,
                hook_changes=changes, setting_changes=removed,
                agents_path=agents_path, level='off',
                skills_path=skills_path,
                skill_removes=skill_removals(skills_path) if ours else [],
                agent_removes=agent_removals(agents_path) if ours else [],
                plugin=plugin_enabled(base),
                was_level=was,
                settings_after=after,
                config_after={**{k: v for k, v in config.items() if k != RECORD},
                              'guard_enforce': 'off',
                              **({PAUSE_KEY: False} if config.get(PAUSE_KEY) else {}),
                              **({CHECKS_KEY: {}} if config.get(CHECKS_KEY) else {})},
                config_before=config, user=user)


def _indent_of(path: Path) -> int | str:
    """The indent the file already uses, so a rewrite is a diff of our lines."""
    try:
        for line in path.read_text(encoding='utf-8').splitlines()[1:]:
            lead = line[:len(line) - len(line.lstrip())]
            if lead:
                return '\t' if lead[0] == '\t' else len(lead)
    except OSError:
        pass
    return 2


def _write(path: Path, blob: dict, *, backup_first: bool = True) -> None:
    """Write JSON, keeping one backup of whatever was there before.

    Atomic, and unique per writer, for the same reason every other write in
    this project is: several sessions share one machine. The backup is written
    once and never overwritten -- the point of it is the state before adder
    touched anything, and a second activation must not destroy that.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    # `off` never makes one. Everything it rewrites is a file `on` touched, so
    # a backup made then held adder's own content -- `adder.json.adder.bak` for
    # a config `on` had created from nothing -- under a name that promises the
    # user's original.
    if backup_first and path.exists() and not backup.exists():
        backup.write_text(path.read_text(encoding='utf-8'), encoding='utf-8')
    text = json.dumps(blob, indent=_indent_of(path), ensure_ascii=False) + '\n'
    # `off` that lands back on the pre-adder content writes the pre-adder bytes:
    # a re-serialisation is the same JSON and a noisy diff of a file the user
    # formatted by hand.
    with contextlib.suppress(OSError, ValueError):
        if backup.exists() and json.loads(backup.read_text(encoding='utf-8')) == blob:
            text = backup.read_text(encoding='utf-8')
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    try:
        tmp.write_text(text, encoding='utf-8')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def apply(p: Plan) -> list[str]:
    """Carry out a plan. The only function in this module that writes."""
    if p.blocked:
        raise ValueError(p.blocked)
    done: list[str] = []
    recorded = p.config_after.get(RECORD) != p.config_before.get(RECORD)

    def write_config() -> None:
        if p.config_changes or recorded:
            _write(p.config_path, p.config_after, backup_first=p.level != 'off')
            done.append(f'{p.config_path}: {", ".join(p.config_changes) or RECORD}')

    # The record of what `on` set goes down before the settings it describes,
    # and is dropped only after they are gone: a failure between the two must
    # not leave a setting `off` no longer knows is ours.
    if p.level != 'off':
        write_config()
    if p.hook_changes or p.setting_changes:
        _write(p.settings_path, p.settings_after, backup_first=p.level != 'off')
        what = ([f'{len(p.hook_changes)} hook(s)'] if p.hook_changes else []) \
            + list(p.setting_changes)
        done.append(f'{p.settings_path}: {", ".join(what)}')
    if p.level == 'off':
        write_config()
    if p.agent_writes:
        p.agents_path.mkdir(parents=True, exist_ok=True)
        for name in p.agent_writes:
            (p.agents_path / name).write_text(agent_text(name, p.repo), encoding='utf-8')
        done.append(f'{p.agents_path}: {len(p.agent_writes)} agent(s)')
    for name in p.skill_writes:
        src_name = next(k for k, v in SKILLS.items() if v == name)
        dst = p.skills_path / name / 'SKILL.md'
        dst.parent.mkdir(parents=True, exist_ok=True)
        # As bytes: `off` removes a copy only while it is exactly this, and text mode
        # changes the line endings on Windows.
        dst.write_bytes((skills_dir(p.repo) / src_name / 'SKILL.md').read_bytes())
    if p.skill_writes:
        done.append(f'{p.skills_path}: {len(p.skill_writes)} skill(s)')
    for name in p.skill_removes:
        d = p.skills_path / name
        (d / 'SKILL.md').unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            d.rmdir()                 # only if nothing of the user's is in it
    if p.skill_removes:
        done.append(f'{p.skills_path}: removed {len(p.skill_removes)} skill(s)')
    for name in p.agent_removes:
        (p.agents_path / name).unlink(missing_ok=True)
    if p.agent_removes:
        with contextlib.suppress(OSError):
            p.agents_path.rmdir()             # only if nothing of the user's is in it
        done.append(f'{p.agents_path}: removed {len(p.agent_removes)} agent(s)')
    return done


@dataclass
class Status:
    """What is actually on, and what it has been worth.

    `prevented` is the only figure here with no assumption behind it: it is the
    carry cost of calls that did not happen because the guard refused them.
    `promised` is what the advisory half argued for, and it is reported
    separately and discounted, because nothing in a transcript says whether a
    sentence changed what a model did next.
    """
    installed: list[Path]
    level: str
    hooks_present: list[str]
    hooks_missing: list[str]
    sessions: int
    fires: int
    prevented: float
    promised: float
    overhead: float
    uptake: float
    measured_uptake: bool
    model_calls: int
    model_age_s: float
    plugin: bool = False
    checks: dict[str, tuple[str, str]] = field(default_factory=dict)

    @property
    def realised(self) -> float:
        """Everything the guard is credited with, refusals at par and advice
        discounted by whatever uptake is currently believed."""
        return self.prevented + self.promised * self.uptake

    @property
    def ratio(self) -> float:
        """Returned per dollar of context the guard spent to return it."""
        return self.realised / self.overhead if self.overhead > 0 else 0.0

    @property
    def active(self) -> bool:
        return (bool(self.installed) or self.plugin) and not self.hooks_missing


def status(*, cwd: Path | str | None = None) -> Status:
    """What is installed and what it has done. Read-only; never raises."""
    cfg = guard.Settings.resolve(cwd=cwd)
    led = guard.ledger(cfg.state_path)
    present, missing = [], []
    declared = [c for path in guard.settings_files(cwd)
                for c in guard.commands(_read_json(path))]
    plugin = plugin_enabled(cwd)
    for h in HOOKS:
        # Matched through `_is_ours`, not on the script name: the command form
        # changed twice, and a status that only knows the oldest one reports a
        # working install as absent -- which reads as "nothing is preventing
        # spend" while something is. The plugin's hooks.json declares all three.
        (present if plugin or any(_is_ours(c, h) for c in declared)
         else missing).append(str(h['script']))
    try:
        up = guard.uptake()
        rate, measured = up.rate, up.measured
    except Exception:
        rate, measured = cfg.advice_taken, False
    try:
        from adder.core.shapes import load_model
        sizes = load_model()
        calls, age = sizes.calls, sizes.age_s
    except Exception:
        calls, age = 0, float('inf')
    from adder.decide.hooks.worker_check import checks

    checked = checks()
    for h in CHECK_HOOKS if checked else ():
        # By event: the two run one script, and the half that tells the model its
        # work is checked must not pass for the half that checks it.
        there = plugin or any(_is_ours(c, h) for path in guard.settings_files(cwd)
                    if isinstance(hooks := _read_json(path).get('hooks'), dict)
                    for c in guard.commands({'hooks': {h['event']: hooks.get(h['event'])}}))
        (present if there else missing).append(f"{h['script']} ({h['event']})")
    return Status(checks=checked,installed=guard.installed_in(cwd), level=cfg.enforce,
                  hooks_present=present, hooks_missing=missing,
                  sessions=int(led.get('sessions') or 0),
                  fires=int(led.get('fires') or 0),
                  prevented=float(led.get('prevented') or 0.0),
                  promised=float(led.get('saving') or 0.0),
                  overhead=float(led.get('overhead') or 0.0),
                  uptake=rate if measured else cfg.advice_taken,
                  measured_uptake=measured, model_calls=calls, model_age_s=age,
                  plugin=plugin)


def _render_plan(p: Plan, *, off: bool = False) -> list[str]:
    from adder.util.render import kv
    verb = 'remove' if off else 'add'
    scope = 'user-wide (~/.claude)' if p.user else 'this project only (--project)'
    out = ['', f'  Scope: {scope}', '', f'  This will {verb}:', '']
    if p.plugin and not off:
        # The removal is the point, so it gets the reason on the same screen.
        for c in p.hook_changes:
            out.append(f'    remove {c}  (the plugin declares it; two copies run twice)')
        if p.hook_changes:
            out.append(f'    in     {p.settings_path}')
        out.append('    (hooks come from the adder plugin)')
    elif p.hook_changes:
        for c in p.hook_changes:
            out.append(f'    {verb:<6} {c}')
        out.append(f'    in     {p.settings_path}')
    else:
        out.append(f'    (hooks already {"absent" if off else "installed"} in '
                   f'{p.settings_path})')
    if p.setting_changes:
        out.append('')
        for k, v in p.setting_changes.items():
            out.append(f'    {"remove" if off else "set":<6} {k}: {v}')
        out.append(f'    in     {p.settings_path}')
    out.append('')
    if p.config_changes:
        for c in p.config_changes:
            out.append(f'    set    {c}')
        out.append(f'    in     {p.config_path}')
    else:
        out.append(f'    (guard_enforce is already {p.level})')
    if not off and (p.agent_writes or p.agent_skips):
        out.append('')
        for name in p.agent_writes:
            out.append(f'    copy   {name}')
        for name in p.agent_skips:
            out.append(f'    keep   {name}  (yours differs — left alone)')
        out.append(f'    in     {p.agents_path}')
    if not off and (p.skill_writes or p.skill_skips):
        out.append('')
        for name in p.skill_writes:
            out.append(f'    copy   skill /{name}')
        for name in p.skill_skips:
            out.append(f'    keep   skill /{name}  (yours differs — left alone)')
        out.append(f'    in     {p.skills_path}')
    if off and p.skill_removes:
        out.append('')
        for name in p.skill_removes:
            out.append(f'    remove skill /{name}')
        out.append(f'    in     {p.skills_path}')
    if off and p.plugin:
        out += ['', ('    (the adder plugin is still enabled, so its hooks go on '
                 'advising; `/plugin` disables it)')]
    if off and p.agent_removes:
        out.append('')
        for name in p.agent_removes:
            out.append(f'    remove {name}')
        out.append(f'    in     {p.agents_path}')
    if not off:
        out += ['', '  What each hook does:', '']
        for h in (*HOOKS, *(CHECK_HOOKS if p.config_after.get(CHECKS_KEY) else ())):
            out.append(f"    {h['event']:<18}{h['does']}")
        out.append(f"    {'agents':<18}what a delegated step runs on — Explore on "
                   "Haiku, three tiers")
        if p.skill_writes or p.skill_skips:
            out.append(f"    {'skills':<18}the reports, reachable from inside the "
                       "agent: /adder-doctor, /adder-context, /adder")
        if SUBAGENT_KEY in p.setting_changes:
            out += [(f"    {'subagents':<18}ones that name no model run on "
                     f"{p.setting_changes[SUBAGENT_KEY].title()}. Before Claude Code"),
                    f"    {'':<18}v2.1.251 this overrides the ones that do name one"]
        if WINDOW_KEY in p.setting_changes:
            out += [(f"    {'compaction':<18}at about {(WINDOW - 33_000) // 1000}K tokens instead "
                     'of 367K, so less is re-read'),
                    f"    {'':<18}every turn. `adder auto off` takes it back"]
        if p.config_after.get(PAUSE_KEY) and p.level != 'shadow':
            out += [(f"    {'pause':<18}after an hour idle, your first prompt to a large "
                     'conversation is held once,'),
                    (f"    {'':<18}with the price of going on and of starting fresh. Send it "
                     'again to go on')]
        if p.config_after.get(CHECKS_KEY):
            models = ' or '.join('Sonnet' if w == WORKER_SONNET else 'Haiku'
                                 for w in _workers(p.config_after[CHECKS_KEY]))
            out += [(f"    {'checked-worker':<18}does code changes on {models}, and cannot finish while "
                     'your check fails'),
                    f"    {'':<18}(3 tries, then your model takes over). Only as good as your tests"]
        out += ['', kv('refusals', {
            'shadow': 'shadow: none. It records what it would have refused, '
                      'and what the session then did anyway',
            'certain': 'certain: only calls that admit nothing new',
        }.get(p.level, 'full: also a large read with a cheaper equal'))]
        if p.level == 'shadow':
            out += ['', ('  Nothing is refused and nothing is injected, so this '
                     'costs no'), ('  context and changes no behaviour. Read it '
                     'back with `adder guard'), ('  --shadow` once a few sessions '
                     'have run, then decide.')]
    for w in p.warnings:
        out += ['', f'  ! {w}']
    return out


def render_status(s: Status) -> str:
    from adder.util.render import kv, money
    out = ['', '  adder auto', '']
    if not s.installed and not s.plugin:
        out += [kv('status', 'OFF — nothing is running between your turns'), '',
                '  Every report here measures money already gone. The hooks are',
                '  the only part that runs while the decision is still',
                '  reversible, and they are not in any settings.json.', '',
                '  Run `adder auto on`.', '']
        return '\n'.join(out)
    out += [kv('status', f'ON — enforcing `{s.level}`' if s.level != 'off'
               else 'ADVISORY — installed, but refusing nothing'),
            kv('declared in', ', '.join(
                (['the adder plugin'] if s.plugin else [])
                + [str(p) for p in s.installed]))]
    if s.plugin and s.installed:
        out.append(kv('twice', 'the plugin and settings.json both declare the '
                      'hooks, so each runs twice. `adder auto on` removes the '
                      'settings.json copy'))
    out += [kv('checked', f'{where}: {command} ({agent})')
            for where, (command, agent) in s.checks.items()]
    if s.hooks_missing:
        out.append(kv('missing', ', '.join(s.hooks_missing)))
    out.append(kv('size model', f'{s.model_calls:,} calls learned'
                  if s.model_calls else 'the shipped prior — run `adder guard --learn`'))
    out += ['', '  What it has been worth', '']
    out += [kv('sessions seen', f'{s.sessions:,}'),
            kv('times it acted', f'{s.fires:,}'),
            kv('prevented', money(s.prevented) + '   calls that did not happen'),
            kv('argued for', money(s.promised) + f'   x {s.uptake:.0%} '
               f'{"measured" if s.measured_uptake else "assumed"} uptake'),
            kv('cost of saying it', money(s.overhead))]
    if s.overhead > 0:
        out += ['', kv('returned per $1 spent', f'{s.ratio:,.1f}x')]
    elif s.fires == 0:
        out += ['', '  It has not had to act yet. That is the expected state in a',
                '  short session: nothing here fires unless it is worth more',
                '  than the sentence it costs to say it.']
    out.append('')
    return '\n'.join(out)


def _confirm(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() in ('y', 'yes')
    except (EOFError, KeyboardInterrupt):
        return False


def _parser() -> argparse.ArgumentParser:
    import argparse

    ap = argparse.ArgumentParser(
        prog='adder auto',
        description='Turn on the parts of adder that run without being asked.')
    ap.add_argument('action', nargs='?', default='status',
                    choices=('on', 'off', 'status'),
                    help='on: install the hooks; off: remove them; status: what is running')
    ap.add_argument('--full', action='store_true',
                    help='also refuse a large read that has a cheaper equal '
                         '(default: refuse only calls that admit nothing new)')
    ap.add_argument('--shadow', action='store_true',
                    help='refuse nothing: run the whole decision, record what '
                         'it would have refused and how often the session went '
                         'round it. `adder guard --shadow` reads it back')
    subs = ap.add_mutually_exclusive_group()
    for model, more in (('sonnet', 'Cheaper, and less capable'),
                        ('haiku', 'Cheapest, and least capable: their work is not checked')):
        subs.add_argument(f'--{model}-subagents', dest='subagents', action='store_const',
                          const=model, default='',
                          help=f'run subagents that name no model on {model.title()} instead '
                               f'of the session\'s model. {more}')
    ap.add_argument('--compact-sooner', action='store_true',
                    help=f'compact a conversation near {WINDOW // 1000}K tokens instead of '
                         '400K. Cheaper, and a compaction can drop detail')
    ap.add_argument('--pause-cold', action='store_true',
                    help='when a large conversation has sat idle until its cache expired, '
                         'hold your next prompt once and say what starting fresh would save')
    ap.add_argument('--check', metavar='COMMAND', default='',
                    help='let a cheaper worker do code changes in this project, and run COMMAND '
                         '(your tests) before it may finish. Try the command first: it has '
                         'to pass now. It runs without PYTHONPATH')
    ap.add_argument('--worker', choices=('haiku', 'sonnet'),
                    help='with --check, the model the worker runs on (default: haiku, or what this '
                         'project had). Sonnet costs '
                         'more and misses less that your tests do not catch')
    ap.add_argument('--user', action='store_true', default=True,
                    help='write to ~/.claude (the default)')
    ap.add_argument('--project', dest='user', action='store_false',
                    help='write to this repository\'s .claude/ instead. Opt-in: '
                         'a tracked settings.json makes these hooks everyone\'s')
    ap.add_argument('--yes', '-y', action='store_true', help='do not ask')
    ap.add_argument('--dry-run', action='store_true', help='print the change and stop')
    ap.add_argument('--tune', action='store_true',
                    help='re-derive the enforcing thresholds from your own '
                         'transcripts instead of the shipped ones (slow: it '
                         'replays every recorded tool call, three times)')
    ap.add_argument('--json', action='store_true', help='machine-readable status')
    return ap


def _status_json(s: Status) -> dict:
    return {'installed': [str(p) for p in s.installed],
            'plugin': s.plugin, 'checks': s.checks, 'level': s.level, 'active': s.active,
            'hooks_missing': s.hooks_missing,
            'sessions': s.sessions, 'fires': s.fires,
            'prevented': round(s.prevented, 4),
            'promised': round(s.promised, 4),
            'overhead': round(s.overhead, 4),
            'uptake': round(s.uptake, 4),
            'measured_uptake': s.measured_uptake,
            'ratio': round(s.ratio, 4)}


def _tune_thresholds() -> dict | None:
    """Replay the recorded calls, print the table, and return the best thresholds, if any."""
    print('\n  Replaying your recorded tool calls at three settings. '
          'This takes a minute.\n')
    points = tune()
    from adder.util.render import money, table
    rows = [[f'{t.min_tokens:,}', f'${t.min_cost:.2f}', f'{t.refusals:,}',
             money(t.prevented), money(t.overhead), money(t.net),
             f'{t.parse_rate:.0%}'] for t in points]
    print('\n'.join(table(rows, ['floor', 'gate', 'refusals', 'prevented',
                                 'overhead', 'net', 'parses'],
                          align='>>>>>>>')))
    pick = best(points)
    if pick is None:
        print('\n  Nothing to learn from — falling back to the shipped '
              'thresholds.')
        return None
    thresholds = {**ENFORCING_THRESHOLDS, 'guard_min_tokens': pick.min_tokens,
                  'guard_min_cost': pick.min_cost}
    print(f'\n  Best on your data: floor {pick.min_tokens:,} tok, gate '
          f'${pick.min_cost:.2f}.')
    return thresholds


def _conflict(a: argparse.Namespace) -> str:
    """What to say about options that contradict each other, or ''."""
    if a.worker and not a.check:
        return 'adder auto: --worker says who --check hands work to, so it needs --check COMMAND'
    if a.shadow and (a.subagents or a.compact_sooner or a.pause_cold or a.check):
        return ('  --shadow changes nothing about how a session runs, and '
                '--sonnet-subagents, --haiku-subagents, --compact-sooner, --pause-cold and '
                '--check do.')
    if a.shadow and a.full:
        return ('  --shadow and --full are different answers to the same '
                'question. --shadow refuses nothing.')
    return ''


def _learn_sizes() -> None:
    """Fit the size model to local history, and say what came of it."""
    # Learned now rather than on the first tool call: the model is what
    # turns "this Bash call is probably big" from a guess into a
    # measurement, and the first session after activation is as entitled to
    # it as the tenth.
    try:
        from adder.core.shapes import refresh
        m = refresh(force=True)
        if m.calls:
            print(f'  learned result sizes from {m.calls:,} local tool calls')
        else:
            # A fresh machine has no transcripts to learn from, and "learned
            # from 0 calls" reads as a failure. It is not one: the shipped
            # prior is what the guard uses until there is history, and the
            # PreCompact hook re-learns without being asked.
            print('  no local history yet — using the shipped size prior, '
                  'and re-learning as you work')
    except Exception:
        print('  (could not learn result sizes; the shipped prior is in use)')


def main(argv: list[str] | None = None) -> int:
    import sys

    a = _parser().parse_args(argv)

    if a.action == 'status':
        s = status()
        if a.json:
            print(json.dumps(_status_json(s), indent=2))
        else:
            print(render_status(s))
        return 0

    off = a.action == 'off'
    thresholds = None
    if a.tune and not off:
        if not a.full:
            print('  --tune only has thresholds to tune at --full.', file=sys.stderr)
            return 2
        thresholds = _tune_thresholds()
    wrong = _conflict(a)
    if wrong:
        print(wrong, file=sys.stderr)
        return 2
    level = 'shadow' if a.shadow else ('full' if a.full else 'certain')
    p = (plan_off(user=a.user) if off else
         plan(level=level, user=a.user, thresholds=thresholds,
              subagents=a.subagents, compact=a.compact_sooner,
              pause=a.pause_cold, check=a.check, worker=a.worker or ''))
    print('\n'.join(_render_plan(p, off=off)))
    if p.blocked:
        print(f'\n  ! {p.blocked}\n', file=sys.stderr)
        return 1
    if p.empty:
        print('\n  Nothing to do.\n')
        return 0
    if a.dry_run:
        print('\n  --dry-run: nothing written.\n')
        return 0
    if not a.yes and not _confirm('\n  Write these changes? [y/N] '):
        print('\n  Nothing written.\n')
        return 1
    try:
        done = apply(p)
    except (OSError, ValueError) as e:
        print(f'\n  ! {e}\n', file=sys.stderr)
        return 1
    print('')
    for d in done:
        print(f'  wrote  {d}')
    if not off:
        _learn_sizes()
        print('\n  Active in every new session. `adder auto status` for what it '
              'has saved.\n')
    else:
        print('\n  Removed. Your original files are beside them, suffixed '
              f'`{BACKUP_SUFFIX}`.\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
