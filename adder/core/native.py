"""Transcripts that other agent CLIs write to disk, read the way they were written.

Why this exists
---------------
`ingest` normalizes one *record* at a time: an API response or a proxy log line
carries its own model and its own usage, so each record can be priced on its
own. That works for anything that logs API calls, and on this repository's own
machine it read none of the Codex CLI transcripts it was pointed at -- five
files, zero turns. An agent CLI does not log API calls. It logs a session, and
the usage and the model sit in different records:

* Codex CLI writes `~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl`. The model is
  on a `turn_context` record; the usage is on a later `event_msg` whose payload
  is `token_count`. Neither record is priceable without the other.
* Gemini CLI writes one JSON document per session under
  `~/.gemini/tmp/<project-hash>/chats/`, with per-message `tokens`.
* OpenCode writes one row per message to `~/.local/share/opencode/opencode.db`,
  and before version 1.2 wrote one JSON file per message.
* Qwen Code writes JSONL per session under `~/.qwen/projects/<cwd>/chats/`.

So these readers work per file, carrying state from one record to the next,
and `ingest.iter_turns` hands a file to them before it tries the per-record
adapters.

The trap each format sets
-------------------------
Codex writes every `token_count` event at least twice with identical totals --
on the transcript this module was written against, 68 events for 34 API calls.
Summing `last_token_usage` from each one doubles the bill. It is the same shape
of error as Claude Code's one-record-per-content-block (the 1.78x inflation
`trace.iter_file` exists to undo), and it is fixed the same way: a turn is
counted only when the cumulative `total_token_usage` moves.

Codex and Gemini both use the overlapping input convention -- the cached prefix
is *inside* the input count -- and are subtracted here, for the reason
`ingest`'s docstring gives. OpenCode already stores input net of the cache, so
it is taken as written.

What is not known, and is therefore labelled rather than guessed
----------------------------------------------------------------
OpenCode stores `tokens.reasoning` beside `tokens.output`. Version 2 writes
`output` without it (`SessionUsage.tokens` in its source), and late version 1
records a `total` that shows which way it was, so there it is added. An older
record says nothing: `output` alone is billed and `reasoning` stays on the side
in `thinking`, so the error, where there is one, is an under-count -- the
direction a cost tool can afford.

How the module is laid out
--------------------------
One `Agent` subclass per agent CLI, each carrying everything adder knows about
that agent: where it keeps transcripts, the names a person types for it, the
harness it implies, how to recognise one of its files from the first few
kilobytes, and how to read one into `ingest.Usage` -- the same normalized
record the per-record API adapters produce, so both paths share one
conversion into `Turn`. The class and the helpers are in `core/agents/base.py`, and
the newer readers each have a file beside it. Adding an agent is one subclass, one
entry in `AGENTS` and one profile in `harness`.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from adder.core.agents.base import (
    Agent,
    iso_ms,
    load_json,
    model_id,
    open_db,
    slug,
    text,
)
from adder.core.agents.cline import Cline
from adder.core.agents.copilot import Copilot
from adder.core.agents.goose import Goose
from adder.core.agents.pi import Pi
from adder.core.ingest import GEMINI, Usage, admit, count, iter_records, usage_from
from adder.core.trace import Turn
from adder.pricing.registry import is_known

# ---------------------------------------------------------------------------
# The agents
# ---------------------------------------------------------------------------


class ClaudeCode(Agent):
    """Read by `trace.iter_file`, which owns the per-content-block dedup.

    Listed so it is found, named and discovered like the others; it claims no
    file here, so a Claude Code transcript always falls through to `trace`.
    """

    name = harness = "claude-code"
    root = (".claude", "projects")
    aliases = ("claude", "cc", "claude-cli")


# Codex's built-in provider ids that are spelled differently in the price lists.
_CODEX_PROVIDERS = {"oss": "ollama", "amazon-bedrock-runtime": "amazon-bedrock",
                    "gcp": "google-vertex"}


class Codex(Agent):
    """Codex CLI rollouts: `~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl`.

    A call is counted when `total_token_usage` changes, and priced from
    `last_token_usage`. `input_tokens` includes `cached_input_tokens` and
    `output_tokens` includes `reasoning_output_tokens` (the totals add up to
    `total_tokens` only that way), so the cache is subtracted from the input
    and reasoning is recorded without being added again.
    """

    name = harness = "codex"
    root = (".codex", "sessions")
    aliases = ("codex-cli", "openai-codex")
    _TOOL_ITEMS = ("function_call", "custom_tool_call", "local_shell_call",
                   "web_search_call")

    def claims(self, path: Path, head: str) -> bool:
        first = head.split("\n", 1)[0].replace(" ", "")
        return first.startswith("{") and (
            '"type":"session_meta"' in first or '"type":"turn_context"' in first)

    def usages(self, path: Path) -> Iterator[tuple[Usage, str, str]]:
        session, project, model, effort, provider = path.stem, "", "", "", ""
        last_total: tuple[int, ...] | None = None
        pending: list[str] = []
        for d in iter_records(path):
            kind = d.get("type")
            p = d.get("payload") if isinstance(d.get("payload"), dict) else {}
            if kind == "session_meta":
                session = str(p.get("id") or session)
                project = slug(p.get("cwd")) or project
                # Who served it: a model run in LM Studio here has its host's
                # name nowhere else. `oss` is what `--oss` was called first.
                provider = str(p.get("model_provider") or "")
                provider = _CODEX_PROVIDERS.get(provider, provider)
            elif kind == "turn_context":
                model = model_id(p.get("model"), provider) or model
                project = project or slug(p.get("cwd"))
                mode = p.get("collaboration_mode")
                chosen = mode.get("settings") if isinstance(mode, dict) else None
                effort = str(p.get("effort") or (chosen or {}).get("reasoning_effort")
                             or effort)
            elif kind == "response_item" and p.get("type") in self._TOOL_ITEMS:
                pending.append(str(p.get("name") or p.get("type")))
            elif kind == "event_msg" and p.get("type") == "token_count":
                info = p.get("info") if isinstance(p.get("info"), dict) else {}
                total, last = info.get("total_token_usage"), info.get("last_token_usage")
                if not isinstance(total, dict) or not isinstance(last, dict):
                    continue
                key = tuple(count(total.get(k)) for k in (
                    "input_tokens", "cached_input_tokens", "output_tokens",
                    "total_tokens"))
                if key == last_total:
                    continue                  # the repeated event: same call, again
                last_total = key
                inp = count(last.get("input_tokens"))
                cached = min(count(last.get("cached_input_tokens")), inp)
                # Zero on all 5,152 calls this was checked against, so whether it
                # sits inside the input total is not observed. Taken as inside,
                # like the reads, and capped so it can never add a token.
                written = min(count(last.get("cache_write_input_tokens")), inp - cached)
                out = count(last.get("output_tokens"))
                tools, pending = tuple(pending), []
                if not model or not (inp or out):
                    continue
                yield Usage(
                    uncached_in=inp - cached - written, cache_read=cached,
                    cache_write=written,
                    out=out, thinking=count(last.get("reasoning_output_tokens")),
                    model=model, ts=text(d.get("timestamp")), effort=effort,
                    tools=tools,
                    # The cumulative total is unique per call within a session
                    # and survives a resumed rollout replaying the same events.
                    msg_id=f"codex:{session}:{key[-1]}",
                ), session, project


class GeminiCli(Agent):
    """Gemini CLI chats: `~/.gemini/tmp/<project-hash>/chats/session-*.json`.

    `tokens.input` is `promptTokenCount`, which includes `tokens.cached`.
    `tokens.thoughts` is billed at the output rate but reported outside
    `tokens.output`, so it is added -- the same conversion `ingest._from_gemini`
    makes for the raw API. `tokens.tool` is prompt spent on server-side tool
    use and bills as input.
    """

    name = harness = "gemini-cli"
    root = (".gemini", "tmp")
    aliases = ("gemini",)

    def claims(self, path: Path, head: str) -> bool:
        flat = head.replace(" ", "").replace("\n", "")
        # Cline's `<session>.messages.json` opens with the same two keys.
        return (flat.startswith("{") and '"sessionId"' in flat and '"messages"' in flat
                and not Path(path).name.endswith(".messages.json"))

    def usages(self, path: Path) -> Iterator[tuple[Usage, str, str]]:
        doc = load_json(path)
        if not isinstance(doc, dict):
            return
        session = str(doc.get("sessionId") or path.stem)
        project = str(doc.get("projectHash") or path.parent.parent.name)
        messages = doc.get("messages")
        for i, m in enumerate(messages if isinstance(messages, list) else ()):
            if not isinstance(m, dict) or m.get("type") != "gemini":
                continue
            tok = m.get("tokens")
            if not isinstance(tok, dict):
                continue
            prompt = count(tok.get("input"))
            cached = min(count(tok.get("cached")), prompt)
            think = count(tok.get("thoughts"))
            out = count(tok.get("output")) + think
            model = model_id(m.get("model") or doc.get("model"))
            if not model or not (prompt or out):
                continue
            yield Usage(
                uncached_in=prompt - cached + count(tok.get("tool")),
                cache_read=cached, cache_write=0, out=out, thinking=think,
                model=model, ts=text(m.get("timestamp")),
                tools=[str(c["name"]) for c in (m["toolCalls"] if isinstance(
                           m.get("toolCalls"), list) else ())
                       if isinstance(c, dict) and c.get("name")],
                msg_id=f"gemini:{session}:{m.get('id') or i}",
            ), session, project


class QwenCode(Agent):
    """Qwen Code chats: `~/.qwen/projects/<cwd>/chats/<session>.jsonl`.

    A Gemini CLI fork that kept Google's usage record and changed the file: one
    JSON record a line, with the counts under `usageMetadata`. The prompt count
    includes the cached part, as Google's does. The output count does not follow
    Google: for every OpenAI-compatible endpoint Qwen Code copies in a total that
    already holds the reasoning. The record's own total says which it is, and
    with no total the reasoning is taken as inside, which can only under-count.
    """

    name = harness = "qwen-code"
    root = (".qwen", "projects")
    aliases = ("qwen", "qwen-cli")

    def claims(self, path: Path, head: str) -> bool:
        flat = head.replace(" ", "")
        return (flat.startswith("{") and Path(path).parent.name == "chats"
                and '"sessionId"' in flat and '"uuid"' in flat)

    def usages(self, path: Path) -> Iterator[tuple[Usage, str, str]]:
        # The directory is the working directory with every punctuation mark
        # turned into a dash, which is Claude Code's spelling too.
        project = Path(path).parent.parent.name
        for i, d in enumerate(iter_records(path)):
            if d.get("type") != "assistant" or not isinstance(d.get("usageMetadata"), dict):
                continue
            u = usage_from({"usageMetadata": d["usageMetadata"], "model": d.get("model"),
                            "timestamp": d.get("timestamp")}, fmt=GEMINI)
            if u is None:
                continue
            meta = d["usageMetadata"]
            said = count(meta.get("candidatesTokenCount"))
            if count(meta.get("totalTokenCount")) != (
                    count(meta.get("promptTokenCount")) + said + (u.thinking or 0)):
                u.out = said
            session = str(d.get("sessionId") or path.stem)
            u.msg_id = f"qwen:{session}:{d.get('uuid') or i}"
            yield u, session, project


class OpenCode(Agent):
    """OpenCode messages, from its database or the files it replaced.

    Since 1.2 every message is a row in `~/.local/share/opencode/opencode.db`;
    before that each was a JSON file under `storage/message/<session>/`. The
    JSON is the same in both. Input is stored net of the cache, with reads and
    writes beside it, which is already the convention `Turn` uses. See the module
    docstring for why `reasoning` is not added to `output`.

    Version 2 copies version 1's sessions into new tables and leaves the old
    rows where they were. Reading both counts every imported session twice, so
    an old row is used only when its session was never imported.
    """

    db = "opencode.db"
    model_needs_reader = True

    def root_in(self, home: Path | None = None) -> Path:
        """The database when there is one. It holds everything the files did."""
        db = (home or Path.home()).joinpath(*self.root[:-2], self.db)
        return db if db.is_file() else (home or Path.home()).joinpath(*self.root)

    name = harness = "opencode"
    root = (".local", "share", "opencode", "storage", "message")
    aliases = ("open-code",)

    def claims(self, path: Path, head: str) -> bool:
        if head.startswith("SQLite format 3"):
            return Path(path).name.startswith(Path(self.db).stem)
        flat = head.replace(" ", "").replace("\n", "")
        return (flat.startswith("{") and Path(path).name.startswith("msg_")
                and '"sessionID"' in flat and '"role"' in flat)

    def usages(self, path: Path) -> Iterator[tuple[Usage, str, str]]:
        if Path(path).suffix == ".db":
            # Forking a session clones its messages under new ids. Two calls do
            # not start in the same millisecond with the same counts, so a
            # repeat of both is the clone.
            seen: set[str] = set()
            for mid, session, where, m, net in _opencode_rows(path):
                when = m.get("time") if isinstance(m.get("time"), dict) else {}
                if when.get("created"):
                    call = json.dumps([when["created"], m.get("tokens")], sort_keys=True)
                    if call in seen:
                        continue
                    seen.add(call)
                yield from self._usage(m, mid, session, where, net)
            return
        m = load_json(path)
        if isinstance(m, dict) and m.get("role") == "assistant":
            yield from self._usage(m, path.stem, path.parent.name, "")

    def _usage(self, m: dict, mid: str, session: str, directory: str,
               net: bool = False) -> Iterator[tuple[Usage, str, str]]:
        tok = m.get("tokens")
        if not isinstance(tok, dict):
            return
        cache = tok.get("cache") if isinstance(tok.get("cache"), dict) else {}
        # Version 2 nests the pair; version 1 has it at the top.
        named = m.get("model") if isinstance(m.get("model"), dict) else m
        model = model_id(named.get("modelID") or named.get("id") if named is not m
                       else m.get("modelID") or m.get("model"), named.get("providerID"))
        inp, out = count(tok.get("input")), count(tok.get("output"))
        read, write = count(cache.get("read")), count(cache.get("write"))
        think = count(tok.get("reasoning"))
        if net or (think and count(tok.get("total")) == inp + out + read + write + think):
            out += think
        if not model or not (inp or out or read or write):
            return
        where = m.get("path") if isinstance(m.get("path"), dict) else {}
        time = m.get("time") if isinstance(m.get("time"), dict) else {}
        yield Usage(
            uncached_in=inp, cache_read=read, cache_write=write, out=out,
            thinking=think, model=model,
            ts=iso_ms(time.get("created")),
            msg_id=f"{self.name}:{m.get('id') or mid}",
        ), str(m.get("sessionID") or session), slug(
            where.get("root") or where.get("cwd") or directory)


class KiloCode(OpenCode):
    """Kilo Code: an OpenCode fork with the same rows in a database of its own name.

    Its output leaves the reasoning out and its `total` says so, which is how
    `OpenCode` tells.
    """

    db = "kilo.db"
    name = harness = "kilo-code"
    root = (".local", "share", "kilo", "storage", "message")
    aliases = ("kilo", "kilocode")


def _opencode_rows(path: Path) -> Iterator[tuple[str, str, str, dict, bool]]:
    """(message id, session id, directory, message, net) for each model call.

    `net`: written by version 2, whose output leaves the reasoning out. Not
    claimed for a session version 1 also holds: its rows were copied as they were.

    Kilo Code has a `session_message` table and no `session_v2`. Its calls are all in
    `message`, so the new table is read only where version 2's sessions are.
    """
    queries = {
        "session_message": (
            "SELECT m.id, m.session_id, s.directory, m.data FROM session_message m "
            "LEFT JOIN session_v2 s ON s.id = m.session_id "
            "WHERE m.type IN ('assistant', 'compaction') ORDER BY m.session_id, m.seq"),
        "message": (
            "SELECT m.id, m.session_id, s.directory, m.data FROM message m "
            "LEFT JOIN session s ON s.id = m.session_id "
            "ORDER BY m.session_id, m.time_created"),
    }
    imported: set[str] = set()
    old: set[str] = set()
    try:
        with closing(open_db(path)) as db:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master")}
            if "session_v2" in tables:
                imported = {r[0] for r in db.execute("SELECT id FROM session_v2")}
            if "session" in tables:
                old = {r[0] for r in db.execute("SELECT id FROM session")}
            for table, sql in queries.items():
                if table not in tables or (table == "session_message"
                                           and "session_v2" not in tables):
                    continue
                for mid, session, directory, data in db.execute(sql):
                    if table == "message" and session in imported:
                        continue
                    try:
                        m = json.loads(data)
                    except (TypeError, ValueError, RecursionError):
                        continue
                    # Version 1 keeps the user's messages in the same table.
                    if isinstance(m, dict) and (table != "message"
                                                or m.get("role") == "assistant"):
                        yield (str(mid), str(session), str(directory or ""), m,
                               table != "message" and session not in old)
    except sqlite3.Error:
        # A schema this has not seen, or a locked file. No rows, and `adder
        # doctor` names the file as one it could not read.
        return


# Claude Code first: when its directory has sessions it is the default root.
AGENTS: tuple[Agent, ...] = (ClaudeCode(), Codex(), GeminiCli(), OpenCode(), QwenCode(),
                             Copilot(), Cline(), Goose(), KiloCode(), Pi())
BY_NAME: dict[str, Agent] = {a.name: a for a in AGENTS}
_ALIASES: dict[str, Agent] = {k: a for a in AGENTS for k in (a.name, *a.aliases)}

CLAUDE_CODE, CODEX, GEMINI_CLI, OPENCODE, QWEN_CODE = (a.name for a in AGENTS[:5])


# ---------------------------------------------------------------------------
# Finding the files
# ---------------------------------------------------------------------------


def agents() -> tuple[str, ...]:
    """Every agent whose transcripts adder can find on its own."""
    return tuple(BY_NAME)


def get(name: str) -> Agent | None:
    """The agent a name or alias refers to, or None when it names no agent."""
    return _ALIASES.get(str(name).strip().lower())


def aliases() -> dict[str, str]:
    """Every spelling of every agent, mapped to the harness it runs as."""
    return {k: a.harness for k, a in _ALIASES.items()}


def canonical(name: str) -> str | None:
    a = get(name)
    return a.name if a else None


def root_for(name: str, home: Path | None = None) -> Path | None:
    """The transcript directory for an agent name, or None if it names none."""
    a = get(name)
    return a.root_in(home) if a else None


def discover(home: Path | None = None) -> dict[str, Path]:
    """Agents that have a transcript directory on this machine.

    Presence of the directory, not of parseable files: `adder doctor` is where
    "found it but could not read it" gets said, and it needs this list to say
    it about.
    """
    return {a.name: r for a in AGENTS if (r := a.root_in(home)).exists()}


# Roots already seen to hold a session. Only the positive answer is kept: a
# directory that had a transcript still has one for the rest of the process,
# while an empty one may get its first at any moment and is cheap to re-walk.
_HAS_SESSIONS: set[str] = set()


def has_sessions(root: Path) -> bool:
    """Is there at least one transcript-shaped file under `root`? Stops at the first.

    Memoised, because the default `root` setting asks it and settings are
    resolved on every lookup: `adder plan` looks the ladder up per recorded
    turn, and an `rglob` over `~/.claude/projects` each time turned a
    67-session replay into one that did not finish in fifteen minutes.
    """
    key = str(Path(root).expanduser())
    if key in _HAS_SESSIONS or (Path(root).suffix == ".db" and Path(root).is_file()):
        return True
    try:
        for pattern in ("*.jsonl", "*.json"):
            for _ in Path(root).rglob(pattern):
                _HAS_SESSIONS.add(key)
                return True
    except OSError:
        return False
    return False


def agent_of_root(root: Path | str) -> str | None:
    """Which agent's directory `root` is, or lies inside. None if no agent's.

    Compared on path components rather than against `Path.home()`, so a root
    copied off another machine (`/mnt/backup/jo/.codex/sessions`) is still
    recognised as Codex.
    """
    named = get(str(root))
    if named is not None and not Path(root).expanduser().exists():
        return named.name
    parts = Path(root).expanduser().parts
    for a in AGENTS:
        if (parts and a.db and parts[-1] == a.db) or (a.folder and a.folder in parts):
            return a.name
        n = len(a.root)
        if any(tuple(parts[i:i + n]) == a.root for i in range(len(parts) - n + 1)):
            return a.name
    return None


# ---------------------------------------------------------------------------
# The model a machine runs
# ---------------------------------------------------------------------------

# Where a model id sits in each agent's records: `message.model` (Claude Code),
# `turn_context.payload.model` (Codex), `messages[].model` (Gemini CLI),
# `modelID` (OpenCode). A key match is enough, because the candidate has to
# resolve in the registry before it is believed.
_MODEL_KEY = re.compile(r'"(?:model|modelID|modelVersion)"\s*:\s*"([^"]{3,120})"')
_TAIL = 256 * 1024


def _models_near_end(path: Path) -> list[str]:
    a = owner(path)
    if a is not None and a.model_needs_reader:
        # Through the reader, which joins the provider on. The bare id of a model
        # served by vLLM here is also the id of the hosted one.
        used = sorted(((u.ts or "", u.model) for u, _, _ in a.usages(path)),
                      key=lambda x: x[0])
        return [m for _, m in used]
    try:
        with Path(path).open("rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - _TAIL))
            text = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    return _MODEL_KEY.findall(text)


@lru_cache(maxsize=32)
def _latest_model(root: str) -> str:
    from adder.core.trace import transcripts
    from adder.pricing.prices import is_synthetic

    try:
        paths = [p for p in transcripts(root) if "subagents" not in p.parts]
        paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return ""
    # The newest few, not just the newest: a session that has only just
    # started may not have reached its first model call yet.
    for p in paths[:5]:
        for m in reversed(_models_near_end(p)):
            if not is_synthetic(m) and is_known(m):
                return m
    return ""


def latest_model(root: Path | str) -> str:
    """The model the most recently written main session under `root` ran on.

    "" when nothing under `root` names a model adder can price. Only the tail
    of the newest few transcripts is read -- the last model named there is the
    one in use now, and a long transcript's head is the history of what it
    used to run. Memoised per root for the life of the process: it is asked
    for many times per command and the answer cannot change inside one.
    """
    return _latest_model(str(Path(root).expanduser()))


def forget_latest_model() -> None:
    """Drop the memoised answers. For tests, which write sessions mid-process."""
    _latest_model.cache_clear()
    _HAS_SESSIONS.clear()


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def owner(path: Path) -> Agent | None:
    """The agent that wrote this file, from its first bytes. None if none of these.

    Reads a few kilobytes, never the file: this runs once per transcript on
    every report, and most of those are Claude Code transcripts that must fall
    straight through to `trace`.
    """
    try:
        with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
            head = fh.read(4096)
    except OSError:
        return None
    return next((a for a in AGENTS if a.claims(Path(path), head)), None)


def detect(path: Path) -> str | None:
    """`owner(path)` by name."""
    a = owner(path)
    return a.name if a else None


def iter_turns(path: Path, *, agent: str | None = None, skip_unknown: bool = True,
               unknown: dict[str, int] | None = None) -> Iterator[Turn] | None:
    """Turns from a native agent transcript, or None if `path` is not one.

    None, rather than an empty iterator, so the caller can tell "not mine" from
    "mine, and empty" and fall through to the per-record adapters only in the
    first case.
    """
    a = get(agent) if agent else owner(path)
    if a is None or type(a).usages is Agent.usages:
        return None
    return (t for t in a.turns(Path(path))
            if admit(t, skip_unknown=skip_unknown, unknown=unknown))
