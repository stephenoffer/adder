"""Copilot CLI, Cline, Goose, Kilo Code and Pi, each against the trap its files set.

Every one of these counts input its own way, and all of them can repeat a call. The
fixtures are synthetic. Their shapes were taken from sessions the released programs
wrote against a stand-in model whose token counts were known.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import ClassVar

import pytest

from adder.core import native, settings
from adder.core.agents.cline import SUMMED
from adder.core.agents.copilot import TOTALS_ONLY
from adder.core.agents.goose import EARLIER_TOTAL
from adder.core.ingest import classify_files
from adder.core.trace import load_sessions, transcripts


def _counts(t):
    return t.uncached_in, t.cache_read, t.cache_write, t.out


def _turns(root):
    return [t for s in load_sessions(root, use_cache=False).values() for t in s.turns]


def _lines(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


class TestCopilot:
    def _record(self, n, *, session="s1", model="gpt-5", **over):
        return {"type": "session.usage_record", "id": f"e{n}", "timestamp": f"2026-12-26T10:00:0{n}Z",
                "data": {"usage": {
                    "model": model, "inputTokens": 1_000, "cacheReadTokens": 700,
                    "cacheWriteTokens": 100, "outputTokens": 50, "reasoningTokens": 20,
                    "reasoningEffort": "medium",
                    "accounting": {"sourceSessionId": session, "sequence": n}, **over}}}

    START: ClassVar = {"type": "session.start", "data": {"context": {"cwd": "/w/app"}}}
    SHUTDOWN: ClassVar = {"type": "session.shutdown", "timestamp": "2026-12-26T11:00:00Z",
                "data": {"modelMetrics": {"gpt-5": {"usage": {"inputTokens": 9_000_000}}}}}

    def _file(self, root, session, rows):
        return _lines(root / session / "events.jsonl", [self.START, *rows])

    def test_the_cache_is_inside_the_input_and_the_reasoning_inside_the_output(self, tmp_path):
        p = self._file(tmp_path, "s1", [self._record(1)])
        (t,) = native.iter_turns(p)
        assert native.detect(p) == "copilot-cli"
        assert _counts(t) == (200, 700, 100, 50)
        assert (t.session, t.project, t.thinking, t.effort) == ("s1", "-w-app", 20, "medium")

    def test_a_record_copied_into_another_session_is_one_call(self, tmp_path):
        self._file(tmp_path, "s1", [self._record(1)])
        self._file(tmp_path, "s2", [self._record(1), self._record(1, session="s2")])
        assert sorted(t.session for t in _turns(tmp_path)) == ["s1", "s2"]

    def test_the_closing_total_is_not_a_call(self, tmp_path):
        p = self._file(tmp_path, "s1", [self._record(1), self.SHUTDOWN])
        assert len(list(native.iter_turns(p))) == 1

    def test_a_file_of_totals_is_counted_as_unread_not_priced_as_a_turn(self, tmp_path):
        p = self._file(tmp_path, "s1", [self.SHUTDOWN])
        unknown: dict[str, int] = {}
        assert list(native.iter_turns(p, unknown=unknown)) == []
        assert unknown == {TOTALS_ONLY: 1}

    def test_a_total_from_before_the_first_record_is_not_covered_by_it(self, tmp_path):
        p = self._file(tmp_path, "s1", [self.SHUTDOWN, self._record(1), self.SHUTDOWN])
        unknown: dict[str, int] = {}
        assert len(list(native.iter_turns(p, unknown=unknown))) == 1
        assert unknown == {TOTALS_ONLY: 1}

    def test_the_long_context_suffix_is_not_part_of_the_name(self, tmp_path):
        p = self._file(tmp_path, "s1", [self._record(1, model="claude-opus-4.6-1m")])
        (t,) = native.iter_turns(p, skip_unknown=False)
        assert t.model == "claude-opus-4.6"


class TestCline:
    def _cli(self, home, task="t1", agent=None, **over):
        d = home / ".cline" / "data" / "sessions" / task
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{task}.json").write_text(json.dumps({"cwd": "/w/app"}))
        p = d / f"{agent or task}.messages.json"
        # Indented, `sessionId` before `messages`: what the Gemini CLI reader looks for too.
        p.write_text(json.dumps({"version": 1, "sessionId": task, "messages": [
            {"id": "u", "role": "user", "content": []},
            {"id": "m1", "role": "assistant", "ts": 1_798_307_902_547,
             "content": [{"type": "tool_use", "name": "read_files"}],
             "modelInfo": {"id": "gpt-5", "provider": "openai"},
             "metrics": {"inputTokens": 1_000, "outputTokens": 50, "cacheReadTokens": 700,
                         "cacheWriteTokens": 100}, **over}]}, indent=2))
        return p

    def _task(self, folder, *messages):
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / "ui_messages.json"
        p.write_text(json.dumps(list(messages)))
        return p

    def _request(self, **over):
        return {"type": "say", "say": "api_req_started", "ts": 1_798_307_902_547,
                "modelInfo": {"modelId": "gpt-5", "providerId": "openai"},
                "text": json.dumps({"tokensIn": 200, "tokensOut": 50, "cacheReads": 700,
                                    "cacheWrites": 100}), **over}

    def test_the_command_line_counts_the_cache_inside_the_input(self, isolated_home):
        p = self._cli(isolated_home)
        assert native.detect(p) == "cline"
        (t,) = _turns(native.root_for("cline"))
        assert _counts(t) == (200, 700, 100, 50)
        assert (t.tools, t.project, t.sidechain) == (("read_files",), "-w-app", False)

    def test_the_extension_counts_it_beside(self, tmp_path):
        (t,) = native.iter_turns(self._task(tmp_path / "t1", self._request()))
        assert _counts(t) == (200, 700, 100, 50)

    def test_half_written_rows_are_not_calls(self, tmp_path):
        p = self._task(tmp_path / "t1", self._request(partial=True), self._request(text="{"),
                       self._request(text="{}"), self._request(text="[" * 200_000))
        unknown: dict[str, int] = {}
        assert list(native.iter_turns(p, unknown=unknown)) == [] and not unknown

    def test_a_row_that_sums_requests_is_counted_as_unread(self, tmp_path):
        p = self._task(tmp_path / "t1", self._request(say="subagent_usage"),
                       self._request(say="deleted_api_reqs"))
        unknown: dict[str, int] = {}
        assert list(native.iter_turns(p, unknown=unknown)) == [] and unknown == {SUMMED: 2}

    def test_a_request_with_no_model_is_named_not_guessed(self, tmp_path):
        p = self._task(tmp_path / "t1", self._request(modelInfo=None))
        unknown: dict[str, int] = {}
        assert list(native.iter_turns(p, unknown=unknown)) == [] and unknown == {"unknown": 1}

    def test_a_helper_agent_in_the_same_folder_is_a_subagent(self, isolated_home):
        (t,) = native.iter_turns(self._cli(isolated_home, agent="t1__helper"))
        assert t.sidechain and t.session == "t1"

    def test_an_editor_is_found_when_the_command_line_was_never_used(self, isolated_home):
        tasks = (isolated_home / "Library" / "Application Support" / "Cursor" / "User"
                 / "globalStorage" / "saoudrizwan.claude-dev" / "tasks")
        self._task(tasks / "t9", self._request())
        assert native.root_for("cline") == tasks
        assert native.agent_of_root(tasks) == "cline"
        assert settings.get("harness") == "cline"
        assert [t.session for t in _turns(tasks)] == ["t9"]


def _goose(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE sessions (id TEXT, provider_name TEXT, working_dir TEXT)")
        db.execute("INSERT INTO sessions VALUES ('s1', 'openai', '/w/app')")
        db.execute("CREATE TABLE usage_ledger (id INTEGER PRIMARY KEY, session_id TEXT, "
                   "created_timestamp INTEGER, model TEXT, input_tokens INTEGER, output_tokens "
                   "INTEGER, cache_read_tokens INTEGER, cache_write_tokens INTEGER)")
        db.executemany("INSERT INTO usage_ledger (session_id, created_timestamp, model, "
                       "input_tokens, output_tokens, cache_read_tokens, cache_write_tokens) "
                       "VALUES ('s1', 1798308390, ?, ?, ?, ?, ?)", rows)
        db.commit()
    return path


class TestGoose:
    def test_the_cache_is_inside_the_input(self, isolated_home):
        db = _goose(isolated_home / ".local/share/goose/sessions/sessions.db",
                    [("gpt-5", 1_000, 50, 700, 100), ("gpt-5", 1_100, 60, None, None)])
        assert native.root_for("goose") == db and native.detect(db) == "goose"
        assert native.agent_of_root(db) == "goose" and native.latest_model(db) == "gpt-5"
        a, b = _turns(db)
        assert _counts(a) == (200, 700, 100, 50) and _counts(b) == (1_100, 0, 0, 60)
        assert a.ts.startswith("2026-12-26") and a.project == "-w-app"
        assert not list(db.parent.glob("sessions.db-*"))

    def test_the_sum_of_an_older_session_is_not_a_call(self, tmp_path):
        db = _goose(tmp_path / "sessions.db", [(None, 9_000_000, 50, 0, 0)])
        unknown: dict[str, int] = {}
        assert list(native.iter_turns(db, unknown=unknown)) == []
        assert unknown == {EARLIER_TOTAL: 1}

    def test_somebody_elses_sessions_database_is_no_turns(self, tmp_path):
        with closing(sqlite3.connect(tmp_path / "sessions.db")) as db:
            db.execute("CREATE TABLE sessions (id TEXT)")
            db.commit()
        assert list(native.iter_turns(tmp_path / "sessions.db")) == []


def test_kilo_code_is_read_from_the_table_it_uses(isolated_home):
    """Its database has OpenCode's `session_message` table too, without the sessions."""
    p = isolated_home / ".local/share/kilo/kilo.db"
    p.parent.mkdir(parents=True)
    message = {"role": "assistant", "modelID": "gpt-5", "providerID": "openai",
               "time": {"created": 1_798_308_390_000}, "path": {"cwd": "/w/app"},
               "tokens": {"total": 1_050, "input": 200, "output": 30, "reasoning": 20,
                          "cache": {"read": 700, "write": 100}}}
    with closing(sqlite3.connect(p)) as db:
        db.execute("CREATE TABLE session (id TEXT, directory TEXT)")
        db.execute("INSERT INTO session VALUES ('s1', '/w/app')")
        db.execute("CREATE TABLE session_message (id TEXT, session_id TEXT, type TEXT, "
                   "seq INTEGER, data TEXT)")
        db.execute("CREATE TABLE message (id TEXT, session_id TEXT, time_created INTEGER, "
                   "data TEXT)")
        db.execute("INSERT INTO message VALUES ('m1', 's1', 1, ?)", (json.dumps(message),))
        db.commit()
    assert native.root_for("kilo") == p and native.detect(p) == "kilo-code"
    assert native.agent_of_root(p) == "kilo-code"
    (t,) = _turns(p)
    assert _counts(t) == (200, 700, 100, 50) and t.thinking == 20


class TestPi:
    USAGE: ClassVar = {"input": 200, "output": 50, "cacheRead": 700, "cacheWrite": 100, "reasoning": 20}

    def _header(self, session, at, parent=None):
        return {"type": "session", "version": 3, "id": session, "timestamp": at, "cwd": "/w/app",
                **({"parentSession": f"/elsewhere/{parent}"} if parent else {})}

    def _call(self, n, at, **over):
        return {"type": "message", "id": f"e{n}", "timestamp": at,
                "message": {"role": "assistant", "provider": "openai", "model": "gpt-5",
                            "content": [{"type": "toolCall", "name": "read"}],
                            "usage": self.USAGE, **over}}

    def _forks(self, root):
        """`a` makes one call; `b` forks it and makes one; `c` forks `b` and makes one."""
        one, two, three = (self._call(n, f"2026-12-26T1{n}:30:00Z") for n in (0, 1, 2))
        a = _lines(root / "--w-app--" / "0_a.jsonl", [self._header("a", "2026-12-26T10:00:00Z"), one])
        _lines(root / "--w-app--" / "1_b.jsonl",
               [self._header("b", "2026-12-26T11:00:00Z", "0_a.jsonl"), one, two])
        # Forked into another folder.
        _lines(root / "--w-other--" / "2_c.jsonl",
               [self._header("c", "2026-12-26T12:00:00Z", "1_b.jsonl"), one, two, three])
        return a

    def test_counts_are_taken_as_written(self, tmp_path):
        p = _lines(tmp_path / "0_a.jsonl", [self._header("a", "2026-12-26T10:00:00Z"),
                                            self._call(1, "2026-12-26T10:30:00Z")])
        (t,) = native.iter_turns(p)
        assert native.detect(p) == "pi"
        assert _counts(t) == (200, 700, 100, 50)
        assert (t.session, t.project, t.tools, t.thinking) == ("a", "-w-app", ("read",), 20)

    def test_a_fork_does_not_bill_its_history_again(self, tmp_path):
        self._forks(tmp_path)
        assert sorted((t.session, t.msg_id[:5]) for t in _turns(tmp_path)) == [
            ("a", "pi:e0"), ("b", "pi:e1"), ("c", "pi:e2")]

    def test_a_deleted_parent_leaves_its_calls_counted_once(self, tmp_path):
        self._forks(tmp_path).unlink()
        assert sorted(t.session for t in _turns(tmp_path)) == ["a", "b", "c"]

    def test_a_deleted_fork_in_the_middle_does_not_split_a_call_in_two(self, tmp_path):
        self._forks(tmp_path)
        (tmp_path / "--w-app--" / "1_b.jsonl").unlink()
        assert sorted(t.msg_id[:5] for t in _turns(tmp_path)) == ["pi:e0", "pi:e1", "pi:e2"]

    def test_a_file_naming_itself_as_its_parent_ends(self, tmp_path):
        p = _lines(tmp_path / "0_a.jsonl", [self._header("a", "2026-12-26T10:00:00Z", "0_a.jsonl"),
                                            self._call(1, "2026-12-26T09:00:00Z")])
        assert [t.session for t in native.iter_turns(p)] == ["a"]

    def test_a_summary_is_priced_as_the_model_before_it(self, tmp_path):
        p = _lines(tmp_path / "0_a.jsonl", [
            self._header("a", "2026-12-26T10:00:00Z"),
            {"type": "model_change", "id": "m", "provider": "openai", "modelId": "gpt-5"},
            {"type": "compaction", "id": "c", "timestamp": "2026-12-26T10:10:00Z",
             "usage": self.USAGE}])
        assert [t.model for t in native.iter_turns(p)] == ["gpt-5"]


@pytest.mark.parametrize("name,file,junk", [
    ("copilot", "events.jsonl", '{"type":"session.usage_record","data":{"usage":[]}}'),
    ("copilot", "events.jsonl", '{"type":"session.shutdown","data":{"modelMetrics":[1]}}'),
    ("cline", "ui_messages.json", '[1, {"say":"api_req_started","text":7,"modelInfo":[]}]'),
    ("cline", "x.messages.json", '{"messages":[{"role":"assistant","metrics":3}, 4]}'),
    ("cline", "x.messages.json", "[" * 200_000),
    ("goose", "sessions.db", "SQLite format 3 but not really"),
    ("gemini", "s.json", '{"sessionId":"s","messages":5}'),
    ("gemini", "s.json", '{"messages":[{"type":"gemini","tokens":{},"toolCalls":5}]}'),
    ("pi", "a.jsonl", '{"type":"session","id":"a","parentSession":"/x/' + "n" * 5_000 + '"}'),
    ("pi", "a.jsonl", '{"type":"session","id":4,"cwd":[]}\n{"type":"usage","usage":{"input":"x"}}'),
])
def test_a_damaged_file_is_no_turns_and_no_crash(tmp_path, name, file, junk):
    (tmp_path / file).write_text(junk)
    assert list(native.iter_turns(tmp_path / file, agent=name)) == []


def test_doctor_names_each_file_by_its_agent(tmp_path):
    TestPi()._forks(tmp_path / "pi")
    _goose(tmp_path / "sessions.db", [("gpt-5", 1_000, 50, 700, 100)])
    tally, silent = classify_files(transcripts(tmp_path))
    assert tally == {"pi": 3, "goose": 1} and not silent
