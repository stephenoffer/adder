"""`--pause-cold`: the first prompt after the cache expires is held, once.

A person back from lunch pays to write the whole conversation again before any
reply, and the advisor never said so. Saying it beside the prompt is too late,
since the prompt is what pays, so this holds it. A hook that holds prompts has to
be right about when not to, and most of these are that.
"""

from __future__ import annotations

import importlib.util
import io
import json
import pathlib
from datetime import datetime, timedelta, timezone

import pytest

HOOK = pathlib.Path(__file__).resolve().parents[3] / "adder/decide/hooks/session_cost_advisor.py"
COMPACTED = {"type": "system", "subtype": "compact_boundary", "sessionId": "S"}


@pytest.fixture
def ask(isolated_home, tmp_path, monkeypatch, capsys):
    """Send one prompt to a conversation left idle, and return what the hook said."""
    monkeypatch.setenv("ADDER_STATE", str(tmp_path / "advisor.json"))
    monkeypatch.setenv("ADDER_PAUSE_COLD", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")

    start = datetime.now(timezone.utc)      # so a resend finds the same last reply

    def _ask(prompt="carry on with the parser", *, idle=3.0, context=300_000, after=(), key="a", n=30):
        path = tmp_path / "projects" / "p" / "S.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        end = start - timedelta(hours=idle)
        rows = [{"type": "assistant", "sessionId": "S",
                 "timestamp": (end - timedelta(minutes=29 - i)).isoformat(),
                 "message": {"id": f"{key}{i}", "model": "claude-opus-5-6", "content": [],
                             "usage": {"input_tokens": 0, "output_tokens": 10,
                                       "cache_creation_input_tokens": 1_000,
                                       "cache_creation": {"ephemeral_1h_input_tokens": 1_000,
                                                          "ephemeral_5m_input_tokens": 0},
                                       "cache_read_input_tokens":
                                           20_000 + (context - 21_000) * i // 29}}}
                for i in range(30 - n, 30)]
        path.write_text("\n".join(json.dumps(r) for r in [*rows, *after]))
        spec = importlib.util.spec_from_file_location("_cold_hook", HOOK)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
            {"session_id": "S", "prompt": prompt, "transcript_path": str(path)})))
        assert mod.main() == 0
        out = json.loads(capsys.readouterr().out or "{}")
        return out.get("reason", "") if out.get("decision") == "block" else None
    return _ask


def test_held_once_with_the_price_then_let_through(ask):
    said = ask()
    # 300K written at the 1-hour rate, $8/M, where a warm cache is read at $0.20/M.
    assert "300,000 tokens" in said and "about $2.34" in said and "3.0 hours" in said
    assert ask() is None


def test_held_again_the_next_time_it_goes_cold(ask):
    assert ask(idle=30, key="a") and ask(idle=30, key="a") is None
    assert ask(idle=2, key="b")


@pytest.mark.parametrize("why", [
    {"idle": 0.9}, {"context": 90_000}, {"after": [COMPACTED]}, {"prompt": "/compact"},
    {"prompt": "<task-notification>done</task-notification>"}, {"prompt": "[SYSTEM] x"},
    {"prompt": "Another Claude session sent a message: hi"},
    {"prompt": ""}])
def test_not_held_when(ask, why):
    assert ask(**why) is None


def test_a_short_conversation_can_still_be_a_large_one(ask):
    assert ask(n=5)


def test_a_reply_claude_code_wrote_itself_does_not_undo_a_compaction(ask):
    own = {"type": "assistant", "sessionId": "S",
           "message": {"model": "<synthetic>", "content": [], "usage": {}}}
    assert ask(after=[COMPACTED, own]) is None


def test_a_later_reply_with_no_price_is_still_a_reply(ask):
    """It is in no session, so the conversation looked idle since the one before it."""
    now = datetime.now(timezone.utc).isoformat()
    other = {"type": "assistant", "sessionId": "S", "timestamp": now, "message": {
        "id": "u1", "model": "nope-model", "content": [],
        "usage": {"input_tokens": 300_000, "output_tokens": 5}}}
    assert ask(after=[other]) is None


@pytest.mark.parametrize("name", [{"requestId": "r1"}, {"uuid": "u1"}, {}])
def test_a_reply_with_no_message_id_is_still_the_last_one(ask, name):
    end = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    assert ask(after=[{"type": "assistant", "sessionId": "S", "timestamp": end, **name, "message": {
        "model": "claude-opus-5-6", "content": [],
        "usage": {"cache_read_input_tokens": 250_000, "output_tokens": 5}}}])


def test_shadow_mode_holds_nothing(ask, monkeypatch):
    monkeypatch.setenv("ADDER_GUARD_ENFORCE", "shadow")
    assert ask() is None


def test_a_reply_after_a_compaction_makes_it_cold_again(ask):
    end = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    reply = {"type": "assistant", "sessionId": "S", "timestamp": end, "message": {
        "id": "z", "model": "claude-opus-5-6", "content": [], "usage": {
            "input_tokens": 0, "cache_read_input_tokens": 250_000, "output_tokens": 5}}}
    assert "250,000 tokens" in ask(after=[COMPACTED, reply])
    side = {**reply, "isSidechain": True}
    # Idle for less, so it is a new pause that has not been asked about yet.
    assert ask(after=[COMPACTED, side], idle=1.5) is None
    assert ask(after=[side], idle=1.5)


@pytest.mark.parametrize("name,value", [
    ("ADDER_PAUSE_COLD", "0"), ("CLAUDE_CODE_ENTRYPOINT", "sdk-cli"),
    ("CLAUDE_CODE_ENTRYPOINT", "sdk-py"), ("CLAUDE_CODE_ENTRYPOINT", "")])
def test_opt_in_and_never_where_nobody_is_there(ask, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    assert ask() is None


def test_never_held_when_it_cannot_remember_having_asked(ask, monkeypatch, tmp_path):
    """Otherwise every resend is held too, and there is no way past it."""
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("ADDER_STATE", str(tmp_path / "file" / "advisor.json"))
    assert ask() is None


def test_a_repository_cannot_turn_it_on(ask, monkeypatch, tmp_path):
    monkeypatch.delenv("ADDER_PAUSE_COLD")
    (tmp_path / ".adder.json").write_text('{"pause_cold": true}')
    monkeypatch.chdir(tmp_path)
    assert ask() is None
