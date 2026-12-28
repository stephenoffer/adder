"""A forked conversation's file opens with a copy of its parent's records.

`load_sessions` keyed a turn on its session and message id, and a copy carries the fork's
own session id: 5,170 messages of one history were billed twice, $1,206 of $51,894.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from adder.core.filters import Window
from adder.core.trace import load_sessions
from adder.evaluate.replay import plan, simulate
from adder.measure.session import live, quality, speculation
from adder.measure.spend import debt
from adder.measure.window import context, tools

ORDERS = list(itertools.permutations("abc"))


def _reply(session, n, *, out=1_000, stop="end_turn", read=10_000, model="claude-opus-5-6"):
    return {"type": "assistant", "sessionId": session, "uuid": f"a{n}",
            "timestamp": f"2026-12-01T10:{n:02}:00Z",
            "message": {"id": f"m{n}", "model": model, "stop_reason": stop,
                        "content": [{"type": "text", "text": "word " * 40}],
                        "usage": {"input_tokens": 10, "output_tokens": out,
                                  "cache_read_input_tokens": read}}}


def _prompt(session, n):
    return {"type": "user", "sessionId": session, "uuid": f"u{n}", "entrypoint": "cli",
            "timestamp": f"2026-12-01T10:{n:02}:00Z",
            "message": {"role": "user", "content": "no, that is wrong, do it again"}}


def _fork(records, session, parent):
    return [{**r, "sessionId": session,
             "forkedFrom": {"sessionId": parent, "messageUuid": r["uuid"]}} for r in records]


def _family(names):
    """A conversation of two turns, a fork of it with one more, and a fork of that."""
    top, mid, low = names
    a = [_prompt(top, 1), _reply(top, 1), _prompt(top, 2), _reply(top, 2)]
    b = [*_fork(a, mid, top), _prompt(mid, 3), _reply(mid, 3)]
    c = [*_fork(b, low, mid), _prompt(low, 4), _reply(low, 4)]
    return {top: a, mid: b, low: c}


def _write(tmp_path, files):
    d = tmp_path / "proj"
    d.mkdir(exist_ok=True)
    for name, records in files.items():
        (d / f"{name}.jsonl").write_text("\n".join(map(json.dumps, records)))
    return tmp_path


def _turns(root, **kw):
    return {k: [t.msg_id for t in s.turns] for k, s in load_sessions(root, **kw).items()}


@pytest.mark.parametrize("names", ORDERS)
@pytest.mark.parametrize("cached", [False, True])
def test_each_turn_is_billed_where_it_happened(tmp_path, names, cached):
    root = _write(tmp_path, _family(names))
    top, mid, low = names
    for _ in range(2):
        assert _turns(root, use_cache=cached) == {top: ["m1", "m2"], mid: ["m3"], low: ["m4"]}


@pytest.mark.parametrize("names", ORDERS)
def test_a_copy_stands_in_for_a_parent_that_is_gone(tmp_path, names):
    top, mid, low = names
    files = _family(names)
    del files[top]
    assert _turns(_write(tmp_path, files)) == {mid: ["m1", "m2", "m3"], low: ["m4"]}


def test_two_forks_of_a_lost_parent_share_one_copy(tmp_path):
    a = [_reply("gone", 1)]
    root = _write(tmp_path, {"x": [*_fork(a, "x", "gone"), _reply("x", 2)],
                             "y": [*_fork(a, "y", "gone"), _reply("y", 3)]})
    assert _turns(root) == {"x": ["m1", "m2"], "y": ["m3"]}


def test_the_same_id_in_an_unrelated_session_is_not_a_copy(tmp_path):
    root = _write(tmp_path, {"a": [_reply("a", 1)], "b": _fork([_reply("a", 1)], "b", "a"),
                             "c": [_reply("c", 1)]})
    assert _turns(root) == {"a": ["m1"], "c": ["m1"]}


def test_two_forks_of_each_other_end(tmp_path):
    a = [_reply("a", 1)]
    root = _write(tmp_path, {"a": _fork(a, "a", "b"), "b": _fork(a, "b", "a")})
    assert sum(map(len, _turns(root).values())) == 1


def test_a_copy_that_was_finished_completes_the_original(tmp_path):
    whole = _reply("a", 1, out=9_000)
    root = _write(tmp_path, {"a": [_reply("a", 1, out=3, stop=None)],
                             "b": [*_fork([whole], "b", "a"), _reply("b", 2)]})
    [t] = load_sessions(root)["a"].turns
    assert t.out == 9_000 and t.final and not t.forked


def test_no_report_counts_a_copy(tmp_path):
    root = _write(tmp_path, _family("abc"))
    q = quality.scan(root)
    assert (q.sessions, q.turns, q.user_prompts, q.corrections) == (3, 4, 4, 4)
    alone = tmp_path / "alone"
    alone.mkdir()
    _write(alone, {"a": [r for n in range(1, 5) for r in (_prompt("a", n), _reply("a", n))]})
    one, many = tools.scan(alone), tools.scan(root / "proj")
    assert (one.user_tokens, one.assistant_tokens) == (many.user_tokens, many.assistant_tokens)
    one, many = context.scan(alone), context.scan(root / "proj")
    assert (one.user_messages, one.assistant_text) == (many.user_messages, many.assistant_text)
    s = speculation.scan(root / "proj")
    assert sum(s.assistant_turns.values()) == 4
    assert sum(map(len, s.steers.values())) == 4


@pytest.mark.parametrize("names", ORDERS)
def test_a_report_by_session_agrees_with_the_bill(tmp_path, names):
    root = _write(tmp_path, _family(names))
    assert dict(speculation.scan(root).assistant_turns) == {
        k: len(v) for k, v in _turns(root).items()}


def test_a_prompt_repeated_by_a_resumed_file_counts_once(tmp_path):
    root = _write(tmp_path, {"a": [_prompt("a", 1), _reply("a", 1)],
                             "b": [_prompt("b", 1), _prompt("b", 2), _reply("b", 2)]})
    assert quality.scan(root).user_prompts == 2
    alone = tmp_path / "alone"
    alone.mkdir()
    _write(alone, {"a": [_prompt("a", 1), _prompt("a", 2)]})
    assert tools.scan(root / "proj").user_tokens == tools.scan(alone).user_tokens
    assert context.scan(root / "proj").user_messages == context.scan(alone).user_messages


def test_a_fork_is_not_told_it_paid_for_its_parent(tmp_path):
    root = _write(tmp_path, _family("abc"))
    at = root / "proj" / "c.jsonl"
    assert [t.msg_id for t in live.current_session(transcript=at).turns] == ["m4"]
    _write(tmp_path, {"d": _fork([_reply("a", 1)], "d", "a")})
    assert live.current_session(transcript=root / "proj" / "d.jsonl").n_turns == 1


def test_subagent_forks_leave_the_turn_with_the_agent_that_streamed_it(tmp_path):
    """The fork's copy is the finished one, so the fuller record is not the original."""
    d = tmp_path / "proj" / "s" / "subagents"
    d.mkdir(parents=True)
    for agent, out, stop in (("a", 900, "end_turn"), ("b", 3, None), ("c", 900, "end_turn")):
        r = {**_reply("s", 1, out=out, stop=stop), "agentId": agent, "isSidechain": True}
        (d / f"agent-{agent}.jsonl").write_text(json.dumps(r))
    for _ in range(2):          # from the cache, the second time
        [t] = load_sessions(tmp_path, use_cache=True)["s"].turns
        assert (t.agent_id, t.out, t.final) == ("b", 900, True)


def test_merging_copies_does_not_change_what_is_cached(tmp_path, monkeypatch):
    from adder.core import trace

    monkeypatch.setattr(trace, "CACHE_PATH", tmp_path / "cache")
    root = _write(tmp_path, {"a": [_reply("s", 1, out=3, stop=None)], "b": [_reply("s", 1)]})
    load_sessions(root, use_cache=True)
    by = {Path(k).name: v[1][0] for k, v in trace._cache_load().items()}
    assert (by["a.jsonl"].out, by["a.jsonl"].final) == (3, False)
    assert (by["b.jsonl"].out, by["b.jsonl"].final) == (1_000, True)


def test_half_a_character_does_not_stop_a_report(tmp_path):
    from adder.decide import guard
    from adder.measure.window import reread

    assert reread.digest("cut \ud83d here") != reread.digest("cut here")
    state = guard.GuardState()
    guard.observe("Write", {"file_path": str(tmp_path / "f"), "content": "\ud83d"}, state,
                  guard.Verdict("allow", ""))
    assert state.wrote_hash


@pytest.mark.parametrize("names", ORDERS)
def test_a_missing_link_does_not_bill_the_history_again(tmp_path, names):
    """c was forked from b and b from a. With b deleted, c kept its copies of a's turns."""
    top, mid, low = names
    files = _family(names)
    del files[mid]
    root = _write(tmp_path, files)
    assert _turns(root) == {top: ["m1", "m2"], low: ["m3", "m4"]}
    q = quality.scan(root)
    assert (q.turns, q.user_prompts) == (4, 4)


def test_forks_of_different_lost_parents_share_one_copy(tmp_path):
    a = [_reply("gone", 1)]
    root = _write(tmp_path, {"x": [*_fork(a, "x", "gone"), _reply("x", 2)],
                             "y": [*_fork(a, "y", "gone-too"), _reply("y", 3)]})
    assert sum(map(len, _turns(root).values())) == quality.scan(root).turns == 3
    assert sum(speculation.scan(root).assistant_turns.values()) == 3


def test_a_parent_without_the_copied_record_does_not_hide_it(tmp_path):
    root = _write(tmp_path, {"a": [_reply("a", 9)],
                             "b": [*_fork([_prompt("a", 1), _reply("a", 1)], "b", "a"),
                                   _reply("b", 2)]})
    assert _turns(root) == {"a": ["m9"], "b": ["m1", "m2"]}
    q = quality.scan(root)
    assert (q.turns, q.user_prompts) == (3, 1)


@pytest.mark.parametrize("cached", [False, True])
def test_turns_with_no_price_are_counted_once_too(tmp_path, cached):
    files = _family("abc")
    for records in files.values():
        for r in records:
            if r["type"] == "assistant":
                r["message"]["model"] = "glm-9"
    for _ in range(2):
        unknown, volume = {}, {}
        load_sessions(_write(tmp_path, files), use_cache=cached, unknown=unknown, volume=volume)
        assert unknown == {"glm-9": 4} and volume["glm-9"]["out"] == 4_000


def _long(tmp_path):
    """A conversation that opened at 40K, forked at 300K, then three turns of the fork."""
    a = [_reply("a", n, read=c) for n, c in ((1, 40_000), (2, 160_000), (3, 300_000))]
    b = [*_fork(a, "b", "a"), *(_reply("b", n, read=300_000 + 1_000 * n) for n in (4, 5, 6))]
    return _write(tmp_path, {"a": a, "b": b})


def test_a_forks_history_is_not_its_system_prompt(tmp_path):
    root = _long(tmp_path)
    now = live.current_session(transcript=root / "proj" / "b.jsonl")
    stored = load_sessions(root)["b"]
    for s in (now, stored):
        assert (s.n_turns, s.base_context, s.opened.context) == (3, 40_010, 40_010)
    one = Window(sessions=("b",)).apply(load_sessions(root))["b"]
    assert one.base_context == 40_010


def test_a_replay_reopens_a_fork_where_its_parent_opened(tmp_path):
    root = _long(tmp_path)
    sessions = load_sessions(root)
    fork = plan.prepare({"b": sessions["b"]})
    cost = sessions["b"].cost
    assert plan.replay(fork, plan.Regime()).total == pytest.approx(cost)
    # A 21K opening takes 19K off each of three turns, not 280K.
    lean = plan.replay(fork, plan.Regime(prefix_tokens=21_000)).total
    assert 0 < cost - lean < 3 * 20_000 * 0.4 / 1e6
    # Restarted after one turn it carries 40K, not 300K.
    split = plan.replay(fork, plan.Regime(split_turns=1)).total
    assert split < cost - 0.03


def test_the_finished_record_keeps_its_details(tmp_path):
    part, whole = _reply("s", 1, out=3, stop=None), _reply("s", 1)
    whole["message"]["content"] = [{"type": "tool_use", "id": "t", "name": "Read"}]
    part["message"]["content"] = [{"type": "tool_use", "id": "g", "name": "Grep"}]
    whole["message"]["usage"]["cache_creation"] = {"ephemeral_1h_input_tokens": 500}
    whole["message"]["usage"]["cache_creation_input_tokens"] = 500
    for order in (("a", "b"), ("b", "a")):
        root = _write(tmp_path, dict(zip(order, ([part], [whole]), strict=True)))
        [t] = load_sessions(root)["s"].turns
        assert (set(t.tools), t.ttl, t.out) == ({"Read", "Grep"}, "1h", 1_000)


def test_the_levers_see_a_forks_history_as_history(tmp_path):
    fork = {"b": load_sessions(_long(tmp_path))["b"]}
    _, floor, pool = debt.decompose_read_cost(fork)
    assert floor == pytest.approx(3 * 40_010 * 0.2 / 1e6)
    assert pool > 5 * floor
    b = fork["b"]
    whole = simulate.simulate(b, simulate.Intervention())
    assert whole == pytest.approx(sum(t.context for t in b.turns) * 0.2 / 1e6)
    split = simulate.simulate(b, simulate.Intervention(split_turns=1))
    assert split < whole / 2


def test_a_limit_still_limits(tmp_path):
    assert context.scan(_write(tmp_path, _family("abc")), limit=1).n_files == 1


def test_a_fork_does_not_make_another_file_look_like_a_copy(tmp_path):
    """`r` repeats a's records with no link. `load_sessions` bills it, fork or no fork."""
    a = [_reply("a", 1), _reply("a", 2)]
    files = {"a": a, "r": [{**x, "sessionId": "r"} for x in a]}
    root = _write(tmp_path, files)
    before = dict(speculation.scan(root).assistant_turns)
    _write(tmp_path, {"z": [*_fork(a, "z", "a"), _reply("z", 3)]})
    assert dict(speculation.scan(root).assistant_turns) == {**before, "z": 1}


def test_a_lost_parents_copy_goes_to_the_same_fork_everywhere(tmp_path):
    a = [_reply("gone", 1)]
    for folder, name, n in (("p2", "x", 2), ("p1", "y", 3)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / f"{name}.jsonl").write_text(
            "\n".join(map(json.dumps, [*_fork(a, name, "gone"), _reply(name, n)])))
    assert dict(speculation.scan(tmp_path).assistant_turns) == {
        k: len(v) for k, v in _turns(tmp_path).items()} == {"x": 2, "y": 1}
