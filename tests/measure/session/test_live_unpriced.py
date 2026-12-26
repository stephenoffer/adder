"""A session on an unlisted model is unpriced, not missing."""
from __future__ import annotations

import pytest

from adder.measure.session.live import render, unpriced


def _rec(model):
    return {"type": "assistant", "sessionId": "s", "timestamp": "2026-12-20T10:00:00Z",
            "message": {"id": "m", "model": model,
                        "usage": {"input_tokens": 10, "output_tokens": 5}}}


def test_the_model_is_named(write_jsonl):
    f = write_jsonl([_rec("claude-opus-9-9")]) / "s.jsonl"
    out = render(None, transcript=f)
    assert "claude-opus-9-9" in out and "No transcript found" not in out


def test_a_priced_session_has_nothing_to_name(write_jsonl):
    assert unpriced(write_jsonl([_rec("claude-opus-5-6")]) / "s.jsonl") == ""


def test_no_file_is_still_not_yet():
    assert "No transcript found" in render(None)


def test_an_unpriced_session_is_not_replaced_by_an_older_one(tmp_path, monkeypatch, write_jsonl):
    import os

    from adder.measure.session.live import current_session, current_transcript, slug_for

    d = tmp_path / slug_for(tmp_path)
    for name, model, at in (("old", "claude-opus-5-6", 1_000), ("new", "claude-opus-9-9", 2_000)):
        write_jsonl([_rec(model)], name=f"{name}.jsonl", into=d)
        os.utime(d / f"{name}.jsonl", (at, at))
    assert current_transcript(tmp_path, tmp_path).stem == "new"
    assert current_session(tmp_path, tmp_path) is None


def test_a_long_haiku_context_is_priced_at_its_long_rate():
    """Every decision here is about re-reading the context the session has."""
    from adder.measure.session.live import LiveReport

    def rep(model, context):
        return LiveReport(turns=10, context=context, spent=0, per_turn=0,
                          projected_remaining=100, projected_total=0, model=model)

    long = rep("claude-haiku-5-5", 400_000)
    # $0.50/M past 100K tokens of prompt, not $0.10.
    assert long.restart_net(handoff_tokens=0) == pytest.approx(
        400_000 * 0.50 * 0.10 * 100 / 1e6)
    # At 150K, since at 400K a compaction is due and drops what was read.
    assert (rep("claude-haiku-5-5", 150_000).read_cost(20_000)[0]
            > 4 * rep("claude-haiku-5-5", 10_000).read_cost(20_000)[0])
    assert long.compaction_net() > 4 * 260_000 * 0.10 * 0.10 * 100 / 1e6
