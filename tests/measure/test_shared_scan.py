"""One reader of the shared scan may not change what another one sees."""

from __future__ import annotations

import json

from adder.core.scan import read_records


def _reader(every: bool):
    seen, files = [], 0
    while (item := (yield every)) is not None:
        path, d = item
        if d is None:
            files += 1
        else:
            seen.append((path.name, d["n"]))
    return files, seen


def test_a_line_nested_too_deep_ends_no_report(tmp_path, isolated_home, capsys):
    from adder.cli import main

    deep = "[" * 200_000 + '"assistant" "user" "tool_use" "tool_result"'
    good = {"type": "assistant", "sessionId": "s", "timestamp": "2026-08-01T10:00:00Z",
            "message": {"id": "m1", "model": "claude-opus-5", "content": [
                {"type": "tool_use", "id": "u1", "name": "Read", "input": {"file_path": "/a"}}],
                "usage": {"input_tokens": 9, "output_tokens": 9}}}
    (tmp_path / "s.jsonl").write_text(json.dumps(good) + "\n" + deep)
    (tmp_path / "only.jsonl").write_text(deep)
    for command in ("trace", "tools", "context", "spec", "quality", "reread", "guard", "doctor"):
        assert main([command, str(tmp_path)]) in (0, 1), command


def test_each_reader_gets_what_it_would_get_alone(tmp_path):
    for name in ("a", "b"):
        (tmp_path / f"{name}.jsonl").write_text("\n".join([
            json.dumps({"type": "attachment", "n": 1}), "{not json", '["assistant"]',
            "[" * 200_000 + '"assistant"', json.dumps({"type": "user", "n": 2}),
            json.dumps({"type": "assistant", "n": 3})]))
    alone = [read_records(tmp_path, [_reader(e)])[0] for e in (False, True)]
    assert alone[0] == (2, [(f, n) for f in ("a.jsonl", "b.jsonl") for n in (2, 3)])
    assert alone[1] == (2, [(f, n) for f in ("a.jsonl", "b.jsonl") for n in (1, 2, 3)])
    assert read_records(tmp_path, [_reader(False), _reader(True)]) == alone
    assert read_records(tmp_path, [_reader(True), _reader(False)]) == alone[::-1]
