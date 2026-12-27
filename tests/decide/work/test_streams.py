"""Each agent's stream, as its released program printed it. Shapes copied, values cut."""

from __future__ import annotations

import json

import pytest

from adder.decide.work.streams import RUNNERS, Billed, Said, Step, Usage, events

CMD = {"command": "cat nope"}

# agent -> (records of one failed command, one reply and its usage), in order.
STREAMS = {
    "claude-code": [
        {"type": "assistant", "message": {"id": "m1", "content": [
            {"type": "tool_use", "id": "t", "name": "Bash", "input": CMD}],
            "usage": {"input_tokens": 200, "cache_read_input_tokens": 800,
                      "cache_creation_input_tokens": 100, "output_tokens": 50}}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t", "is_error": True, "content": "no file"}]}},
        {"type": "assistant", "message": {"id": "m2", "content": [{"type": "text", "text": "done"}]}},
    ],
    "qwen-code": [
        {"type": "assistant", "message": {"id": "m1", "content": [
            {"type": "tool_use", "id": "t", "name": "run_shell_command", "input": CMD}],
            "usage": {"input_tokens": 1000, "cache_read_input_tokens": 800, "output_tokens": 50}}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t", "is_error": True, "content": "no file"}]}},
        {"type": "assistant", "message": {"id": "m2", "content": [{"type": "text", "text": "done"}]}},
    ],
    "opencode": [
        {"type": "tool_use", "part": {"tool": "bash", "state": {
            "status": "completed", "input": CMD, "output": "no file", "metadata": {"exit": 1}}}},
        {"type": "step_finish", "part": {"tokens": {
            "input": 200, "output": 30, "reasoning": 20, "cache": {"write": 0, "read": 800}}}},
        {"type": "text", "part": {"type": "text", "text": "done"}},
    ],
    "codex": [
        {"type": "item.started", "item": {"type": "command_execution", "command": "cat nope",
                                          "exit_code": None, "status": "in_progress"}},
        {"type": "item.completed", "item": {"type": "command_execution", "command": "cat nope",
                                            "aggregated_output": "no file", "exit_code": 1,
                                            "status": "failed"}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "done"}},
        {"type": "turn.completed", "usage": {"input_tokens": 1000, "cached_input_tokens": 800,
                                             "output_tokens": 50}},
    ],
    "copilot-cli": [
        {"type": "tool.execution_start", "data": {"toolCallId": "t", "toolName": "bash",
                                                  "arguments": CMD}},
        # `success` is true for a command that exited 1.
        {"type": "tool.execution_complete", "data": {"toolCallId": "t", "success": True, "result": {
            "content": "no file\n<shellId: 0 completed with exit code 1>"}}},
        {"type": "assistant.message", "data": {"content": "done", "outputTokens": 50}},
    ],
    "goose": [
        {"type": "message", "message": {"role": "assistant", "content": [
            {"type": "toolRequest", "id": "t", "toolCall": {
                "status": "success", "value": {"name": "shell", "arguments": CMD}}}]}},
        {"type": "message", "message": {"role": "user", "content": [
            {"type": "toolResponse", "id": "t", "toolResult": {"status": "success", "value": {
                "content": [{"type": "text", "text": "no file"}], "isError": True}}}]}},
        {"type": "message", "message": {"role": "assistant", "content": [
            {"type": "text", "text": "done"}]}},
        {"type": "complete", "input_tokens": 1000, "output_tokens": 50,
         "cache_read_input_tokens": 800, "cache_write_input_tokens": 0},
    ],
    "pi": [
        {"type": "tool_execution_start", "toolCallId": "t", "toolName": "bash", "args": CMD},
        {"type": "tool_execution_end", "toolCallId": "t", "toolName": "bash", "isError": True,
         "result": {"content": [{"type": "text", "text": "no file"}]}},
        {"type": "turn_end", "message": {"content": [{"type": "text", "text": "done"}], "usage": {
            "input": 200, "output": 50, "cacheRead": 800, "cacheWrite": 0}}},
    ],
}
STREAMS["kilo-code"] = STREAMS["opencode"]


def read(agent: str, records) -> list:
    calls: dict[str, str] = {}
    return [e for r in records for e in events(json.dumps(r), RUNNERS[agent], calls)]


@pytest.mark.parametrize("agent", sorted(RUNNERS))
class TestEveryAgent:
    def test_a_failed_command_is_a_failed_step_with_its_arguments(self, agent):
        (step,) = [e for e in read(agent, STREAMS[agent]) if isinstance(e, Step)]
        assert step.failed and "cat nope" in step.call and "no file" in step.said

    def test_the_reply_is_read(self, agent):
        assert Said("done") in read(agent, STREAMS[agent])

    def test_cached_tokens_are_not_also_counted_as_fresh(self, agent):
        uses = [e for e in read(agent, STREAMS[agent]) if isinstance(e, Usage)]
        if agent == "copilot-cli":
            assert uses == []            # it prints no input count, so no cost is made up
        else:
            assert [(u.fresh, u.cached, u.out) for u in uses] == [(200, 800, 50)]

    def test_noise_is_not_an_event(self, agent):
        for line in ("", "goose is ready", "[1, 2]", "null", '{"type": "new.kind"}',
                     '{"type": "assistant", "message": 3}', '{"type": "message", "message": []}',
                     "[" * 100_000):
            assert events(line, RUNNERS[agent], {}) == []


class TestWhatIsEasyToGetWrong:
    def test_a_copilot_command_that_worked_is_not_a_failure(self):
        rows = json.loads(json.dumps(STREAMS["copilot-cli"]).replace("exit code 1", "exit code 0"))
        assert not next(e for e in read("copilot-cli", rows) if isinstance(e, Step)).failed

    def test_a_subagents_context_is_not_this_runs(self):
        row = {**STREAMS["claude-code"][0], "parent_tool_use_id": "x"}
        (u,) = [e for e in read("claude-code", [row]) if isinstance(e, Usage)]
        assert (u.context, u.cached) == (0, 800)


class TestCommands:
    def test_nothing_is_allowed_beyond_edits_and_the_check_unless_asked(self):
        for r in RUNNERS.values():
            plain = r.command("m", "do it", check="pytest -q")
            assert not set(plain) & set(r.anything), r.name
            assert plain[plain.index("--model") + 1] == "m" and plain[-1] == "do it"

    def test_the_check_may_be_run_where_that_can_be_said(self):
        for name in ("claude-code", "copilot-cli", "qwen-code"):
            assert any("(pytest -q)" in a for a in RUNNERS[name].command("m", "x", check="pytest -q"))

    def test_allow_all_is_passed_on(self):
        assert "--yolo" in RUNNERS["qwen-code"].command("m", "x", allow_all=True)


def test_claude_code_is_billed_for_all_it_wrote_and_not_for_its_first_token():
    # As 2.1.358 prints it: the `assistant` record has the count from before the reply.
    begun = {"input_tokens": 1000, "output_tokens": 1}
    rows = [
        {"type": "stream_event", "parent_tool_use_id": None, "event": {
            "type": "message_start", "message": {"id": "m", "usage": begun}}},
        {"type": "assistant", "message": {"id": "m", "usage": begun, "content": []}},
        {"type": "stream_event", "parent_tool_use_id": None, "event": {
            "type": "message_delta", "usage": {"output_tokens": 5000, "input_tokens": None}}},
        {"type": "result", "subtype": "success", "total_cost_usd": 0.0026},
    ]
    start, first, last, bill = read("claude-code", rows)
    assert start == first == Usage(1000, 0, 1, 0, 1000, "m")
    assert last == Usage(1000, 0, 5000, 0, 1000, "m")
    assert bill == Billed(0.0026)
