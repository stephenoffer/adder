"""The duplicate-read guard, spoken to in each agent's own event format.

The refusal says "this file is already in your context". Most tests here are
ways that could be false: a cut result, a slice, a script that kept the output
to itself, a compaction, another agent's context, a file that changed.
"""

from __future__ import annotations

import io
import json

import pytest

from adder.decide import guard
from adder.decide.hooks import dialect
from adder.decide.hooks.run import main

BODY = "".join(f"line {i}: some ordinary source text to carry\n" for i in range(400))
EVENTS = {"codex": ("PreToolUse", "PostToolUse", "PreCompact"),
          "gemini": ("BeforeTool", "AfterTool", "PreCompress"),
          "qwen": ("PreToolUse", "PostToolUse", "PreCompact")}


class Agent:
    """One agent session, sending events through the real entry point."""

    def __init__(self, name, tmp_path, capsys, monkeypatch):
        self.name, self.dir = name, tmp_path / "work"
        self.dir.mkdir()
        self.file = self.dir / "notes.md"
        self.file.write_text(BODY)
        self.transcript = tmp_path / "rollout.jsonl"
        self.transcript.write_text("")
        self.capsys, self.mp = capsys, monkeypatch
        self.extra = {}

    def send(self, event, **kw):
        p = {"hook_event_name": event, "session_id": "s1", "cwd": str(self.dir),
             "transcript_path": str(self.transcript), "model": "gpt-5.3-codex",
             **self.extra, **kw}
        self.mp.setattr("sys.stdin", io.StringIO(json.dumps(p)))
        assert main(["--agent", self.name]) == 0
        out = self.capsys.readouterr().out
        return json.loads(out) if out else {}

    def call(self, **args):
        if self.name == "codex":
            return {"tool_name": "Bash", "tool_input": {"command": "cat notes.md", **args}}
        return {"tool_name": "read_file", "tool_input": {"file_path": str(self.file), **args}}

    def before(self, **args):
        return self.send(EVENTS[self.name][0], **self.call(**args))

    def after(self, text=BODY, *, shown=True, **args):
        """The call ran and returned `text`; `shown` puts it in the transcript."""
        if shown:
            self.record({"type": "response_item", "payload": {
                "type": "function_call_output", "call_id": "c", "output": f"Output:\n{text}"}})
        return self.send(EVENTS[self.name][1], tool_response={"llmContent": text},
                         **self.call(**args))

    def record(self, row):
        with self.transcript.open("a") as fh:
            fh.write(json.dumps(row) + "\n")

    def read(self, text=BODY, **kw):
        assert self.before() == {}
        assert self.after(text, **kw) == {}


@pytest.fixture(params=dialect.AGENTS)
def agent(request, tmp_path, capsys, monkeypatch, isolated_home):
    monkeypatch.chdir(tmp_path)
    return Agent(request.param, tmp_path, capsys, monkeypatch)


@pytest.fixture
def codex(tmp_path, capsys, monkeypatch, isolated_home):
    monkeypatch.chdir(tmp_path)
    return Agent("codex", tmp_path, capsys, monkeypatch)


def _refused(out) -> bool:
    return (out.get("decision") == "deny"
            or out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny")


class TestTheRefusal:
    def test_the_second_read_is_refused_once_and_then_allowed(self, agent):
        agent.read()
        out = agent.before()
        assert _refused(out)
        assert "already in this context" in json.dumps(out)
        assert agent.before() == {}

    def test_it_is_written_in_the_agents_format(self, agent):
        agent.read()
        out = agent.before()
        if agent.name == "gemini":
            assert set(out) == {"decision", "reason"}
        else:
            assert set(out["hookSpecificOutput"]) == {
                "hookEventName", "permissionDecision", "permissionDecisionReason"}

    def test_the_shell_and_the_read_tool_share_one_memory(self, agent):
        agent.read()
        tool = "Bash" if agent.name == "codex" else "run_shell_command"
        out = agent.send(EVENTS[agent.name][0], tool_name=tool,
                         tool_input={"command": f"cat '{agent.file}'"})
        assert _refused(out)


class TestWhenTheFileIsNotInTheContext:
    def test_a_cut_result_is_not_a_read(self, agent):
        agent.read(BODY[:4_000] + "\n... truncated ...\n" + BODY[-4_000:])
        assert agent.before() == {}

    def test_a_read_nobody_saw_the_result_of_is_not_a_read(self, agent):
        agent.before()
        assert agent.before() == {}

    def test_a_file_that_changed_can_be_read_again(self, agent):
        agent.read()
        agent.file.write_text(BODY + "more\n")
        assert agent.before() == {}

    def test_compaction_clears_the_memory(self, agent):
        agent.read()
        agent.send(EVENTS[agent.name][2])
        assert agent.before() == {}

    def test_a_subagent_neither_teaches_nor_is_refused(self, agent):
        agent.read()
        agent.extra = {"agent_id": "a1"}
        assert agent.before() == {}

    def test_a_subagents_read_is_not_the_main_sessions(self, agent):
        agent.extra = {"agent_id": "a1"}
        agent.read()
        agent.extra = {}
        assert agent.before() == {}

    def test_a_slice_is_not_the_file(self, tmp_path, capsys, monkeypatch, isolated_home):
        monkeypatch.chdir(tmp_path)
        g = Agent("gemini", tmp_path, capsys, monkeypatch)
        part = {"start_line": 1, "end_line": 400}
        assert g.before(**part) == {}
        g.after(**part)
        assert g.before() == {}


class TestCodexScripts:
    """In script mode the hook sees output the model may never be shown."""

    def test_output_the_script_kept_is_not_in_the_context(self, codex):
        codex.read(shown=False)
        assert codex.before() == {}

    def test_text_the_transcript_holds_from_before_a_compaction_does_not_count(self, codex):
        codex.read()
        codex.record({"type": "compacted", "payload": {"message": "summary"}})
        assert codex.before() == {}

    def test_nor_text_from_a_turn_that_may_have_been_rolled_back(self, codex):
        codex.read()
        codex.record({"type": "event_msg", "payload": {
            "type": "thread_rolled_back", "num_turns": 1}})
        assert codex.before() == {}

    def test_the_file_quoted_by_the_user_is_not_a_result(self, codex):
        codex.read(shown=False)
        codex.record({"type": "response_item", "payload": {
            "type": "message", "output": BODY, "note": '_output"'}})
        assert codex.before() == {}

    def test_a_remote_command_is_left_alone(self, codex):
        codex.read()
        codex.extra = {"tool_target_is_remote": True}
        assert codex.before() == {}


class TestLevels:
    def test_off_refuses_nothing(self, agent, monkeypatch):
        monkeypatch.setenv("ADDER_GUARD_ENFORCE", "off")
        agent.read()
        assert agent.before() == {}

    def test_shadow_records_and_says_nothing(self, agent, monkeypatch):
        monkeypatch.setenv("ADDER_GUARD_ENFORCE", "shadow")
        agent.read()
        assert agent.before() == {}
        assert [f["action"] for f in guard.load_fires()] == ["shadow"]


class TestFailingOpen:
    @pytest.mark.parametrize("stdin", ["", "[]", "{}", '{"hook_event_name": "PreToolUse"}',
                                       ('{"session_id": "s", "hook_event_name": "PreToolUse",'
                                        ' "tool_name": "Bash", "tool_input": []}')])
    def test_a_payload_it_does_not_know(self, stdin, capsys, monkeypatch, isolated_home):
        monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
        assert main(["--agent", "codex"]) == 0
        assert capsys.readouterr().out == ""

    def test_an_unknown_agent(self, capsys):
        assert main(["--agent", "nonesuch"]) == 0
        assert capsys.readouterr().out == ""


class TestPrintConfig:
    @pytest.mark.parametrize("name", dialect.AGENTS)
    def test_it_prints_json_and_writes_nothing(self, name, capsys, isolated_home):
        before = sorted(isolated_home.rglob("*"))
        assert main(["--print-config", name]) == 0
        text = capsys.readouterr().out
        block = json.loads("\n".join(x for x in text.splitlines() if not x.startswith("#")))
        assert set(block["hooks"]) == set(EVENTS[name])
        assert f"adder hook --agent {name}" in text
        assert sorted(isolated_home.rglob("*")) == before

    def test_timeouts_are_in_each_agents_unit(self):
        """Gemini CLI counts milliseconds; 10 there is a hook that never finishes."""
        assert '"timeout": 10000' in dialect.print_config("gemini")
        assert '"timeout": 10\n' in dialect.print_config("codex")


class TestPrintCheck:
    def blocks(self, capsys, agent, *more):
        assert main(["--print-config", agent, "--check", "make 'a b'", "--worker", 'x/"m"', *more]) == 0
        text = capsys.readouterr().out
        hooks, rest = text.split("\n# 2. Save as ")
        worker, registry = rest.split("\n# 3. ")
        return hooks.split("sees. If it is not, nothing is checked.\n")[1], worker, registry.split("\n", 1)[1].split("\n\n#")[0], text

    @pytest.mark.parametrize("agent", dialect.CHECKERS)
    def test_the_hook_it_prints_holds_the_worker_it_prints(self, agent, capsys, isolated_home,
                                                           tmp_path, monkeypatch):
        """The events are as both agents sent them to a stand-in model."""
        monkeypatch.chdir(tmp_path)
        before = sorted(isolated_home.rglob("*"))
        hooks, worker, registry, _ = self.blocks(capsys, agent)
        assert sorted(isolated_home.rglob("*")) == before                  # nothing written
        assert set(json.loads(hooks)["hooks"]) == {"SessionStart", "SubagentStop"}
        assert "adder hook worker-check" in hooks and "checked-worker" in worker
        assert json.loads(registry) == {"checks": {str(tmp_path.resolve()): "make 'a b'"}}

        # Claude Code's own check, on another worker, is not this agent's.
        for where, check in ((isolated_home / ".claude", {"command": "exit 0", "worker": "sonnet"}),
                             (dialect.check_file(agent).parent, "echo 1 failed&& exit 1")):
            where.mkdir(exist_ok=True)
            (where / "adder.json").write_text(json.dumps({"checks": {str(tmp_path.resolve()): check}}))

        def send(**payload):
            event = {"session_id": "s", "cwd": str(tmp_path), **payload}
            monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
            assert main(["worker-check", "--agent", agent]) == 0
            return json.loads(capsys.readouterr().out)

        said = send(hook_event_name="SessionStart")["hookSpecificOutput"]["additionalContext"]
        assert "`checked-worker`" in said and "sonnet" not in said
        said = send(hook_event_name="SubagentStop", agent_id="a", agent_type="checked-worker",
                    stop_hook_active=False, last_assistant_message="done")
        assert said["decision"] == "block" and "1 failed" in said["reason"]

    def test_run_below_the_top_of_a_repository_it_says_so(self, capsys, tmp_path, monkeypatch):
        (tmp_path / ".git").mkdir()
        (tmp_path / "sub").mkdir()
        monkeypatch.chdir(tmp_path)
        assert "rest of the" not in self.blocks(capsys, "codex")[3]
        monkeypatch.chdir(tmp_path / "sub")
        assert "rest of the" in self.blocks(capsys, "codex")[3]

    def test_odd_characters_stay_valid_toml(self):
        text = "\x7f \U0001f600 \\ \" \n"
        assert dialect._quoted(text).isprintable() and json.loads(dialect._quoted(text)) == text

    def test_the_agent_files_read_back(self, capsys):
        _, worker, _, text = self.blocks(capsys, "codex")
        assert "AGENTS.md" in text                      # Codex will not delegate unasked
        fields = dict(x.split(" = ", 1) for x in worker.splitlines()[1:] if " = " in x)
        assert json.loads(fields["model"]) == 'x/"m"'
        assert "CHECK FAILED" in json.loads(fields["developer_instructions"])
        _, worker, _, _ = self.blocks(capsys, "qwen")
        _, front, body = worker.split("---\n", 2)
        assert 'model: "x/\\"m\\""' in front and "haiku" not in worker and "CHECK FAILED" in body

    @pytest.mark.parametrize("argv", [["gemini", "--check", "x", "--worker", "m"],
                                      ["codex", "--check", "x"], ["codex", "--worker", "m"]])
    def test_it_says_what_is_missing(self, argv, capsys):
        assert main(["--print-config", *argv]) == 2
        assert "--worker MODEL" in capsys.readouterr().err
