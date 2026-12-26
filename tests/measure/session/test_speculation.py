"""Speculation metrics, pinned on the cases that would quietly invert them.

The two that matter most:

* a `tool_result` arrives as a `user` record, so a naive "did a human speak"
  test fires between every probe and makes steerability meaningless;
* `trace.iter_file` deduplicates by `message.id` because it prices turns, and
  doing that here would erase parallel fan-out -- the thing this report is for.
"""

from __future__ import annotations

import json

import pytest

from adder.measure.session import speculation as spec


def _assistant(turn, tools, *, session="s", sidechain=False):
    """One assistant record whose message fires `tools` in parallel."""
    return {
        "type": "assistant", "sessionId": session, "isSidechain": sidechain,
        "timestamp": f"2026-08-01T10:{turn:02d}:00Z",
        "message": {
            "id": f"m{turn}", "model": "claude-opus-5",
            "usage": {"input_tokens": 2, "cache_read_input_tokens": 20_000,
                      "cache_creation_input_tokens": 0, "output_tokens": 300},
            "content": [
                {"type": "tool_use", "id": f"u{turn}-{i}", "name": name,
                 "input": inp}
                for i, (name, inp) in enumerate(tools)
            ],
        },
    }


def _results(turn, tools, *, session="s", size=400):
    return {
        "type": "user", "sessionId": session,
        "timestamp": f"2026-08-01T10:{turn:02d}:30Z",
        "message": {"content": [
            {"type": "tool_result", "tool_use_id": f"u{turn}-{i}",
             "content": "x" * size}
            for i in range(len(tools))
        ]},
    }


def _human(turn, text="try the parser instead", session="s"):
    return {
        "type": "user", "sessionId": session,
        "timestamp": f"2026-08-01T10:{turn:02d}:45Z",
        "message": {"content": [{"type": "text", "text": text}]},
    }


class TestPhase:
    def test_reads_and_searches_are_exploration(self):
        assert spec.phase_of("Read", "a.py") == spec.EXPLORE
        assert spec.phase_of("Grep", "def foo") == spec.EXPLORE

    def test_edits_are_formulation(self):
        assert spec.phase_of("Edit", "a.py") == spec.FORMULATE
        assert spec.phase_of("Write", "b.py") == spec.FORMULATE

    def test_bash_is_classified_by_what_it_runs(self):
        assert spec.phase_of("Bash", "python3 -m pytest -q") == spec.VALIDATE
        assert spec.phase_of("Bash", "ruff check .") == spec.VALIDATE
        assert spec.phase_of("Bash", "ls -la adder/") == spec.EXPLORE
        assert spec.phase_of("Bash", "git status") == spec.EXPLORE

    @pytest.mark.parametrize(("command", "phase"), [
        ("cd /src/latest-build && grep -rn x .", spec.EXPLORE),
        ("cat tests/test_a.py", spec.EXPLORE),
        ("cd repo && make check", spec.VALIDATE),
        ("npm run test:unit", spec.VALIDATE),
        ("python3 scripts/deploy.py", spec.OTHER),
        ("git commit -m 'test the build'", spec.OTHER),
        ("sed -i s/a/b/ x.py", spec.OTHER),
        ("sed -i.bak s/a/b/ x.py", spec.OTHER),
        ("cat > a.py <<EOF\nx\nEOF", spec.OTHER),
        ("ls 2>/dev/null", spec.EXPLORE),
        ("grep -i foo src/a.py", spec.EXPLORE),
        ("git -C /r status", spec.EXPLORE),
        ("npm install eslint", spec.OTHER),
        ("uv add pytest", spec.OTHER),
        ("uv run pytest", spec.VALIDATE),
        ("python3.11 -m pytest -q", spec.VALIDATE),
        ("timeout 60 pytest", spec.VALIDATE),
        ("uvx ruff check .", spec.VALIDATE),
        ("(cd x && pytest)", spec.VALIDATE),
        ("npm t", spec.VALIDATE),
        ("./gradlew clean test", spec.VALIDATE),
        ("mvn -q verify", spec.VALIDATE),
        ("dotnet test", spec.VALIDATE),
        ("cargo clippy", spec.VALIDATE),
        ("python3 deploy.py --env test", spec.OTHER),
        ("python3 -m pip install pytest", spec.OTHER),
        ("make -C build clean", spec.OTHER),
        ("python3 -c \"print('run test now')\"", spec.OTHER),
        ("cat a > out.py 2>/dev/null", spec.OTHER),
        ("cat a 1>out.py", spec.OTHER),
        ("cat a > /dev/null 2>&1", spec.EXPLORE),
        ("cat a >> /dev/null", spec.EXPLORE),
        ("cat a>b", spec.OTHER),
        ("grep 'a > b' f", spec.EXPLORE),
        ("awk '$3 > 5' f", spec.EXPLORE),
        ("find . -exec grep foo {} +", spec.EXPLORE),
        ("find . -exec rm {} +", spec.OTHER),
        ("sed -Ei s/a/b/ x", spec.OTHER),
        ("sed -n 1,5p x", spec.EXPLORE),
        ("git branch new", spec.OTHER),
        ("git branch -a", spec.EXPLORE),
        ("git branch --merged main", spec.EXPLORE),
        ("git branch --list 'a*'", spec.EXPLORE),
        ("cat file1>out", spec.OTHER),
        ("ls x 2>err", spec.EXPLORE),
        ("yarn jest", spec.VALIDATE),
        ("pnpm exec jest", spec.VALIDATE),
        ("uv run --extra dev pytest", spec.VALIDATE),
        ("coverage run -m pytest", spec.VALIDATE),
        ("coverage run --source x -m pytest", spec.VALIDATE),
        ("git branch -r --sort=-committerdate", spec.EXPLORE),
        ("node --test", spec.VALIDATE),
        ("node app.js --test", spec.OTHER),
        ("timeout -k 5 -s KILL 60 pytest", spec.VALIDATE),
        ("timeout --signal KILL 60 pytest", spec.VALIDATE),
        ("timeout 5 ls", spec.EXPLORE),
        ("uv run cat a.py > b.py", spec.OTHER),
        ("timeout 5", spec.OTHER),
        ("git branch -d --merged", spec.OTHER),
        ("python3 -B -m pytest", spec.VALIDATE),
        ("python -W error -m pytest", spec.VALIDATE),
        ("python deploy.py -m pytest", spec.OTHER),
        ("npm --prefix web test", spec.VALIDATE),
        ("uv run --with x pytest", spec.VALIDATE),
        ("cargo +nightly test", spec.VALIDATE),
        ("python3", spec.OTHER),
        ("timeout 60 .venv/bin/python -m pytest -q | tail -3", spec.VALIDATE),
        ("timeout 60 env X=1 pytest", spec.VALIDATE),
        ("timeout -s KILL 60 pytest", spec.VALIDATE),
        ("python3 tests/test_foo.py", spec.VALIDATE),
        ("python3 latest_foo.py", spec.OTHER),
        (" ".join(map(str, range(1, 2000))), spec.OTHER),
        ("timeout " * 2000, spec.OTHER),
        ("find . -name x -delete", spec.OTHER),
        ("git branch -D old", spec.OTHER),
        ("git", spec.OTHER),
        ("sed --in-place s/a/b/ x", spec.OTHER),
    ])
    def test_a_word_in_a_path_is_not_a_test_run(self, command, phase):
        """`test` anywhere in the text made 67% of one history validation. It was 4%."""
        assert spec.phase_of("Bash", command) == phase

    def test_an_unknown_tool_is_exploration_not_a_crash(self):
        assert spec.phase_of("SomeNewTool", "x") == spec.EXPLORE


class TestTarget:
    def test_a_file_probe_is_identified_by_its_path(self):
        assert spec.target_of("Read", {"file_path": "/a/b.py"}) == "/a/b.py"

    def test_offsets_do_not_make_it_a_different_probe(self):
        a = spec.target_of("Read", {"file_path": "/a/b.py", "offset": 1})
        b = spec.target_of("Read", {"file_path": "/a/b.py", "offset": 900})
        assert a == b

    def test_two_different_commands_are_two_probes(self):
        a = spec.target_of("Bash", {"command": "pytest tests/a.py"})
        b = spec.target_of("Bash", {"command": "pytest tests/b.py"})
        assert a != b

    def test_whitespace_is_normalised(self):
        assert spec.target_of("Bash", {"command": "ls   -la\n"}) == "ls -la"

    def test_a_long_target_is_bounded(self):
        assert len(spec.target_of("Bash", {"command": "x" * 5000})) == 200

    def test_a_probe_with_no_recognisable_target(self):
        assert spec.target_of("Read", {}) == ""
        assert spec.target_of("Read", None) == ""


class TestScan:
    def test_parallel_probes_in_one_message_are_not_collapsed(self, write_jsonl):
        """Dedup by message.id is right for pricing and wrong for fan-out."""
        tools = [("Read", {"file_path": "a.py"}),
                 ("Read", {"file_path": "b.py"}),
                 ("Grep", {"pattern": "def"})]
        root = write_jsonl([_assistant(1, tools), _results(1, tools)])
        sc = spec.scan(root)
        assert sc.n == 3

    def test_result_sizes_are_attached_to_their_probe(self, write_jsonl):
        tools = [("Read", {"file_path": "a.py"})]
        root = write_jsonl([_assistant(1, tools), _results(1, tools, size=4_000)])
        sc = spec.scan(root)
        assert sc.probes[0].result_tokens > 500

    def test_a_probe_with_no_result_still_counts(self, write_jsonl):
        tools = [("Read", {"file_path": "a.py"})]
        root = write_jsonl([_assistant(1, tools)])
        sc = spec.scan(root)
        assert sc.n == 1
        assert sc.probes[0].result_tokens == 0

    def test_tool_results_are_not_mistaken_for_human_turns(self, write_jsonl):
        tools = [("Read", {"file_path": "a.py"})]
        root = write_jsonl([_assistant(i, tools) for i in range(1, 6)] +
                           [_results(i, tools) for i in range(1, 6)])
        sc = spec.scan(root)
        assert sc.steers == {} or sc.steers.get("s", []) == []

    def test_a_real_human_turn_is_a_steer(self, write_jsonl):
        tools = [("Read", {"file_path": "a.py"})]
        root = write_jsonl([_assistant(1, tools), _results(1, tools), _human(2)])
        sc = spec.scan(root)
        assert sc.steers["s"] == [1]

    def test_a_string_message_body_counts_as_human(self, write_jsonl):
        rec = {"type": "user", "sessionId": "s",
               "message": {"content": "do the thing"}}
        root = write_jsonl([_assistant(1, [("Read", {"file_path": "a.py"})]), rec])
        assert spec.scan(root).steers["s"] == [1]

    def test_malformed_lines_are_skipped_not_fatal(self, write_jsonl, tmp_path):
        d = tmp_path / "p"
        d.mkdir()
        (d / "s.jsonl").write_text('not json\n{"type":"assistant"}\n')
        assert spec.scan(d).n == 0

    def test_an_empty_root_scans_to_nothing(self, tmp_path):
        sc = spec.scan(tmp_path)
        assert sc.n == 0 and sc.files == 0


class TestRedundancy:
    def test_a_repeated_probe_is_counted_once_as_a_repeat(self, write_jsonl):
        tools = [("Read", {"file_path": "a.py"})]
        root = write_jsonl([r for i in (1, 2, 3)
                            for r in (_assistant(i, tools), _results(i, tools))])
        rep = spec.redundancy(spec.scan(root))
        assert rep.probes == 3
        assert rep.distinct == 1
        assert rep.repeats == 2
        assert rep.rate == pytest.approx(2 / 3)

    def test_distinct_probes_are_not_repeats(self, write_jsonl):
        recs = []
        for i in (1, 2, 3):
            tools = [("Read", {"file_path": f"{i}.py"})]
            recs += [_assistant(i, tools), _results(i, tools)]
        rep = spec.redundancy(spec.scan(write_jsonl(recs)))
        assert rep.repeats == 0
        assert rep.rate == 0.0

    def test_the_same_file_in_two_sessions_is_not_a_repeat(self, write_jsonl):
        """A second session has its own context and genuinely has to look."""
        tools = [("Read", {"file_path": "a.py"})]
        recs = [_assistant(1, tools, session="s1"), _results(1, tools, session="s1"),
                _assistant(1, tools, session="s2"), _results(1, tools, session="s2")]
        rep = spec.redundancy(spec.scan(write_jsonl(recs)))
        assert rep.repeats == 0

    def test_the_worst_repeats_are_ranked_by_tokens_not_count(self, write_jsonl):
        recs = []
        # Three cheap repeats of a.py, two expensive repeats of big.log.
        for i in (1, 2, 3):
            t = [("Read", {"file_path": "a.py"})]
            recs += [_assistant(i, t), _results(i, t, size=100)]
        for i in (4, 5):
            t = [("Read", {"file_path": "big.log"})]
            recs += [_assistant(i, t), _results(i, t, size=40_000)]
        rep = spec.redundancy(spec.scan(write_jsonl(recs)))
        assert "big.log" in rep.worst[0][0]

    def test_a_different_answer_is_not_a_duplicate(self, write_jsonl):
        """The tests run again after an edit: the same question, and not a waste."""
        t = [("Bash", {"command": "pytest -q"})]
        recs = [r for i, size in ((1, 400), (2, 800), (3, 800))
                for r in (_assistant(i, t), _results(i, t, size=size))]
        rep = spec.redundancy(spec.scan(write_jsonl(recs)))
        assert (rep.repeats, rep.same) == (2, 1)
        assert rep.repeat_tokens == spec.scan(write_jsonl(recs)).probes[2].result_tokens

    def test_edits_and_searches_of_one_file_are_different_questions(self, write_jsonl):
        """Six edits that each said "updated" were priced as six of the same."""
        calls = [("Edit", {"file_path": "a.py", "old_string": f"{i}"}) for i in range(3)]
        calls += [("Grep", {"path": "a.py", "pattern": f"{i}"}) for i in range(3)]
        recs = [r for i, c in enumerate(calls, 1) for r in (_assistant(i, [c]), _results(i, [c]))]
        assert spec.redundancy(spec.scan(write_jsonl(recs))).repeats == 0

    def test_a_command_that_cannot_be_printed_does_not_stop_the_report(
            self, write_jsonl, isolated_home):
        t = [("Bash", {"command": "echo \ud800 \x1b[31mred"})]
        recs = [r for i in (1, 2) for r in (_assistant(i, t), _results(i, t))]
        text = spec.report(write_jsonl(recs))
        assert "red" in text and "\x1b" not in text
        text.encode("utf-8")

    def test_commands_that_only_start_alike_are_two(self, write_jsonl):
        long = "cd /" + "a" * 300 + " && "
        recs = [r for i, end in ((1, "ls"), (2, "pwd")) for r in (
            _assistant(i, [("Bash", {"command": long + end})]), _results(i, [0]))]
        assert spec.redundancy(spec.scan(write_jsonl(recs))).repeats == 0

    def test_probes_with_no_target_are_not_counted_as_repeats(self, write_jsonl):
        tools = [("Read", {})]
        recs = [r for i in (1, 2) for r in (_assistant(i, tools), _results(i, tools))]
        assert spec.redundancy(spec.scan(write_jsonl(recs))).repeats == 0

    def test_an_empty_scan_does_not_divide_by_zero(self):
        rep = spec.redundancy(spec.Scan())
        assert rep.rate == 0.0 and rep.token_rate == 0.0


class TestMix:
    def test_the_mix_sums_to_one(self, write_jsonl):
        recs = []
        for i, t in enumerate([("Read", {"file_path": "a"}),
                               ("Edit", {"file_path": "a"}),
                               ("Bash", {"command": "pytest"})], start=1):
            recs += [_assistant(i, [t]), _results(i, [t])]
        mix = spec.phase_mix(spec.scan(write_jsonl(recs)))
        assert sum(mix.values()) == pytest.approx(1.0)
        assert mix[spec.EXPLORE] == pytest.approx(1 / 3)

    def test_an_empty_scan_has_no_mix(self):
        assert spec.phase_mix(spec.Scan()) == {}

    def test_a_sequential_session_scores_low_interleaving(self, write_jsonl):
        recs = []
        seq = ([("Read", {"file_path": "a"})] * 4 +
               [("Edit", {"file_path": "a"})] * 4)
        for i, t in enumerate(seq, start=1):
            recs += [_assistant(i, [t]), _results(i, [t])]
        assert spec.phase_interleaving(spec.scan(write_jsonl(recs))) < 0.2

    def test_an_interleaved_session_scores_high(self, write_jsonl):
        recs = []
        seq = [("Read", {"file_path": "a"}), ("Edit", {"file_path": "a"})] * 4
        for i, t in enumerate(seq, start=1):
            recs += [_assistant(i, [t]), _results(i, [t])]
        assert spec.phase_interleaving(spec.scan(write_jsonl(recs))) > 0.8


class TestFanOut:
    def test_probes_per_turn_and_the_widest_turn(self, write_jsonl):
        wide = [("Read", {"file_path": f"{i}.py"}) for i in range(6)]
        one = [("Read", {"file_path": "z.py"})]
        recs = [_assistant(1, wide), _results(1, wide),
                _assistant(2, one), _results(2, one)]
        fan = spec.fan_out(spec.scan(write_jsonl(recs)))
        assert fan["max_in_one_turn"] == 6
        assert fan["per_turn_median"] == pytest.approx(3.5)

    def test_subagent_share_is_reported(self, write_jsonl):
        t = [("Read", {"file_path": "a.py"})]
        recs = [_assistant(1, t, sidechain=True), _results(1, t),
                _assistant(2, t), _results(2, t)]
        assert spec.fan_out(spec.scan(write_jsonl(recs)))["sidechain_share"] == 0.5

    def test_fan_out_on_nothing(self):
        fan = spec.fan_out(spec.Scan())
        assert fan["max_in_one_turn"] == 0.0
        assert fan["sessions"] == 0.0


class TestSteerability:
    def test_a_steer_that_collapses_the_search_is_measured(self, write_jsonl):
        recs = []
        turn = 1
        for k in range(2 * spec.MIN_STEERED):
            # A session is one observation, so enough of them, with two steers each.
            s = f"s{k // 2}"
            # Busy before: four probes a turn for three turns, then a steer,
            # then one probe a turn.
            for _ in range(3):
                wide = [("Read", {"file_path": f"{turn}-{k}.py"}) for k in range(4)]
                recs += [_assistant(turn, wide, session=s), _results(turn, wide, session=s)]
                turn += 1
            recs.append(_human(turn, session=s))
            for _ in range(3):
                one = [("Read", {"file_path": f"{turn}.py"})]
                recs += [_assistant(turn, one, session=s), _results(turn, one, session=s)]
                turn += 1
        st = spec.steerability(spec.scan(write_jsonl(recs)))
        assert st.measured
        assert st.before > st.after
        assert st.ci[0] > 0            # the interval excludes "no change"

    def test_too_few_steers_is_reported_as_unmeasured(self, write_jsonl):
        t = [("Read", {"file_path": "a.py"})]
        recs = [_assistant(1, t), _results(1, t), _human(2)]
        assert not spec.steerability(spec.scan(write_jsonl(recs))).measured

    @pytest.mark.parametrize("last", [[], [("Read", {"file_path": "a.py"})]])
    def test_a_prompt_after_the_agent_finished_is_not_a_steer(self, write_jsonl, last):
        """What follows one is always busier, so counting it hid any effect."""
        t = [("Read", {"file_path": "a.py"})]
        recs = [_human(0)] + [_assistant(i, t) for i in (1, 2)] + [_assistant(3, last)]
        recs += [_human(3)] + [_assistant(i, t) for i in range(4, 12)]
        assert spec.steerability(spec.scan(write_jsonl(recs))).n == len(last)

    def test_a_steer_that_does_nothing_measures_nothing(self):
        """The turn before had to be busy and the one after did not, so random calls
        came out as a steer cutting them, with an interval clear of zero."""
        import random

        rnd = random.Random(7)
        sc = spec.Scan()
        for k in range(40):
            s = f"s{k}"
            sc.main_turns[s] = list(range(1, 201))
            busy = [i for i in sc.main_turns[s] if rnd.random() < 0.5]
            sc.probes += [spec.Probe(s, "Read", "a", spec.EXPLORE, i, False) for i in busy]
            sc.steers[s] = [i for i in range(10, 190, 12) if i in busy]
        st = spec.steerability(sc)
        assert st.n > 200 and st.usual > 0.1
        assert st.ci[0] < 0 < st.ci[1]

    def test_a_session_that_speeds_up_is_not_an_effect(self):
        """A steer late in a session was set against its slow start."""
        # One call a turn, then one more each turn from 151 on, steer or no steer.
        sc = spec.Scan(main_turns={"s": list(range(1, 201))}, steers={"s": [180]})
        sc.probes = [spec.Probe("s", "Read", "a", spec.EXPLORE, i, False)
                     for i in range(1, 201) for _ in range(max(1, i - 149))]
        st = spec.steerability(sc)
        assert (st.n, st.usual, st.net) == (1, -3, 0)

    def test_one_session_is_not_enough(self):
        """Its steers share one comparison, so eight of them are not eight findings."""
        sc = spec.Scan(main_turns={"s": list(range(1, 101))}, steers={"s": list(range(10, 90, 10))})
        sc.probes = [spec.Probe("s", "Read", "a", spec.EXPLORE, i, False) for i in range(1, 101)]
        st = spec.steerability(sc)
        assert (st.n, st.sessions, st.measured) == (8, 1, False)

    def test_the_comparison_leaves_out_gaps_beside_a_steer(self):
        """They hold some of its effect, and would hide it."""
        sc = spec.Scan(main_turns={"s": list(range(1, 41))}, steers={"s": [20]})
        sc.probes = [spec.Probe("s", "Read", "a", spec.EXPLORE, i, False)
                     for i in range(1, 41) for _ in range(4 if i <= 20 else 1)]
        st = spec.steerability(sc)
        assert (st.n, st.before, st.after) == (1, 4, 1)
        # The gaps three turns away are clear of it, and the rest are flat.
        assert st.usual == 0

    def test_a_subagents_turns_are_not_the_conversations(self, write_jsonl):
        t = [("Read", {"file_path": "a.py"})]
        recs = [_assistant(i, t, sidechain=i % 2 == 0) for i in range(1, 9)]
        assert spec.scan(write_jsonl(recs)).main_turns["s"] == [1, 3, 5, 7]

    @pytest.mark.parametrize(("origin", "twice", "steers"), [
        ("human", False, 1), ("human", True, 1), ("peer", False, 0), (None, False, 0)])
    def test_a_message_typed_mid_run_is_a_steer(self, write_jsonl, origin, twice, steers):
        rec = {"type": "attachment", "sessionId": "s", "uuid": "q", "entrypoint": "cli",
               "attachment": {"type": "queued_command", "commandMode": "prompt",
                              "prompt": "use the parser", "source_uuid": "u",
                              **({"origin": {"kind": origin}} if origin else {})}}
        # Sent again as a `user` record, it is still one message.
        again = {**_human(1), "uuid": "u"} if twice else {"type": "user"}
        root = write_jsonl([_assistant(1, [("Read", {"file_path": "a.py"})]), rec, again])
        assert len(spec.scan(root).steers["s"]) == steers

    def test_messages_in_one_gap_are_one_steer(self, write_jsonl):
        t = [("Read", {"file_path": "a.py"})]
        recs = [_assistant(i, t) for i in (1, 2, 3)] + [_human(3)] * 5
        recs += [_assistant(i, t) for i in range(4, 12)]
        assert spec.steerability(spec.scan(write_jsonl(recs))).n == 1

    def test_the_words_match_the_interval(self, write_jsonl, monkeypatch, isolated_home):
        """It said the interval spanned zero beside [-0.50, -0.42]."""
        root = write_jsonl([_assistant(1, [("Read", {"file_path": "a.py"})])])
        for ci, said in (((-0.5, -0.4), "more calls after"), ((-0.1, 0.1), "spans zero"),
                         ((0.4, 0.5), "collapses the search")):
            monkeypatch.setattr(spec, "steerability",
                                lambda sc, _ci=ci: spec.Steer(1.0, 1.0, sessions=spec.MIN_STEERED, ci=_ci))
            text = " ".join(spec.report(root).split())
            assert [w for w in ("more calls after", "spans zero", "collapses the search")
                    if w in text] == [said]

    def test_a_scripted_prompt_is_not_a_steer(self, write_jsonl):
        rec = {**_human(2), "entrypoint": "sdk-py"}
        root = write_jsonl([_assistant(1, [("Read", {"file_path": "a.py"})]), rec])
        assert not spec.scan(root).steers

    def test_no_steers_at_all(self):
        st = spec.steerability(spec.Scan())
        assert st.n == 0 and st.reduction == 0.0


class TestReport:
    def test_it_renders_against_a_real_fixture(self, write_jsonl, isolated_home):
        recs = []
        for i in range(1, 8):
            t = [("Read", {"file_path": "a.py"}), ("Bash", {"command": "pytest -q"})]
            recs += [_assistant(i, t), _results(i, t)]
        root = write_jsonl(recs, into=None)
        text = spec.report(root)
        assert "agentic speculation" in text
        assert "redundancy" in text
        assert "OBSERVATIONAL" in text

    def test_an_empty_root_says_so(self, tmp_path):
        assert "No tool calls" in spec.report(tmp_path)

    def test_json_is_finite_and_complete(self, write_jsonl, isolated_home):
        t = [("Read", {"file_path": "a.py"})]
        root = write_jsonl([_assistant(1, t), _results(1, t)])
        payload = spec.to_json(root)
        text = json.dumps(payload)
        assert "NaN" not in text and "Infinity" not in text
        assert payload["steerability"]["observational"] is True
        assert set(payload) >= {"probes", "scale", "heterogeneity", "redundancy"}

    def test_the_cli_runs_and_prints(self, write_jsonl, capsys, isolated_home):
        t = [("Read", {"file_path": "a.py"})]
        root = write_jsonl([_assistant(1, t), _results(1, t)])
        assert spec.main([str(root)]) == 0
        assert capsys.readouterr().out.strip()

    def test_the_cli_json_parses(self, write_jsonl, capsys, isolated_home):
        t = [("Read", {"file_path": "a.py"})]
        root = write_jsonl([_assistant(1, t), _results(1, t)])
        assert spec.main([str(root), "--json"]) == 0
        json.loads(capsys.readouterr().out)


class TestCostAttribution:
    def test_redundancy_cost_is_zero_without_sessions(self):
        assert spec.redundancy_cost(spec.Redundancy(repeat_tokens=100), None) == 0.0

    def test_redundancy_cost_is_bounded_by_the_measured_pool(self, write_jsonl,
                                                             isolated_home):
        from adder.core.trace import load_sessions
        from adder.measure.spend.debt import decompose_read_cost

        recs = []
        for i in range(1, 10):
            t = [("Read", {"file_path": "a.py"})]
            recs += [_assistant(i, t), _results(i, t, size=8_000)]
        root = write_jsonl(recs)
        sessions = load_sessions(root)
        rep = spec.redundancy(spec.scan(root))
        _, _, accumulated = decompose_read_cost(sessions)
        assert 0.0 <= spec.redundancy_cost(rep, sessions) <= accumulated + 1e-9


class TestSubagentProbes:
    def test_a_subagent_repeat_still_counts_as_a_repeat(self, write_jsonl):
        """A subagent shares the session id, so its re-reads are re-reads."""
        tools = [("Read", {"file_path": "a.py"})]
        recs = [_assistant(1, tools), _results(1, tools),
                _assistant(2, tools, sidechain=True), _results(2, tools)]
        rep = spec.redundancy(spec.scan(write_jsonl(recs)))
        assert rep.repeats == 1

    def test_phase_mix_covers_every_probe(self, write_jsonl):
        recs = []
        for i, t in enumerate([("Read", {"file_path": "a"}),
                               ("SomeFutureTool", {"query": "x"})], start=1):
            recs += [_assistant(i, [t]), _results(i, [t])]
        sc = spec.scan(write_jsonl(recs))
        assert sum(1 for p in sc.probes if p.phase in spec.PHASES) == sc.n


class TestATurnIsAMessageNotARecord:
    """The 1.78x inflation, reproduced in the denominator of this report.

    Claude Code writes one record per content block. `scan` counted a turn per
    *record*, so `assistant_turns` came to 50,145 where there were 28,784 real
    turns -- 1.74x, almost exactly the figure `trace.iter_file` exists to undo.
    `fan_out` divides probes by that number, so probes-per-turn read 0.582 when
    it is 1.033.

    The ordinal was per-file too, so two transcripts sharing a session id
    collided in `Counter((session, turn_index))` and `max_in_one_turn` reported
    103 parallel probes that were never in the same turn. It is 12.

    Probes themselves are still never deduplicated -- two tool_use blocks in one
    message are two parallel probes, which is the thing being measured.
    """

    @staticmethod
    def _records():
        """One message, three records, three tool calls -- one turn."""
        def rec(block):
            return {"type": "assistant", "sessionId": "s",
                    "timestamp": "2026-08-10T12:00:00Z",
                    "message": {"id": "msg_1", "content": [block]}}
        return [
            rec({"type": "thinking", "thinking": "..."}),
            rec({"type": "tool_use", "id": "u1", "name": "Read",
                 "input": {"file_path": "a.py"}}),
            rec({"type": "tool_use", "id": "u2", "name": "Read",
                 "input": {"file_path": "b.py"}}),
            rec({"type": "tool_use", "id": "u3", "name": "Grep",
                 "input": {"pattern": "x"}}),
        ]

    def test_one_message_is_one_turn(self, write_jsonl):
        sc = spec.scan(write_jsonl(self._records()))
        assert sum(sc.assistant_turns.values()) == 1

    def test_but_every_probe_is_still_kept(self, write_jsonl):
        sc = spec.scan(write_jsonl(self._records()))
        assert sc.n == 3

    def test_they_share_one_turn_ordinal(self, write_jsonl):
        sc = spec.scan(write_jsonl(self._records()))
        assert len({p.turn_index for p in sc.probes}) == 1

    def test_so_fan_out_sees_them_as_parallel(self, write_jsonl):
        sc = spec.scan(write_jsonl(self._records()))
        assert spec.fan_out(sc)["max_in_one_turn"] == 3.0

    def test_and_probes_per_turn_is_not_diluted(self, write_jsonl):
        sc = spec.scan(write_jsonl(self._records()))
        assert spec.fan_out(sc)["per_turn_median"] == pytest.approx(3.0)

    def test_two_messages_are_two_turns(self, write_jsonl):
        recs = self._records()
        second = [{**r, "message": {**r["message"], "id": "msg_2"}}
                  for r in recs[1:2]]
        sc = spec.scan(write_jsonl(recs + second))
        assert sum(sc.assistant_turns.values()) == 2


class TestAResumedSessionIsNotMoreProbes:
    """A resumed session writes a NEW transcript that restates earlier turns.

    Probes are deliberately not deduplicated by message id -- two content
    blocks in one message are two probes fired in parallel, and collapsing
    them erases the fan-out this report exists to measure. But a *block id* is
    unique per probe, so deduplicating on that keeps the fan-out and drops the
    replay. Without it a resumed session doubled the probe count, the
    probes-per-turn, and the repeat rate.
    """

    def _pair(self, uid, mid="m1"):
        use = {"type": "assistant", "sessionId": "s",
               "timestamp": "2026-08-01T10:00:00Z",
               "message": {"id": mid, "model": "claude-opus-5", "content": [
                   {"type": "tool_use", "id": uid, "name": "Read",
                    "input": {"file_path": "/a.py"}}]}}
        res = {"type": "user", "sessionId": "s",
               "timestamp": "2026-08-01T10:01:00Z",
               "message": {"content": [
                   {"type": "tool_result", "tool_use_id": uid, "content": "x" * 400}]}}
        return [use, res]

    def test_a_replayed_probe_is_counted_once(self, write_jsonl):
        from adder.measure.session.speculation import scan

        rows = self._pair("t1")
        d = write_jsonl(rows, name="a.jsonl")
        write_jsonl(rows, name="b.jsonl", into=d)      # the resumed session
        sc = scan(d)
        assert sc.n == 1
        assert sc.assistant_turns["s"] == 1

    def test_parallel_probes_in_one_message_are_still_two(self, write_jsonl):
        from adder.measure.session.speculation import scan

        rec = {"type": "assistant", "sessionId": "s",
               "timestamp": "2026-08-01T10:00:00Z",
               "message": {"id": "m1", "model": "claude-opus-5", "content": [
                   {"type": "tool_use", "id": "t1", "name": "Read",
                    "input": {"file_path": "/a.py"}},
                   {"type": "tool_use", "id": "t2", "name": "Read",
                    "input": {"file_path": "/b.py"}}]}}
        sc = scan(write_jsonl([rec]))
        assert sc.n == 2 and sc.assistant_turns["s"] == 1

    def test_a_result_in_a_later_file_still_sizes_its_probe(self, write_jsonl):
        from adder.measure.session.speculation import scan

        use, res = self._pair("t1")
        d = write_jsonl([use], name="a.jsonl")
        write_jsonl([res], name="b.jsonl", into=d)
        assert scan(d).result_tokens == 100


def test_messages_nobody_signed_are_counted_as_left_out(write_jsonl, isolated_home):
    def queued(uid, source, **a):
        return {"type": "attachment", "sessionId": "s", "uuid": uid, "entrypoint": "cli",
                "attachment": {"type": "queued_command", "commandMode": "prompt",
                               "prompt": "go on", "source_uuid": source, **a}}

    call = {"type": "assistant", "sessionId": "s", "message": {
        "id": "m", "model": "claude-opus-5", "content": [
            {"type": "tool_use", "id": "t", "name": "Read", "input": {"file_path": "a"}}]}}
    scripted = {"type": "user", "sessionId": "s", "uuid": "u3", "entrypoint": "sdk-py",
                "message": {"content": "go on"}}
    root = write_jsonl([call, queued("a", "u1"), queued("b", "u1"), queued("d", "u3"), scripted,
                        queued("c", "u2", origin={"kind": "human"})])
    assert spec.scan(root).unsaid == 1
    assert "Left out: 1 message sent mid-run" in spec.report(root)
    assert spec.to_json(root)["steerability"]["messages_of_unknown_sender"] == 1
