"""Re-reads: content the context already held, and reads that recur every session.

The two mistakes this file guards are opposites. Counting a *refresh* as waste
tells someone their test runs are the problem; counting only exact-duplicate
calls misses the case where the same file is read at two offsets. Both are
wrong in a way that survives a smoke test, so the classification is asserted
directly rather than through a dollar figure.
"""

from __future__ import annotations

import json
from os.path import normpath

import pytest

from adder.measure.window import reread


def records(pairs, sid="s", model="claude-opus-5", cwd=None):
    """`pairs` is [(tool, input, result_text), ...] — one tool call per turn."""
    out = []
    for i, (tool, inp, result) in enumerate(pairs):
        out.append({
            "type": "assistant", "sessionId": sid, "cwd": cwd,
            "timestamp": f"2026-08-01T10:{i:02d}:00Z",
            "message": {"id": f"m-{sid}-{i}", "model": model,
                        "usage": {"input_tokens": 1,
                                  "cache_read_input_tokens": 20_000 + 500 * i,
                                  "cache_creation_input_tokens": 0,
                                  "output_tokens": 200},
                        "content": [{"type": "tool_use", "id": f"u-{sid}-{i}",
                                     "name": tool, "input": inp}]}})
        out.append({
            "type": "user", "sessionId": sid,
            "timestamp": f"2026-08-01T10:{i:02d}:30Z",
            "message": {"content": [{"type": "tool_result",
                                     "tool_use_id": f"u-{sid}-{i}",
                                     "content": result}]}})
    return out


@pytest.fixture
def root(tmp_path):
    d = tmp_path / "projects" / "proj"
    d.mkdir(parents=True)
    return d.parent


def write(root, pairs, sid="s", cwd=None):
    (root / "proj" / f"{sid}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records(pairs, sid=sid, cwd=cwd)))
    return root


BIG = "x" * 8_000          # ~2,000 tokens
OTHER = "y" * 8_000
# A file, and what a slice and a grep of it really return.
FILE = "\n".join(f"line {i} of the file, long enough to tell" for i in range(200))
SLICE = "\n".join(FILE.split("\n")[:50])
GREP = "\n".join(f"{i}:{line}" for i, line in enumerate(FILE.split("\n"), 1) if "1" in line[:8])


class TestIdentity:
    def test_read_is_keyed_by_path(self):
        assert reread.identity("Read", {"file_path": "/a.py"}) == "Read:/a.py"

    def test_read_offsets_share_one_identity(self):
        a = reread.identity("Read", {"file_path": "/a.py", "offset": 1})
        b = reread.identity("Read", {"file_path": "/a.py", "offset": 500})
        assert a == b

    def test_bash_whitespace_is_normalised(self):
        a = reread.identity("Bash", {"command": "cat  a.py"})
        b = reread.identity("Bash", {"command": "cat a.py\n"})
        assert a == b

    def test_grep_keys_on_pattern_and_path(self):
        assert reread.identity("Grep", {"pattern": "x", "path": "/p"}) == "Grep:x|/p"

    def test_unknown_tools_are_hashed_never_quoted(self):
        # The input of a tool this module has no shape for can be prose written
        # for a human. Identities are printed and injected into contexts, so an
        # unknown tool is identified by a hash of its input and never by it.
        ident = reread.identity("Weird", {"question": "what should we do next?"})
        assert ident.startswith("Weird#")
        assert "what should we do" not in ident

    def test_the_same_unknown_call_hashes_the_same_way(self):
        a = reread.identity("Weird", {"a": 1})
        b = reread.identity("Weird", {"a": 1})
        assert a == b != reread.identity("Weird", {"a": 2})

    def test_non_dict_input_is_survivable(self):
        assert reread.identity("Read", None) == "Read"


class TestVolatile:
    @pytest.mark.parametrize("cmd", ["git status", "pytest -q", "ls -la"])
    def test_state_reporting_commands_are_volatile(self, cmd):
        assert reread.is_volatile(f"Bash:{cmd}")

    def test_a_file_read_is_never_volatile(self):
        assert not reread.is_volatile("Read:/a.py")

    def test_cat_is_not_volatile(self):
        assert not reread.is_volatile("Bash:cat a.py")


class TestDigest:
    def test_whitespace_does_not_change_the_answer(self):
        assert reread.digest("a  b\n") == reread.digest("a b")

    def test_different_content_differs(self):
        assert reread.digest("a") != reread.digest("b")

    def test_no_content_is_retained(self):
        d = reread.digest("secret token value")
        assert "secret" not in d and len(d) == 16


class TestShorten:
    def test_keeps_the_filename_end(self):
        out = reread.shorten("Read:/very/long/path/that/goes/on/and/on/thing.py", 30)
        assert out.endswith("thing.py")
        assert len(out) <= 30

    def test_short_identities_are_untouched(self):
        assert reread.shorten("Read:/a.py") == "Read:/a.py"


class TestClassification:
    def test_identical_result_is_redundant(self, root):
        write(root, [("Read", {"file_path": "/a.py"}, BIG)] * 2)
        rep = reread.scan(root)
        r = rep.repeats[("s", "Read:/a.py")]
        assert r.calls == 2
        assert len(r.redundant) == 1
        assert r.refreshes == []

    def test_changed_result_is_a_refresh_not_waste(self, root):
        write(root, [("Read", {"file_path": "/a.py"}, BIG),
                     ("Read", {"file_path": "/a.py"}, OTHER)])
        rep = reread.scan(root)
        r = rep.repeats[("s", "Read:/a.py")]
        assert r.redundant == []
        assert len(r.refreshes) == 1
        assert r.superseded_tokens > 0

    def test_a_third_identical_copy_counts_twice(self, root):
        write(root, [("Read", {"file_path": "/a.py"}, BIG)] * 3)
        r = reread.scan(root).repeats[("s", "Read:/a.py")]
        assert len(r.redundant) == 2

    def test_returning_to_an_earlier_version_is_still_redundant(self, root):
        write(root, [("Read", {"file_path": "/a.py"}, BIG),
                     ("Read", {"file_path": "/a.py"}, OTHER),
                     ("Read", {"file_path": "/a.py"}, BIG)])
        r = reread.scan(root).repeats[("s", "Read:/a.py")]
        assert len(r.redundant) == 1
        assert len(r.refreshes) == 1

    def test_one_call_is_not_a_repeat(self, root):
        write(root, [("Read", {"file_path": "/a.py"}, BIG)])
        assert reread.scan(root).with_repeats() == []

    def test_small_results_are_filtered_out(self, root):
        write(root, [("Read", {"file_path": "/a.py"}, "tiny")] * 2)
        assert reread.scan(root).with_repeats(min_tokens=400) == []

    def test_volatile_commands_are_excluded_by_default(self, root):
        write(root, [("Bash", {"command": "git status"}, BIG)] * 2)
        rep = reread.scan(root)
        assert rep.with_repeats() == []
        assert rep.with_repeats(include_volatile=True)

    def test_a_replayed_transcript_does_not_double_count(self, root, tmp_path):
        pairs = [("Read", {"file_path": "/a.py"}, BIG)] * 2
        write(root, pairs)
        (root / "proj" / "copy.jsonl").write_text(
            (root / "proj" / "s.jsonl").read_text())
        r = reread.scan(root).repeats[("s", "Read:/a.py")]
        assert r.calls == 2


class TestRecurring:
    def test_the_same_read_in_two_sessions(self, root):
        write(root, [("Bash", {"command": "cat a.py"}, BIG)], sid="s1")
        write(root, [("Bash", {"command": "cat a.py"}, BIG)], sid="s2")
        rc = reread.scan(root).recurring["Bash:cat a.py"]
        assert rc.n_sessions == 2
        assert rc.stable

    def test_a_changing_answer_is_not_stable(self, root):
        write(root, [("Bash", {"command": "cat a.py"}, BIG)], sid="s1")
        write(root, [("Bash", {"command": "cat a.py"}, OTHER)], sid="s2")
        assert not reread.scan(root).recurring["Bash:cat a.py"].stable

    def test_within_session_repeats_count_the_session_once(self, root):
        write(root, [("Read", {"file_path": "/a.py"}, BIG)] * 4, sid="s1")
        rc = reread.scan(root).recurring["Read:/a.py"]
        assert rc.n_sessions == 1

    def test_threshold_controls_candidacy(self, root):
        for sid in ("s1", "s2"):
            write(root, [("Bash", {"command": "cat a.py"}, BIG)], sid=sid)
        rep = reread.scan(root)
        assert rep.memory_candidates(min_sessions=2)
        assert not rep.memory_candidates(min_sessions=3)

    def test_unstable_candidates_are_excluded_unless_asked_for(self, root):
        write(root, [("Bash", {"command": "cat a.py"}, BIG)], sid="s1")
        write(root, [("Bash", {"command": "cat a.py"}, OTHER)], sid="s2")
        rep = reread.scan(root)
        assert not rep.memory_candidates(min_sessions=2)
        assert rep.memory_candidates(min_sessions=2, stable_only=False)


class TestPricing:
    def test_an_early_duplicate_costs_more_than_a_late_one(self, root, make_sessions):
        write(root, [("Read", {"file_path": "/a.py"}, BIG)] * 2)
        rep = reread.scan(root)
        r = rep.repeats[("s", "Read:/a.py")]
        carry = reread._carry({})
        early = reread.price_repeat(r, {"s": ("claude-opus-5", 400)}, carry)
        late = reread.price_repeat(r, {"s": ("claude-opus-5", 3)}, carry)
        assert early > late > 0

    def test_note_budget_is_nonnegative(self, root, make_sessions):
        for sid in ("s1", "s2"):
            write(root, [("Bash", {"command": "cat a.py"}, BIG)], sid=sid)
        rep = reread.scan(root)
        sessions = make_sessions(3, 40)
        rc = rep.memory_candidates(min_sessions=2)[0]
        shape = reread._session_shape(sessions)
        budget = reread.breakeven_note_tokens(rc, shape, reread._carry(sessions),
                                              sessions)
        assert budget >= 0

    def test_more_sessions_paying_to_relearn_buys_a_bigger_note(self, make_sessions):
        sessions = make_sessions(4, 60)
        shape = reread._session_shape(sessions)
        carry = reread._carry(sessions)
        small = reread.Recurring("Read:/a.py", "Read", sessions={"s0"}, tokens=2_000)
        large = reread.Recurring("Read:/a.py", "Read",
                                 sessions=set(sessions), tokens=8_000)
        assert (reread.breakeven_note_tokens(large, shape, carry, sessions)
                > reread.breakeven_note_tokens(small, shape, carry, sessions))


class TestOutput:
    def test_report_names_the_recoverable_kind_only(self, root, make_sessions):
        write(root, [("Read", {"file_path": "/a.py"}, BIG)] * 2)
        text = reread.report(reread.scan(root), make_sessions(2, 30))
        assert "Re-read" in text
        assert "Read:/a.py" in text

    def test_report_is_calm_when_there_is_nothing(self, root, make_sessions):
        write(root, [("Read", {"file_path": "/a.py"}, BIG)])
        assert "No content was admitted twice" in reread.report(
            reread.scan(root), make_sessions(2, 30))

    def test_json_is_one_document(self, root, capsys):
        write(root, [("Read", {"file_path": "/a.py"}, BIG)] * 2)
        assert reread.main([str(root), "--json"]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["admissions"] == 2
        assert doc["repeats"][0]["duplicate_calls"] == 1

    def test_text_run_is_clean(self, root, capsys):
        write(root, [("Read", {"file_path": "/a.py"}, BIG)] * 2)
        assert reread.main([str(root)]) == 0
        assert "tool results" in capsys.readouterr().out


class TestReadOnly:
    def test_the_transcript_tree_is_untouched(self, root):
        write(root, [("Read", {"file_path": "/a.py"}, BIG)] * 2)
        before = {p: p.stat().st_mtime_ns for p in root.rglob("*")}
        reread.scan(root)
        assert {p: p.stat().st_mtime_ns for p in root.rglob("*")} == before


class TestTheSameFileReadAnotherWay:
    """The blind spot a harness decides the size of.

    Under `bypassPermissions` the guidance routes file access to the shell, so
    one file arrives as `cat f`, then `sed -n` of it, then `grep` of it: three
    identities, three different results, and the identity view above correctly
    reports that nothing was admitted twice. It is the right answer to the
    wrong question, and it prints as $0.00.
    """

    def test_three_ways_of_reading_one_file_are_one_file(self, root):
        write(root, [
            ("Bash", {"command": "cat /a.py"}, FILE),
            ("Bash", {"command": "sed -n '1,50p' /a.py"}, SLICE),
            ("Bash", {"command": "grep -n x /a.py"}, GREP),
        ])
        rep = reread.scan(root)
        # Nothing repeats as an *identity* -- three distinct commands, three
        # distinct results.
        assert not rep.with_repeats(min_tokens=1)
        p = rep.paths[("s", normpath("/a.py"))]
        assert p.calls == 3
        assert len(p.unchanged) == 2

    def test_a_read_and_a_cat_are_the_same_file(self, root):
        write(root, [
            ("Read", {"file_path": "/a.py"}, BIG),
            ("Bash", {"command": "cat /a.py"}, BIG),
        ])
        p = reread.scan(root).paths[("s", normpath("/a.py"))]
        assert p.calls == 2 and p.tools == ["Bash", "Read"]

    def test_a_relative_path_resolves_against_the_session_cwd(self, root):
        write(root, [
            ("Bash", {"command": "cat a.py"}, BIG),
            ("Bash", {"command": "head -20 a.py"}, OTHER),
        ], cwd="/repo")
        assert reread.scan(root).paths[("s", normpath("/repo/a.py"))].calls == 2

    def test_a_relative_path_with_no_cwd_is_not_guessed(self, root):
        write(root, [("Bash", {"command": "cat a.py"}, BIG)] * 2)
        assert reread.scan(root).paths == {}

    def test_a_command_reading_two_files_is_attributed_to_neither(self, root):
        # One result, two paths. Splitting its tokens or counting them twice
        # would both be inventions.
        write(root, [("Bash", {"command": "grep -n x /a.py /b.py"}, BIG)] * 2)
        assert reread.scan(root).paths == {}

    def test_a_read_after_an_edit_is_correct_not_waste(self, root):
        write(root, [
            ("Bash", {"command": "cat /a.py"}, BIG),
            ("Edit", {"file_path": "/a.py"}, "ok"),
            ("Bash", {"command": "cat /a.py"}, OTHER),
        ])
        p = reread.scan(root).paths[("s", normpath("/a.py"))]
        assert len(p.repeats) == 1
        assert p.unchanged == []

    def test_only_the_read_after_the_edit_is_excused(self, root):
        write(root, [
            ("Bash", {"command": "cat /a.py"}, BIG),
            ("Bash", {"command": "cat /a.py"}, BIG),
            ("Edit", {"file_path": "/a.py"}, "ok"),
            ("Bash", {"command": "cat /a.py"}, OTHER),
        ])
        p = reread.scan(root).paths[("s", normpath("/a.py"))]
        assert len(p.repeats) == 2 and len(p.unchanged) == 1

    def test_an_edit_to_another_file_excuses_nothing(self, root):
        write(root, [
            ("Bash", {"command": "cat /a.py"}, BIG),
            ("Edit", {"file_path": "/b.py"}, "ok"),
            ("Bash", {"command": "cat /a.py"}, BIG),
        ])
        assert len(reread.scan(root).paths[("s", normpath("/a.py"))].unchanged) == 1

    def test_two_sessions_reading_one_file_are_not_a_re_read(self, root):
        write(root, [("Bash", {"command": "cat /a.py"}, BIG)], sid="s")
        write(root, [("Bash", {"command": "cat /a.py"}, BIG)], sid="t")
        rep = reread.scan(root)
        assert rep.paths[("s", normpath("/a.py"))].calls == 1
        assert rep.paths[("t", normpath("/a.py"))].calls == 1


class TestCountedOnce:
    def test_a_verbatim_repeat_is_priced_once_not_twice(self, root, make_sessions):
        # `cat /a.py` twice is a redundant *identity* and a re-read of a path
        # already held. Both views see it; the total must not.
        write(root, [("Bash", {"command": "cat /a.py"}, BIG)] * 2)
        rep = reread.scan(root)
        carry, shape = reread._carry(make_sessions()), reread._session_shape(make_sessions())
        identities = sum(reread.price_repeat(r, shape, carry)
                         for r in rep.with_repeats(min_tokens=1))
        files = sum(reread.price_path(p, shape, carry)
                    for p in rep.with_path_repeats(min_tokens=1))
        total, n = reread.recoverable(rep, shape, carry, min_tokens=1)
        assert identities > 0 and files > 0
        assert n == 1
        assert total == pytest.approx(identities)
        assert total < identities + files

    def test_a_re_read_the_identity_view_misses_is_still_counted(self, root, make_sessions):
        write(root, [
            ("Bash", {"command": "cat /a.py"}, FILE),
            ("Bash", {"command": "sed -n '1,50p' /a.py"}, SLICE),
        ])
        rep = reread.scan(root)
        carry, shape = reread._carry(make_sessions()), reread._session_shape(make_sessions())
        total, n = reread.recoverable(rep, shape, carry, min_tokens=1)
        assert n == 1 and total > 0

    def test_two_results_on_one_line_are_two_admissions(self, root):
        # `seq` is what makes the union exact. Bumping it per record rather
        # than per event would collapse these into one.
        recs = [{
            "type": "assistant", "sessionId": "s", "cwd": None,
            "timestamp": "2026-08-01T10:00:00Z",
            "message": {"id": "m-0", "model": "claude-opus-5",
                        "usage": {"input_tokens": 1, "cache_read_input_tokens": 1,
                                  "cache_creation_input_tokens": 0, "output_tokens": 1},
                        "content": [
                            {"type": "tool_use", "id": "u-0", "name": "Bash",
                             "input": {"command": "cat /a.py"}},
                            {"type": "tool_use", "id": "u-1", "name": "Bash",
                             "input": {"command": "cat /b.py"}}]}},
            {"type": "user", "sessionId": "s", "cwd": None,
             "timestamp": "2026-08-01T10:00:30Z",
             "message": {"content": [
                 {"type": "tool_result", "tool_use_id": "u-0", "content": BIG},
                 {"type": "tool_result", "tool_use_id": "u-1", "content": BIG}]}}]
        (root / "proj" / "s.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
        rep = reread.scan(root)
        seqs = {a.seq for g in rep.paths.values() for a in g.admissions}
        assert len(seqs) == 2


class TestSayingItCannotSee:
    def test_a_shell_corpus_it_cannot_parse_is_not_reported_as_zero(self, root, make_sessions):
        # Every one of these reads through a shape the parser cannot name. The
        # honest output is "not observed", and the old one was "$0.00".
        write(root, [("Bash", {"command": f"python3 dump.py {i}"}, BIG)
                     for i in range(60)])
        rep = reread.scan(root)
        assert rep.unpriced_shell()
        text = reread.report(rep, make_sessions())
        assert "not" in text and "$0.00" not in text
        assert "Nothing to recover here" not in text

    def test_a_quiet_corpus_still_says_nothing_to_recover(self, root, make_sessions):
        write(root, [("Read", {"file_path": f"/{i}.py"}, BIG) for i in range(4)])
        rep = reread.scan(root)
        assert not rep.unpriced_shell()
        assert "Nothing to recover here" in reread.report(rep, make_sessions())

    def test_a_file_re_read_is_named_even_with_no_repeated_identity(self, root, make_sessions):
        write(root, [
            ("Bash", {"command": "cat /pyproject.toml"}, FILE),
            ("Bash", {"command": "sed -n '1,50p' /pyproject.toml"}, SLICE),
        ])
        text = reread.report(reread.scan(root), make_sessions(), min_tokens=1)
        assert "Read again" in text
        assert "pyproject.toml" in text

    def test_json_carries_the_file_view_and_the_flag(self, root, capsys):
        write(root, [
            ("Bash", {"command": "cat /a.py"}, FILE),
            ("Bash", {"command": "sed -n '1,50p' /a.py"}, SLICE),
        ])
        assert reread.main([str(root), "--json", "--min-tokens", "1"]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["shell_reads_unobservable"] is False
        assert doc["shell_results_naming_a_file"] == 2
        assert doc["files_read_again"][0]["path"] == normpath("/a.py")
        assert doc["recoverable"] > 0


class TestHandingTheSetToAReplay:
    """`recoverable` answers what they cost. A replay needs which turns.

    Both read the same union, so a number in `savings` and a rung in `bench`
    cannot drift apart by counting different sets.
    """

    def test_a_turn_carries_the_tokens_of_the_result_that_landed_in_it(self, root):
        write(root, [("Bash", {"command": "cat /a.py"}, BIG)] * 3)
        by_turn = reread.avoidable_by_turn(reread.scan(root), min_tokens=1)
        # Message 0 issued the first call, so the first *avoidable* copy is the
        # one answering message 1. An off-by-one here carries a token for one turn
        # more or less than it was carried for.
        assert set(by_turn) == {("s", "m-s-1"), ("s", "m-s-2")}
        assert all(v > 0 for v in by_turn.values())

    def test_it_is_the_same_set_recoverable_prices(self, root, make_sessions):
        write(root, [
            ("Bash", {"command": "cat /a.py"}, FILE),
            ("Bash", {"command": "sed -n '1,50p' /a.py"}, SLICE),
            ("Bash", {"command": "cat /b.py"}, BIG),
        ])
        rep = reread.scan(root)
        carry = reread._carry(make_sessions())
        shape = reread._session_shape(make_sessions())
        _, n = reread.recoverable(rep, shape, carry, min_tokens=1)
        assert n == 1
        assert n == len(reread.avoidable_admissions(rep, min_tokens=1))
        assert n == sum(1 for _ in reread.avoidable_by_turn(rep, min_tokens=1))

    def test_nothing_avoidable_is_an_empty_map(self, root):
        write(root, [("Bash", {"command": f"cat /{i}.py"}, BIG) for i in range(3)])
        assert reread.avoidable_by_turn(reread.scan(root), min_tokens=1) == {}


class TestHeldInThisContext:
    """$8,998 was reported where a count by line finds hundreds."""

    @staticmethod
    def _lines(a, b):
        return "\n".join(FILE.split("\n")[a:b])

    def test_the_next_slice_of_a_file_is_not_a_repeat(self, root):
        write(root, [("Read", {"file_path": "/a.py", "offset": i}, self._lines(i, i + 50))
                     for i in (0, 50, 100, 150)])
        rep = reread.scan(root)
        assert len(rep.paths[("s", normpath("/a.py"))].repeats) == 3
        assert not reread.avoidable_admissions(rep, min_tokens=1)

    def test_only_the_overlap_of_two_slices_counts(self, root):
        write(root, [("Read", {"file_path": "/a.py"}, self._lines(0, 100)),
                     ("Read", {"file_path": "/a.py", "offset": 50}, self._lines(50, 150))])
        rep = reread.scan(root)
        (a,) = reread.avoidable_admissions(rep, min_tokens=1)
        whole = rep.paths[("s", normpath("/a.py"))].admissions[1].tokens
        assert a.tokens == pytest.approx(whole / 2, rel=0.05)
        # A refusal would have cost the new half, so the guard's row has none of it.
        assert reread.avoidable_by_turn(rep, min_tokens=1) == {}

    def test_line_numbers_do_not_hide_a_repeat(self, root):
        numbered = "\n".join(f"{i}\t{x}" for i, x in enumerate(FILE.split("\n"), 1))
        write(root, [("Read", {"file_path": "/a.py"}, numbered),
                     ("Bash", {"command": "cat /a.py"}, FILE)])
        p = reread.scan(root).paths[("s", normpath("/a.py"))]
        assert p.unchanged_tokens == p.admissions[1].tokens

    def test_a_few_common_lines_are_not_a_slice(self, root):
        common = "import os, sys, json\nfrom pathlib import Path"
        write(root, [("Read", {"file_path": "/a.py"}, common + "\n" + self._lines(0, 50)),
                     ("Read", {"file_path": "/a.py"}, common + "\n" + self._lines(50, 100))])
        assert reread.scan(root).paths[("s", normpath("/a.py"))].unchanged == []

    def test_a_subagent_does_not_hold_what_its_parent_read(self, root):
        write(root, [("Read", {"file_path": "/a.py"}, FILE)])
        sub = [{**r, "agentId": "a1", "isSidechain": True}
               for r in records([("Read", {"file_path": "/a.py"}, FILE)] * 2, sid="sub")]
        for r in sub:
            r["sessionId"] = "s"
        d = root / "proj" / "s" / "subagents"
        d.mkdir(parents=True)
        (d / "agent-a1.jsonl").write_text("\n".join(json.dumps(r) for r in sub))
        rep = reread.scan(root)
        # Its own second read is a repeat. Its first is not.
        assert reread.avoidable_by_turn(rep, min_tokens=1).keys() == {("s:a1", "m-sub-1")}

    def test_a_compaction_drops_what_was_held(self, root):
        recs = records([("Read", {"file_path": "/a.py"}, FILE)] * 3)
        recs.insert(2, {"type": "system", "subtype": "compact_boundary", "sessionId": "s"})
        (root / "proj" / "s.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
        rep = reread.scan(root)
        assert [a.turn for a in reread.avoidable_admissions(rep, min_tokens=1)] == [3]
        assert rep.paths[("s", normpath("/a.py"))].unchanged_tokens < rep.total_tokens / 2

    def test_a_copy_is_carried_only_for_its_own_contexts_turns(self, root, make_turn):
        from dataclasses import replace

        from adder.core.trace import Session

        main = [make_turn(session="s") for _ in range(10)]
        side = [replace(make_turn(session="s", sidechain=True), agent_id="a1")
                for _ in range(500)]
        shape = reread._session_shape({"s": Session("s", "proj", main + side)})
        assert (shape["s"][1], shape["s:a1"][1]) == (10, 500)

    @staticmethod
    def _put(root, name, recs, **extra):
        p = root / "proj" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps({**r, "sessionId": "s", **extra}) for r in recs))

    READ = ("Read", {"file_path": "/a.py"}, FILE)

    def test_two_unnamed_subagents_are_two_contexts(self, root):
        side = {"isSidechain": True}
        one, two = records([self.READ], sid="x"), records([self.READ] * 2, sid="y")
        main = records([("Bash", {"command": "true"}, "ok")], sid="z")
        self._put(root, "s.jsonl", [{**r, **side} for r in one] + main
                  + [{**r, **side} for r in two])
        found = reread.avoidable_admissions(reread.scan(root), min_tokens=1)
        assert [a.call for a in found] == ["m-y-1"]

    def test_a_copied_compaction_record_is_one_compaction(self, root):
        cut = {"type": "system", "subtype": "compact_boundary", "uuid": "b1"}
        recs = records([self.READ] * 2)
        self._put(root, "s.jsonl", [cut, *recs[:2], cut, *recs[2:]])
        assert len(reread.avoidable_admissions(reread.scan(root), min_tokens=1)) == 1

    def test_a_number_that_is_content_is_kept(self, root):
        log = "\n".join(f"2026-12-{i % 28 + 1:02d} something happened" for i in range(60))
        numbered = "\n".join(f"{i}→{x}" for i, x in enumerate(log.split("\n"), 1))
        write(root, [("Bash", {"command": "cat /a.log"}, log),
                     ("Read", {"file_path": "/a.log"}, numbered)])
        p = reread.scan(root).paths[("s", normpath("/a.log"))]
        assert p.unchanged_tokens == p.admissions[1].tokens

    EDIT = ("Edit", {"file_path": "/a.py"}, "ok")

    def _avoidable(self, root):
        return [a.call for a in reread.avoidable_admissions(reread.scan(root), min_tokens=1)]

    @pytest.mark.parametrize("between", [
        ("Bash", {"command": "grep -n foo /a.py"}, FILE.split("\n")[7]),
        ("Read", {"file_path": "/a.py", "offset": 90}, "\n".join(FILE.split("\n")[90:120])),
    ])
    def test_an_edit_excuses_the_re_read_after_a_small_read(self, root, between):
        """It excused only the next read, whatever that was."""
        write(root, [self.READ, self.EDIT, between, self.READ])
        p = reread.scan(root).paths[("s", normpath("/a.py"))]
        assert p.unchanged_tokens <= p.admissions[1].tokens + 1
        assert reread.avoidable_by_turn(reread.scan(root), min_tokens=1) == {}

    @pytest.mark.parametrize("call", [
        ("Bash", {"command": "cd / && cat a.py"}), ("Bash", {"command": "cat /a.py /b.py"}),
        ("Grep", {"pattern": "line", "path": "/a.py"})])
    def test_an_edit_excuses_a_call_whose_file_is_not_known(self, root, call):
        write(root, [(*call, FILE), self.EDIT, (*call, FILE)])
        assert self._avoidable(root) == []
        write(root, [(*call, FILE), (*call, FILE)])
        assert self._avoidable(root) == ["m-s-1"]

    @pytest.mark.parametrize("call", [READ, ("Grep", {"pattern": "line"}, FILE)])
    def test_a_copied_answer_is_still_held(self, root, call):
        """A fork's file repeats its parent's call. Either can then ask again."""
        recs = records([call] * 2)
        again = records([call], sid="f")
        self._put(root, "s.jsonl", recs)
        self._put(root, "s/subagents/agent-f1.jsonl", [*recs[:2], *again],
                  agentId="f1", isSidechain=True)
        assert sorted(self._avoidable(root)) == ["m-f-0", "m-s-1"]

    @pytest.mark.parametrize(("call", "then"), [
        (READ, ("Bash", {"command": "sed -n '1,50p' /a.py"}, SLICE)),
        (("Grep", {"pattern": "line"}, FILE), ("Grep", {"pattern": "line"}, FILE))])
    def test_one_call_can_repeat_what_another_sessions_file_brought(self, root, call, then):
        """A resumed session with an id of its own holds what its file repeats."""
        write(root, [call])
        (root / "proj" / "t.jsonl").write_text("\n".join(
            json.dumps({**r, "sessionId": "t"})
            for r in [*records([call]), *records([then], sid="t")]))
        assert self._avoidable(root) == ["m-t-0"]

    def test_a_forks_own_turns_are_what_its_repeat_is_carried_for(self, root):
        """Its copies of the parent's turns put the read past the fork's end."""
        old = records([("Bash", {"command": "true"}, "ok")] * 30)
        self._put(root, "s.jsonl", old)
        self._put(root, "s/subagents/agent-f1.jsonl",
                  [*old, *records([self.READ] * 2, sid="f")], agentId="f1", isSidechain=True)
        (a,) = reread.avoidable_admissions(reread.scan(root), min_tokens=1)
        assert (a.call, a.turn) == ("m-f-1", 2)

    def test_an_edit_copied_into_another_session_counts_there(self, root):
        recs = records([self.READ, self.EDIT])
        write(root, [self.READ, self.EDIT])
        more = records([self.READ] * 2, sid="t")
        (root / "proj" / "t.jsonl").write_text("\n".join(
            json.dumps({**r, "sessionId": "t"}).replace("T10:", "T11:" if r in more else "T10:")
            for r in [*recs, *more]))
        assert self._avoidable(root) == ["m-t-1"]

    def test_a_read_after_the_excused_one_is_still_a_repeat(self, root):
        write(root, [self.READ, self.EDIT, self.READ, self.READ])
        assert self._avoidable(root) == ["m-s-3"]

    def test_an_edit_excuses_a_read_that_came_back_the_same(self, root):
        # `Repeat` compares whole results and knew nothing of edits.
        write(root, [self.READ, self.EDIT, self.READ])
        assert self._avoidable(root) == []

    def test_an_edit_that_failed_excuses_nothing(self, root):
        recs = records([self.READ, self.EDIT, self.READ])
        recs[3]["message"]["content"][0]["is_error"] = True
        self._put(root, "s.jsonl", recs)
        assert self._avoidable(root) == ["m-s-2"]

    def test_an_edit_counts_from_when_it_happened(self, root):
        """A read and an edit in one message: the read's answer is from before."""
        recs = records([self.READ, self.EDIT, self.READ])
        ask, answer = recs[0], recs[1]
        ask["message"]["content"] += recs[2]["message"]["content"]
        answer["message"]["content"] += recs[3]["message"]["content"]
        self._put(root, "s.jsonl", [ask, answer, *recs[4:]])
        assert self._avoidable(root) == []

    def test_two_confirmed_edits_are_not_repeats_in_any_total(self, root):
        write(root, [("Edit", {"file_path": "/a.py"}, FILE)] * 3)
        rep = reread.scan(root)
        assert rep.redundant_tokens == 0
        assert not any(r.superseded_tokens for r in rep.repeats.values())

    def test_a_line_of_digits_does_not_end_the_report(self, root):
        write(root, [("Read", {"file_path": "/a.py"}, "9" * 5000 + ":\n" + FILE)] * 2)
        assert self._avoidable(root) == ["m-s-1"]

    def test_a_record_that_is_a_list_is_skipped(self, root):
        write(root, [self.READ] * 2)
        with (root / "proj" / "s.jsonl").open("a") as fh:
            fh.write('\n["assistant", "tool_result"]\n')
        assert self._avoidable(root) == ["m-s-1"]

    def test_unnamed_subagents_side_by_side_are_two_contexts(self, root):
        runs = []
        for sid in ("x", "y"):
            recs = records([self.READ], sid=sid)
            for i, r in enumerate(recs):
                r |= {"isSidechain": True, "uuid": f"{sid}{i}",
                      "parentUuid": f"{sid}{i - 1}" if i else None}
            runs.append(recs)
        one, two = runs
        self._put(root, "s.jsonl", [one[0], two[0], one[1], two[1]])
        assert self._avoidable(root) == []

    def test_a_fork_does_not_take_its_parents_history(self, root):
        """Its file repeats the parent's records, and is read first."""
        cut = {"type": "system", "subtype": "compact_boundary", "uuid": "b1"}
        recs = records([self.READ] * 3)
        self._put(root, "s.jsonl", [*recs[:4], cut, *recs[4:]])
        self._put(root, "s/subagents/agent-f1.jsonl", [*recs[:2], cut],
                  agentId="f1", isSidechain=True)
        rep = reread.scan(root)
        assert self._avoidable(root) == ["m-s-1"]
        assert rep.admissions == 3

    def test_thousands_of_edits_to_one_file_are_sorted_once(self):
        edits = reread.Edits()
        for i in range(20_000):
            edits.add(2 * i, "")
        calls = []
        edits._seqs = type("L", (list,), {"sort": lambda s: calls.append(1)})(edits._seqs)
        assert all(edits.between((2 * i - 1, ""), (2 * i + 1, "")) for i in range(20_000))
        assert not edits.between((2, ""), (3, ""))
        assert len(calls) == 1

    def test_an_edit_by_a_subagent_excuses_the_parents_next_read(self, root):
        write(root, [self.READ, self.READ])
        edit = records([("Edit", {"file_path": "/a.py"}, "ok")], sid="e")
        edit[0]["timestamp"] = "2026-08-01T10:00:45Z"
        self._put(root, "s/subagents/agent-a1.jsonl", edit, agentId="a1", isSidechain=True)
        assert reread.scan(root).paths[("s", normpath("/a.py"))].unchanged == []

    def test_an_answer_copied_ahead_of_its_call_still_counts(self, root):
        write(root, [self.READ, self.READ])
        copy = records([self.READ, self.READ])[3:]
        self._put(root, "s/subagents/agent-a1.jsonl", copy, agentId="a1", isSidechain=True)
        assert len(reread.avoidable_admissions(reread.scan(root), min_tokens=1)) == 1

    def test_a_recurring_read_is_carried_where_it_was_read(self, root):
        for sid in "stu":
            recs = records([self.READ], sid=sid)
            self._put(root, f"{sid}/subagents/agent-a1.jsonl", recs,
                      agentId="a1", isSidechain=True)
            p = root / "proj" / sid / "subagents" / "agent-a1.jsonl"
            p.write_text(p.read_text().replace('"sessionId": "s"', f'"sessionId": "{sid}"'))
        rc = reread.scan(root).recurring["Read:/a.py"]
        main = dict.fromkeys("stu", ("claude-opus-5", 400))

        def cost(turns):
            own = dict.fromkeys(("s:a1", "t:a1", "u:a1"), ("claude-opus-5", turns))
            return reread.price_recurring(rc, {**main, **own}, reread._carry({}))

        assert 0 < cost(2) < cost(400) / 5

    def test_edits_confirmed_in_the_same_words_are_not_repeats(self, root):
        write(root, [("Edit", {"file_path": "/a.py"}, BIG)] * 3)
        assert not reread.avoidable_admissions(reread.scan(root), min_tokens=1)
