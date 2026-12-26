"""Delegation as measured: run detection, subagent model choice, missed reads."""

from __future__ import annotations

import json

import pytest

from adder.core.trace import Session, Turn
from adder.measure.session.horizon import Horizon
from adder.measure.spend import anomaly
from adder.measure.spend.agents import (
    DELEGABLE_TOKENS,
    Run,
    analyse,
    cheaper_model,
    missed,
    report,
    runs,
)
from adder.measure.window.context import measured_growth

OPUS, HAIKU = "claude-opus-5", "claude-haiku-4-5"


class TestRunDetection:
    def test_contiguous_sidechain_turns_are_one_run(self, make_turn):
        s = Session("s", "p")
        s.turns = [make_turn(), make_turn(sidechain=True), make_turn(sidechain=True),
                   make_turn()]
        found = runs({"s": s})
        assert len(found) == 1
        assert found[0].n_turns == 2

    def test_a_main_chain_turn_between_them_splits_the_run(self, make_turn):
        s = Session("s", "p")
        s.turns = [make_turn(sidechain=True), make_turn(),
                   make_turn(sidechain=True)]
        assert len(runs({"s": s})) == 2

    def test_no_sidechain_turns_means_no_runs(self, make_session):
        assert runs({"s": make_session(20)}) == []

    def test_summary_is_the_last_turns_output(self, make_turn):
        s = Session("s", "p")
        s.turns = [make_turn(sidechain=True, out=100),
                   make_turn(sidechain=True, out=7_000)]
        assert runs({"s": s})[0].summary_tokens == 7_000

    def test_a_placeholder_count_is_not_what_it_returned(self, make_turn):
        """A $105 run was shown handing back 9 tokens."""
        s = Session("s", "p")
        s.turns = [make_turn(sidechain=True, out=100), make_turn(sidechain=True, out=9)]
        s.turns[-1].final = False
        rep = analyse({"s": s})
        assert rep.runs[0].summary_tokens is None
        row = next(x for x in report(rep).splitlines() if x.split()[:1] == ["s"])
        assert "—" in row.split()

    def test_an_empty_run_has_no_model_and_no_cost(self):
        r = Run("s", "p")
        assert r.model == ""
        assert r.cost() == 0.0
        assert r.summary_tokens is None
        assert r.when is None


class TestCheaperModel:
    def _run(self, make_turn, *, model=OPUS, read=50_000, out=2_000):
        r = Run("s", "p")
        r.turns = [make_turn(model=model, read=read, out=out, sidechain=True)]
        return r

    def test_a_small_opus_run_could_have_been_haiku(self, make_turn):
        model, saving = cheaper_model(self._run(make_turn, read=50_000))
        assert model == "claude-haiku-5-5"
        assert saving > 0

    def test_a_run_too_large_for_haiku_is_not_offered_it(self, make_turn):
        model, _ = cheaper_model(self._run(make_turn, read=900_000))
        assert model != HAIKU

    def test_an_already_cheap_run_has_nothing_to_save(self, make_turn):
        model, saving = cheaper_model(self._run(make_turn, model="claude-haiku-5-5"))
        assert model is None
        assert saving == 0.0

    def test_every_turn_of_the_run_is_repriced(self, make_turn):
        """One pass over the peak context was priced, whatever the run re-read."""
        r = Run("s", "p")
        r.turns = [make_turn(model="claude-opus-5-6", uncached=0, write=0, read=300_000,
                             out=1_000, sidechain=True) for _ in range(100)]
        model, saving = cheaper_model(r, floor="claude-sonnet-5-6")
        assert model == "claude-sonnet-5-6"
        assert saving == pytest.approx(100 * (300_000 * 0.10 + 1_000 * 10) / 1e6)
        assert cheaper_model(r)[0] == "claude-haiku-5-5"

    def test_a_fork_cannot_be_moved(self, make_turn):
        r = self._run(make_turn)
        r.turns[0].agent_type = "fork"
        assert cheaper_model(r) == (None, 0.0)

    def test_a_run_with_no_context_is_skipped(self, make_turn):
        r = Run("s", "p")
        r.turns = [make_turn(read=0, uncached=0, write=0, sidechain=True)]
        assert cheaper_model(r) == (None, 0.0)

    def test_floor_pins_a_capability_minimum(self, make_turn):
        model, _ = cheaper_model(self._run(make_turn), floor="claude-sonnet-5")
        assert model != HAIKU


@pytest.mark.usefixtures("pinned_ladder")
class TestMissed:
    def test_a_read_too_large_for_the_subagent_is_not_offered(self, make_turn):
        """Feasibility gates profitability: a 900K read does not fit in Haiku."""
        s = Session("s", "p")
        s.turns = [make_turn(read=10_000), make_turn(read=900_000)]
        assert missed({"s": s}, horizon=Horizon([500] * 20)) == []

    def test_a_large_admission_is_flagged(self, make_turn):
        s = Session("s", "p")
        s.turns = [make_turn(read=10_000),
                   make_turn(read=10_000 + DELEGABLE_TOKENS + 5_000)]
        found = missed({"s": s}, horizon=Horizon([500] * 20))
        assert len(found) == 1
        assert found[0].tokens > DELEGABLE_TOKENS

    def test_a_step_back_to_a_larger_cached_stream_is_not_a_read(self, make_turn):
        """$1,987 of the $2,865 reported here was two streams taking turns."""
        big, small = {"read": 718_000, "write": 317}, {"read": 60_000, "write": 400}
        s = Session("s", "p", [make_turn(**kw) for kw in (big, small, big, small, big)])
        horizon = Horizon([500] * 20)
        assert missed({"s": s}, horizon=horizon) == []
        assert measured_growth({"s": s}) == 2 * 317
        assert all(f.cause != "context jump" for f in anomaly.scan({"s": s}, turn_z=-1e9).turns)
        s.turns.append(make_turn(read=718_317, write=50_000))
        (m,) = missed({"s": s}, horizon=horizon)
        assert m.tokens == 50_000

    def test_small_growth_is_not_flagged(self, make_session):
        assert missed({"s": make_session(30, growth=1_000)}) == []

    def test_sidechain_turns_are_not_counted_as_missed(self, make_turn):
        s = Session("s", "p")
        s.turns = [make_turn(read=10_000, sidechain=True),
                   make_turn(read=500_000, sidechain=True)]
        assert missed({"s": s}) == []

    def test_saving_uses_the_horizon_at_that_turn(self, make_turn):
        """A read late in a short session is worth less than one early on."""
        s = Session("s", "p")
        s.turns = [make_turn(read=10_000), make_turn(read=150_000)]
        long_h = missed({"s": s}, horizon=Horizon([2000] * 20))[0].saving
        short_h = missed({"s": s}, horizon=Horizon([3] * 20))[0].saving
        assert long_h > short_h

    def test_subagent_turns_do_not_move_a_read_along_the_session(self, make_turn):
        """$2,000 moved here when the files were read in another order."""
        main = [make_turn(read=10_000), make_turn(read=150_000)]
        side = [make_turn(read=9_000, sidechain=True) for _ in range(300)]
        horizon = Horizon([20] * 20 + [400] * 20)
        found = [missed({"s": Session("s", "p", turns)}, horizon=horizon)[0].saving
                 for turns in (main, side + main, main + side)]
        assert found[0] == found[1] == found[2]

    def test_results_are_sorted_by_saving(self, make_turn):
        s = Session("s", "p")
        s.turns = [make_turn(read=10_000), make_turn(read=60_000),
                   make_turn(read=60_000 + 120_000)]
        found = missed({"s": s}, horizon=Horizon([500] * 20))
        assert found == sorted(found, key=lambda m: -m.saving)


class TestAnalyse:
    def test_share_of_spend(self, make_turn):
        s = Session("s", "p")
        s.turns = [make_turn(read=100_000), make_turn(read=100_000, sidechain=True)]
        rep = analyse({"s": s})
        assert rep.n_runs == 1
        assert rep.share == pytest.approx(0.5, rel=0.01)

    def test_no_sessions_is_not_a_division_error(self):
        rep = analyse({})
        assert rep.share == 0.0
        assert rep.n_runs == 0

    def test_by_model_groups_runs(self, make_turn):
        s = Session("s", "p")
        s.turns = [make_turn(sidechain=True, model=OPUS), make_turn(),
                   make_turn(sidechain=True, model=HAIKU)]
        assert set(analyse({"s": s}).by_model()) == {OPUS, HAIKU}

    def test_downgradable_reports_targets(self, make_turn):
        s = Session("s", "p")
        s.turns = [make_turn(sidechain=True, model=OPUS, read=40_000, out=1_000)]
        saving, moves = analyse({"s": s}).downgradable()
        assert saving > 0
        assert "claude-haiku-5-5" in moves

    def test_the_type_table_and_savings_give_the_same_number(self, make_session):
        from adder.evaluate.claims.savings import explore_on_haiku

        s = make_session(30, model="claude-opus-5-6", base=90_000, sidechain=True)
        for t in s.turns:
            t.agent_type, t.geo = "auditor", "us"
        by_type = analyse({"s": s}).saving_by_type("claude-haiku-5-5")
        assert by_type["auditor"] > 0
        assert explore_on_haiku({"s": s}, cheap="claude-haiku-5-5").saving == (
            pytest.approx(by_type["auditor"]))


class TestCli:
    def test_json(self, tmp_path, write_jsonl, capsys):
        from adder.measure.spend.agents import main

        write_jsonl([
            {"type": "assistant", "sessionId": "s", "isSidechain": True,
             "timestamp": "2026-08-01T10:00:00Z",
             "message": {"id": "m1", "model": "claude-opus-5",
                         "usage": {"input_tokens": 1,
                                   "cache_read_input_tokens": 40_000,
                                   "output_tokens": 1000}, "content": []}},
        ])
        assert main([str(tmp_path), "--json"]) == 0
        d = json.loads(capsys.readouterr().out)
        assert d["runs"] == 1
        assert d["downgradable_saving"] > 0

    def test_text_says_so_when_nothing_was_delegated(self, tmp_path, write_jsonl,
                                                     capsys):
        from adder.measure.spend.agents import main

        write_jsonl([{"type": "assistant", "sessionId": "s",
                      "timestamp": "2026-08-01T10:00:00Z",
                      "message": {"id": "m1", "model": "claude-opus-5",
                                  "usage": {"input_tokens": 1,
                                            "cache_read_input_tokens": 900,
                                            "output_tokens": 10}, "content": []}}])
        assert main([str(tmp_path)]) == 0
        assert "No subagent runs" in capsys.readouterr().out


class TestRunsAreSplitByAgent:
    """Two subagents in one session are two runs, however the records interleave.

    Subagent records carry the *parent's* session id, so every sidechain turn in
    a session sits in one contiguous block no matter how many agents wrote it --
    and a workflow that fans out never puts a main-chain turn between them to
    break the block. Grouping by adjacency merged 119 subagents into 4 runs on
    the author's corpus, one of them 509 turns long with the context collapsing
    four times inside it, each collapse an agent starting fresh.

    `agentId` is on every sidechain record and is the only field that separates
    them.
    """

    @staticmethod
    def _turn(agent, out=100, ctx=10_000):
        return Turn("s", "p", "claude-opus-5", uncached_in=0, cache_read=ctx,
                    cache_write=0, out=out, thinking=0, sidechain=True,
                    agent_id=agent)

    @staticmethod
    def _main():
        return Turn("s", "p", "claude-opus-5", uncached_in=0, cache_read=500_000,
                    cache_write=0, out=100, thinking=0, sidechain=False)

    def _sess(self, turns):
        s = Session("s", "p")
        s.turns = turns
        return {"s": s}

    def test_two_adjacent_agents_are_two_runs(self):
        got = runs(self._sess([self._turn("a"), self._turn("a"),
                               self._turn("b"), self._turn("b")]))
        assert len(got) == 2

    def test_interleaved_agents_are_still_separated(self):
        """A fan-out writes both agents' turns in whatever order they finish."""
        got = runs(self._sess([self._turn("a"), self._turn("b"),
                               self._turn("a"), self._turn("b")]))
        assert sorted(r.n_turns for r in got) == [2, 2]

    def test_each_run_reports_its_own_summary(self):
        """`summary_tokens` is what the parent admits; one per agent, not one total."""
        got = runs(self._sess([self._turn("a", out=11), self._turn("a", out=22),
                               self._turn("b", out=33), self._turn("b", out=44)]))
        assert sorted(r.summary_tokens for r in got) == [22, 44]

    def test_peak_context_is_per_agent(self):
        """It feeds the `fits()` gate in `cheaper_model`."""
        got = runs(self._sess([self._turn("a", ctx=10_000),
                               self._turn("b", ctx=900_000)]))
        assert sorted(r.peak_context for r in got) == [10_000, 900_000]

    def test_main_chain_turns_are_not_runs(self):
        assert runs(self._sess([self._main(), self._main()])) == []

    def test_records_without_an_agent_id_fall_back_to_adjacency(self):
        """Transcripts written before the field existed still yield runs."""
        got = runs(self._sess([self._turn(""), self._turn(""),
                               self._main(), self._turn("")]))
        assert sorted(r.n_turns for r in got) == [1, 2]


class TestByType:
    """Spend by kind of subagent: a type is one file with a `model:` line, so
    it is the breakdown a reader can act on."""

    def _root(self, tmp_path, meta):
        d = tmp_path / "proj"
        d.mkdir()
        rec = {"type": "assistant", "sessionId": "s", "agentId": "a1", "isSidechain": True,
               "timestamp": "2026-12-01T12:00:00Z",
               "message": {"id": "m1", "model": "claude-opus-5-6", "stop_reason": "end_turn",
                           "usage": {"input_tokens": 1_000_000, "output_tokens": 0}}}
        (d / "agent-a1.jsonl").write_text(json.dumps(rec) + "\n")
        if meta is not None:
            (d / "agent-a1.meta.json").write_text(meta)
        return tmp_path

    @pytest.mark.parametrize(("meta", "kind"), [
        ('{"agentType": "Explore"}', "Explore"),
        (None, "(type not recorded)"),
        ("{broken", "(type not recorded)"),
        ("[1]", "(type not recorded)"),
        ('{"agentType": 7}', "(type not recorded)"),
    ])
    def test_the_type_comes_from_the_file_beside_the_transcript(self, tmp_path, meta, kind):
        from adder.core.trace import group_by, load_sessions

        sessions = load_sessions(self._root(tmp_path, meta), use_cache=False)
        assert analyse(sessions).by_type() == {kind: (1, pytest.approx(4.0))}
        assert [g.key for g in group_by(sessions, "agent")] == [kind]

    @pytest.mark.parametrize(("meta", "default"), [
        ('{"agentType": "general-purpose"}', True),
        ('{"agentType": "general-purpose", "model": "opus"}', False),
        ('{"agentType": "Explore"}', False),
        ('{"agentType": "fork"}', False),
        ('{"agentType": "x", "isFork": true}', False),
        (None, False),
    ])
    def test_which_runs_a_default_model_would_move(self, tmp_path, meta, default):
        from adder.core.trace import load_sessions

        (sess,) = load_sessions(self._root(tmp_path, meta), use_cache=False).values()
        assert [t.agent_default for t in sess.turns] == [default]

    def test_the_main_chain_is_its_own_row(self, make_session):
        from adder.core.trace import group_by

        assert [g.key for g in group_by({"s": make_session(3)}, "agent")] == ["(main chain)"]
