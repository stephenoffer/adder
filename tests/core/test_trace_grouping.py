"""Attribution, cross-file deduplication, and the turns that are not turns.

Three separate ways a total went wrong before this file existed:

* a resumed session replays earlier turns into a second transcript, and both
  copies were counted;
* a record whose message carried no id sorted next to an unrelated turn,
  because two different position counters were being compared;
* a model missing from `prices.py` was dropped in silence, so the report was a
  lower bound that did not say so.
"""

from __future__ import annotations

import json

import pytest

from adder.core.trace import (
    GROUPINGS,
    Session,
    Skipped,
    Turn,
    compaction_turns,
    group_by,
    iter_file,
    load_sessions,
    summarize_sessions,
    transcripts,
)

OPUS, HAIKU = "claude-opus-5", "claude-haiku-4-5"


def _rec(mid, *, out=100, model=OPUS, session="s", ts="2026-08-14T10:00:00Z",
         tools=(), read=1000):
    blocks = [{"type": "tool_use", "name": t} for t in tools] or [
        {"type": "text", "text": "hi"}]
    u = {"input_tokens": 2, "cache_read_input_tokens": read,
         "cache_creation_input_tokens": 0, "output_tokens": out}
    return {"type": "assistant", "timestamp": ts, "sessionId": session,
            "message": {"id": mid, "model": model, "usage": u, "content": blocks}}


def _write(tmp_path, records, name="s.jsonl"):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r) for r in records))
    return p


def _turn(model=OPUS, *, project="p", session="s", out=100, read=1000,
          tools=(), sidechain=False, ts="2026-08-14T10:00:00Z") -> Turn:
    return Turn(session, project, model, uncached_in=0, cache_read=read,
                cache_write=0, out=out, thinking=0, sidechain=sidechain,
                ts=ts, tools=tuple(tools))


def _sessions(*turns: Turn) -> dict[str, Session]:
    out: dict[str, Session] = {}
    for t in turns:
        s = out.setdefault(t.session, Session(t.session, t.project))
        s.turns.append(t)
    return out


class TestOrdering:
    def test_anonymous_records_keep_their_position(self, tmp_path):
        """The bug: an id-less record sorted by a counter the others did not use."""
        anon = _rec("m2", out=2)
        del anon["message"]["id"]
        p = _write(tmp_path, [_rec("m1", out=1), anon, _rec("m3", out=3)])
        assert [t.out for t in iter_file(p)] == [1, 2, 3]

    def test_many_turns_stay_ordered(self, tmp_path):
        """Also the regression guard for the quadratic `order.index` it replaced."""
        p = _write(tmp_path, [_rec(f"m{i}", out=i) for i in range(300)])
        assert [t.out for t in iter_file(p)] == list(range(300))


class TestCrossFileDedup:
    def test_a_replayed_session_is_not_counted_twice(self, tmp_path):
        _write(tmp_path, [_rec("m1"), _rec("m2")], name="a.jsonl")
        _write(tmp_path, [_rec("m1"), _rec("m2"), _rec("m3")], name="b.jsonl")
        sessions = load_sessions(tmp_path)
        assert sessions["s"].n_turns == 3

    def test_same_id_in_different_sessions_is_kept(self, tmp_path):
        """Message ids are unique per conversation, not globally."""
        _write(tmp_path, [_rec("m1", session="s1")], name="a.jsonl")
        _write(tmp_path, [_rec("m1", session="s2")], name="b.jsonl")
        sessions = load_sessions(tmp_path)
        assert sorted(sessions) == ["s1", "s2"]

    def test_dedup_survives_the_parse_cache(self, tmp_path, monkeypatch):
        import adder.core.trace as trace

        monkeypatch.setattr(trace, "CACHE_PATH", tmp_path / "cache.pkl")
        _write(tmp_path, [_rec("m1")], name="a.jsonl")
        _write(tmp_path, [_rec("m1")], name="b.jsonl")
        first = load_sessions(tmp_path, use_cache=True)["s"].n_turns
        second = load_sessions(tmp_path, use_cache=True)["s"].n_turns
        assert first == second == 1


class TestUnknownAndSynthetic:
    def test_unknown_models_are_counted_not_just_dropped(self, tmp_path):
        p = _write(tmp_path, [_rec("m1"), _rec("m2", model="gpt-9-turbo")])
        seen: dict[str, int] = {}
        turns = list(iter_file(p, unknown=seen))
        assert len(turns) == 1
        assert seen == {"gpt-9-turbo": 1}

    def test_summary_separates_synthetic_from_unknown(self, tmp_path):
        p = _write(tmp_path, [_rec("m1"), _rec("m2", model="<synthetic>"),
                              _rec("m3", model="gpt-9-turbo")])
        seen: dict[str, int] = {}
        sessions = {"s": Session("s", "p")}
        sessions["s"].turns = list(iter_file(p, unknown=seen))
        s = summarize_sessions(sessions, unknown=seen)
        assert s.synthetic_turns == 1
        assert s.unknown_models == {"gpt-9-turbo": 1}
        assert s.unknown_turns == 1

    def test_synthetic_records_are_not_turns(self, tmp_path):
        p = _write(tmp_path, [_rec("m1"), _rec("m2", model="<synthetic>")])
        assert len(list(iter_file(p))) == 1

    def test_an_unpriced_turn_is_counted_once_not_per_content_block(self, tmp_path):
        p = _write(tmp_path, [_rec("m2", model="gpt-9-turbo")] * 3)
        seen: dict[str, int] = {}
        assert list(iter_file(p, unknown=seen)) == []
        assert seen == {"gpt-9-turbo": 1}

    def test_the_tally_covers_the_window_and_not_the_disk(self, tmp_path):
        """`trace --since 7d` warned about every unpriced turn ever recorded."""
        from datetime import date

        from adder.core.filters import Window

        old = {**_rec("m1", model="gpt-9-turbo"), "timestamp": "2026-01-05T12:00:00Z"}
        new = {**_rec("m2", model="gpt-9-turbo"), "timestamp": "2026-06-05T12:00:00Z"}
        _write(tmp_path, [old, new])
        seen: dict[str, int] = {}
        load_sessions(tmp_path, use_cache=False, unknown=seen,
                      keep=Window(since=date(2026, 6, 1)).keeps_turn)
        assert seen == {"gpt-9-turbo": 1}

    def test_unknown_tally_survives_the_parse_cache(self, tmp_path, monkeypatch):
        import adder.core.trace as trace

        monkeypatch.setattr(trace, "CACHE_PATH", tmp_path / "cache.pkl")
        _write(tmp_path, [_rec("m1"), _rec("m2", model="gpt-9-turbo")])
        a: dict[str, int] = {}
        load_sessions(tmp_path, use_cache=True, unknown=a)
        b: dict[str, int] = {}
        load_sessions(tmp_path, use_cache=True, unknown=b)
        assert a == b == {"gpt-9-turbo": 1}


class TestGrouping:
    def test_every_grouping_runs(self):
        sessions = _sessions(_turn(tools=("Read",)), _turn(model=HAIKU))
        for by in GROUPINGS:
            assert group_by(sessions, by), f"{by} produced nothing"

    def test_unknown_grouping_is_an_error(self):
        with pytest.raises(ValueError):
            group_by(_sessions(_turn()), "phase-of-the-moon")

    def test_groups_are_sorted_most_expensive_first(self):
        sessions = _sessions(_turn(model=HAIKU, read=10), _turn(model=OPUS, read=100_000))
        assert group_by(sessions, "model")[0].key == OPUS

    def test_model_shares_sum_to_the_total(self):
        sessions = _sessions(_turn(), _turn(model=HAIKU), _turn())
        total = summarize_sessions(sessions).total
        assert sum(g.cost for g in group_by(sessions, "model")) == pytest.approx(total)

    def test_tool_grouping_counts_a_turn_under_each_tool(self):
        sessions = _sessions(_turn(tools=("Read", "Bash")))
        groups = {g.key: g for g in group_by(sessions, "tool")}
        assert set(groups) == {"Read", "Bash"}
        assert groups["Read"].turns == groups["Bash"].turns == 1

    def test_turns_with_no_tool_call_are_their_own_bucket(self):
        groups = {g.key: g for g in group_by(_sessions(_turn()), "tool")}
        assert "(no tool call)" in groups

    def test_day_grouping_uses_the_date(self, tz):
        """Two turns either side of local midnight land on different days.

        The timezone is pinned rather than inherited. Days are local here --
        `--since today` is built from `date.today()`, so filing a UTC instant
        under its UTC day filed every evening turn west of Greenwich under
        tomorrow -- and a test that reads the machine's own zone would pass in
        one place and fail in another.
        """
        tz("UTC")
        sessions = _sessions(_turn(ts="2026-08-01T23:59:00Z"),
                             _turn(ts="2026-08-02T00:01:00Z"))
        assert {g.key for g in group_by(sessions, "day")} == {"2026-08-01", "2026-08-02"}

    def test_a_turn_is_filed_under_its_local_day(self, tz):
        """Evening in Denver is already tomorrow in UTC. The operator's day wins."""
        tz("America/Denver")
        sessions = _sessions(_turn(ts="2026-08-02T02:00:00Z"))   # 20:00 on the 1st
        assert {g.key for g in group_by(sessions, "day")} == {"2026-08-01"}

    def test_the_same_instant_files_differently_east_of_greenwich(self, tz):
        tz("Asia/Tokyo")
        sessions = _sessions(_turn(ts="2026-08-01T23:00:00Z"))   # 08:00 on the 2nd
        assert {g.key for g in group_by(sessions, "day")} == {"2026-08-02"}

    def test_undated_turns_group_together(self):
        assert group_by(_sessions(_turn(ts=None)), "day")[0].key == "undated"

    def test_group_tracks_distinct_sessions(self):
        sessions = _sessions(_turn(session="a"), _turn(session="b"))
        assert group_by(sessions, "model")[0].sessions == {"a", "b"}

    def test_cost_per_turn_of_an_empty_group_is_zero(self):
        from adder.core.trace import Group

        assert Group("x").cost_per_turn == 0.0


class TestConveniences:
    def test_total_tokens_includes_both_directions(self):
        t = _turn(out=50, read=1000)
        assert t.total_tokens == t.context + 50

    def test_cache_hit_rate(self):
        assert _turn(read=900).cache_hit_rate == pytest.approx(1.0)
        assert Turn("s", "p", OPUS, 0, 0, 0, 0, 0, False).cache_hit_rate == 0.0

    def test_session_wall_clock(self):
        s = Session("s", "p")
        s.turns = [_turn(ts="2026-08-14T10:00:00Z"), _turn(ts="2026-08-14T11:00:00Z")]
        assert s.wall_seconds == pytest.approx(3600)
        assert s.started < s.ended

    def test_wall_clock_without_timestamps_is_zero(self):
        s = Session("s", "p")
        s.turns = [_turn(ts=None)]
        assert s.wall_seconds == 0.0
        assert s.started is None

    def test_cost_by_model_sums_to_session_cost(self):
        s = Session("s", "p")
        s.turns = [_turn(), _turn(model=HAIKU)]
        assert sum(s.cost_by_model().values()) == pytest.approx(s.cost)


class TestTranscripts:
    def test_a_single_file_root_is_itself(self, tmp_path):
        p = _write(tmp_path, [_rec("m1")])
        assert transcripts(p) == [p]

    def test_a_directory_is_walked_recursively(self, tmp_path):
        (tmp_path / "sub").mkdir()
        _write(tmp_path / "sub", [_rec("m1")], name="a.jsonl")
        assert len(transcripts(tmp_path)) == 1

    def test_a_missing_directory_is_empty_not_an_error(self, tmp_path):
        assert transcripts(tmp_path / "nope") == []


class TestTraceCli:
    """The command surface. Every one of these passes an explicit root: a test
    that reads the developer's own `~/.claude` is a test that fails in CI."""

    def _root(self, tmp_path):
        _write(tmp_path, [_rec("m1", tools=("Read",)), _rec("m2", model=HAIKU),
                          _rec("m3", ts="2026-09-01T10:00:00Z")])
        return str(tmp_path)

    def test_plain_run(self, tmp_path, capsys):
        from adder.measure.spend.trace import main

        assert main([self._root(tmp_path), "--no-cache"]) == 0
        assert "sessions" in capsys.readouterr().out

    def test_json_is_parseable(self, tmp_path, capsys):
        from adder.measure.spend.trace import main

        assert main([self._root(tmp_path), "--json", "--no-cache"]) == 0
        d = json.loads(capsys.readouterr().out)
        assert d["turns"] == 3
        assert "concentration" in d

    def test_by_grouping_appears_in_json(self, tmp_path, capsys):
        from adder.measure.spend.trace import main

        assert main([self._root(tmp_path), "--json", "--by", "model", "--no-cache"]) == 0
        d = json.loads(capsys.readouterr().out)
        assert d["by_model"]

    def test_window_filters_the_total(self, tmp_path, capsys):
        from adder.measure.spend.trace import main

        root = self._root(tmp_path)
        assert main([root, "--json", "--since", "2026-08-20", "--no-cache"]) == 0
        assert json.loads(capsys.readouterr().out)["turns"] == 1

    def test_a_window_that_matches_nothing_exits_one(self, tmp_path, capsys):
        from adder.measure.spend.trace import main

        assert main([self._root(tmp_path), "--since", "2030-01-01", "--no-cache"]) == 1
        assert "No priced turns" in capsys.readouterr().out

    def test_strict_fails_on_an_unpriced_model(self, tmp_path, capsys):
        from adder.measure.spend.trace import main

        _write(tmp_path, [_rec("m1"), _rec("m9", model="gpt-9-turbo")], name="x.jsonl")
        assert main([str(tmp_path), "--strict", "--no-cache"]) == 1
        assert "lower bound" in capsys.readouterr().out

    def test_strict_passes_when_every_model_is_priced(self, tmp_path):
        from adder.measure.spend.trace import main

        assert main([self._root(tmp_path), "--strict", "--no-cache"]) == 0

    def test_day_grouping_is_chronological_not_ranked(self, tmp_path, capsys):
        """A date axis sorted by cost is a bar chart with the x-axis shuffled."""
        from adder.measure.spend.trace import main

        records = []
        # The cheapest day is in the middle, so cost order and date order differ.
        for i, (day, read) in enumerate([("01", 900_000), ("02", 1_000),
                                         ("03", 500_000)]):
            records.append(_rec(f"m{i}", ts=f"2026-08-{day}T10:00:00Z", read=read))
        _write(tmp_path, records, name="d.jsonl")
        assert main([str(tmp_path), "--by", "day", "--no-cache"]) == 0
        out = capsys.readouterr().out
        days = [ln.split()[0] for ln in out.splitlines()
                if ln.strip().startswith("2026-08-")]
        assert days == sorted(days)

    def test_synthetic_records_are_reported_as_placeholders(self, tmp_path, capsys):
        from adder.measure.spend.trace import main

        _write(tmp_path, [_rec("m1"), _rec("m2", model="<synthetic>")], name="x.jsonl")
        assert main([str(tmp_path), "--strict", "--no-cache"]) == 0
        assert "placeholder" in capsys.readouterr().out


class TestCompactionsUseTheOneDetector:
    """`Session.compactions` had a private rule the repo had already replaced.

    `carry.is_compaction` exists because "the context dropped by 40%" counts
    branch-resumption dips, which outnumber real auto-compactions 15 to 1 --
    122 context drops on this corpus, 7 of them real. `Session.compactions`
    kept the naive rule anyway, and `adder sessions` printed it as a per-session
    column: 13 events on this machine where the canonical detector finds 9, one
    of them nothing but the step from a parent turn into a subagent's context.

    The detector now lives in `core.trace`, because `Session` needs it and
    `core` may not import `measure`. `carry` and `compact` import it from here.
    """

    @staticmethod
    def _sess(turns):
        s = Session("s", "p")
        s.turns = turns
        return s

    @staticmethod
    def _turn(ctx, *, side=False, model="claude-opus-5"):
        return Turn("s", "p", model, uncached_in=0, cache_read=ctx, cache_write=0,
                    out=10, thinking=0, sidechain=side)

    def test_a_real_auto_compaction_is_counted(self):
        """Near the 1M ceiling, dropping to 5% -- the measured shape."""
        s = self._sess([self._turn(950_000), self._turn(50_000)])
        assert s.compactions() == 1

    def test_a_branch_resumption_dip_is_not(self):
        """60K -> 30K is a 50% drop and nowhere near any ceiling."""
        s = self._sess([self._turn(60_000), self._turn(30_000)])
        assert s.compactions() == 0

    def test_a_step_into_a_subagent_is_not(self):
        """A subagent's context is not this session's context."""
        s = self._sess([self._turn(900_000), self._turn(5_000, side=True)])
        assert s.compactions() == 0

    def test_every_report_counts_the_same_ones(self):
        """`sessions`, `compact` and `carry` each had a detector once, and
        disagreed about how many compactions one session had."""
        from adder.measure.window.carry import _context_dynamics
        from adder.measure.window.compact import find_events

        s = self._sess([self._turn(c) for c in
                        [950_000, 50_000] + [60_000] * 6 + [950_000, 190_000, 200_000]])
        assert s.compactions() == len(find_events({"s": s})) == 2
        _growth, survival, period, trigger = _context_dynamics([s])
        assert (period, trigger) == (8, 950_000)
        assert survival == pytest.approx((50 / 950 + 190 / 950) / 2)

    def test_a_recorded_compaction_counts_at_any_size(self, tmp_path):
        """185 were found where Claude Code had recorded 739: it compacts a 1M
        window at about 370K, and the shape was only looked for above 600K."""
        def turn(mid, ctx, out=10, **kw):
            r = {**_rec(mid), **kw}
            usage = {"input_tokens": 0, "cache_read_input_tokens": ctx, "output_tokens": out}
            return {**r, "message": {**r["message"], "usage": usage}}

        def cut(uid, **kw):
            return {"type": "system", "subtype": "compact_boundary", "uuid": uid, **kw}

        side = {"agentId": "a1", "isSidechain": True}
        _write(tmp_path, [
            turn("m1", 370_000), cut("b1"),
            turn("m1", 370_000, 20),            # the end of m1, written late
            turn("m2", 60_000), turn("m2", 60_000, 30),
            cut("b2", **side), turn("m3", 80_000),      # a subagent's, not this one's
            turn("m4", 370_000), cut("b1"), turn("m5", 200_000),    # b1 again, a copy
            cut("b3"), turn("m6", 210_000),     # nothing was lost
            cut("b4"), turn("m7", 90_000)], name="x.jsonl")
        (s,) = load_sessions(tmp_path, use_cache=False).values()
        assert [t.msg_id for t in s.turns if t.compacted] == ["m2", "m6", "m7"]
        assert compaction_turns(s.turns) == [1, 6]
        assert s.compactions() == 2

    @pytest.mark.parametrize("between", [
        {"model": "nope-1"}, {"model": "<synthetic>"}, {"side": True}])
    def test_a_turn_that_is_not_kept_does_not_take_the_compaction_with_it(self, tmp_path,
                                                                         between):
        side = {"isSidechain": True} if between.pop("side", False) else {}
        _write(tmp_path, [
            _rec("m1", read=300_000),
            {"type": "system", "subtype": "compact_boundary", "uuid": "b1", "sessionId": "s"},
            {**_rec("m2", read=30_000, **between), **side},
            _rec("m3", read=31_000)], name="x.jsonl")
        for cached in (False, True):
            (s,) = load_sessions(tmp_path, use_cache=cached).values()
            assert s.compactions() == 1

    def test_a_compaction_repeated_in_a_second_file_is_one(self, tmp_path):
        """A resumed session's file can open with the record, before a new turn."""
        cut = {"type": "system", "subtype": "compact_boundary", "uuid": "b1", "sessionId": "s"}
        _write(tmp_path, [_rec("m1", read=300_000), cut, _rec("m2", read=60_000),
                          _rec("m3", read=90_000)], name="a.jsonl")
        _write(tmp_path, [cut, _rec("m4", read=70_000)], name="b.jsonl")
        (s,) = load_sessions(tmp_path, use_cache=False).values()
        assert s.n_turns == 4
        assert s.compactions() == 1

    def test_the_copy_that_counts_is_the_one_where_the_context_fell(self, tmp_path):
        cut = {"type": "system", "subtype": "compact_boundary", "uuid": "b1", "sessionId": "s"}
        _write(tmp_path, [cut, _rec("m4", read=40_000)], name="a.jsonl")
        _write(tmp_path, [_rec("m1", read=300_000), cut, _rec("m2", read=30_000)],
               name="b.jsonl")
        (s,) = load_sessions(tmp_path, use_cache=False).values()
        assert s.compactions() == 1

    @pytest.mark.parametrize("fuller", [False, True])
    def test_a_fork_does_not_take_its_parents_turns(self, tmp_path, fuller):
        cut = {"type": "system", "subtype": "compact_boundary", "uuid": "b1", "sessionId": "s"}
        turns = [_rec("m1", read=300_000), cut, _rec("m2", read=30_000)]
        _write(tmp_path, [*turns, _rec("m3", read=31_000)], name="s.jsonl")
        side = {"agentId": "f1", "isSidechain": True}
        copies = [{**r, **side} for r in json.loads(json.dumps(turns))]
        if fuller:
            copies[2]["message"]["usage"]["output_tokens"] = 999
        (tmp_path / "s" / "subagents").mkdir(parents=True)
        _write(tmp_path / "s" / "subagents", [*copies, {**_rec("m9", read=9_000), **side}],
               name="agent-f1.jsonl")
        for cached in (False, True, True):
            (s,) = load_sessions(tmp_path, use_cache=cached).values()
            assert [t.msg_id for t in s.main_turns] == ["m1", "m2", "m3"]
            assert [t.msg_id for t in s.turns if t.sidechain] == ["m9"]
            assert s.compactions() == 1
            assert (s.main_turns[1].out == 999) is fuller

    def test_two_compactions_around_a_turn_with_no_price_are_one_drop(self, tmp_path):
        cut = {"type": "system", "subtype": "compact_boundary", "sessionId": "s"}
        _write(tmp_path, [
            _rec("m1", read=300_000), {**cut, "uuid": "b1"}, _rec("m2", read=9, model="nope-1"),
            {**cut, "uuid": "b2"}, _rec("m3", read=20_000), _rec("m4", read=21_000),
            _rec("m5", read=15_000)], name="x.jsonl")
        (s,) = load_sessions(tmp_path, use_cache=False).values()
        assert [t.msg_id for t in s.turns if t.compacted] == ["m3"]

    def test_a_parent_in_a_later_folder_keeps_its_turns(self, tmp_path):
        turns = [_rec("m1", read=300_000), _rec("m2", read=301_000)]
        for d in ("a/s/subagents", "b"):
            (tmp_path / d).mkdir(parents=True)
        _write(tmp_path / "a/s/subagents", [
            {**r, "agentId": "f1", "isSidechain": True} for r in turns], name="agent-f1.jsonl")
        _write(tmp_path / "b", turns, name="s.jsonl")
        (s,) = load_sessions(tmp_path, use_cache=False).values()
        assert [t.sidechain for t in s.turns] == [False, False]

    @pytest.mark.parametrize("model", ["grok-4", "a-model-nobody-lists"])
    def test_a_drop_on_a_model_with_no_known_window_is_not_one(self, model):
        """Grok 4 has a price and no published window, and the drop raised instead."""
        from adder.core.trace import is_compaction

        assert is_compaction(700_000, 90_000, "claude-opus-5")
        assert not is_compaction(700_000, 90_000, model)

    def test_a_context_that_comes_straight_back_was_not_compacted(self):
        """A side request between two turns of a 750K conversation."""
        s = self._sess([self._turn(c) for c in (750_000, 50_000, 751_000, 752_000)])
        assert s.compactions() == 0


class TestTheIrreducibleFloorIsMainChain:
    """A subagent's opening prompt is not this conversation's floor.

    `base_context` is documented as "system prompt, tools, CLAUDE.md.
    Irreducible" -- a property of the main context. Taken as `min()` over every
    turn, any session with delegation reported the subagent's much smaller
    prompt instead: a number no main-chain turn ever had. Four of 105 sessions
    here, halving the figure in each.

    It is load-bearing. `debt.decompose_read_cost` multiplies this by the turn
    count to get the irreducible baseline, and whatever is not irreducible
    becomes the "addressable pool" that every verbosity saving is scaled by, so
    understating the floor overstates the pool.
    """

    @staticmethod
    def _turn(ctx, *, side=False):
        return Turn("s", "p", "claude-opus-5", uncached_in=0, cache_read=ctx,
                    cache_write=0, out=10, thinking=0, sidechain=side)

    def _sess(self, turns):
        s = Session("s", "p")
        s.turns = turns
        return s

    def test_a_subagent_turn_does_not_set_the_floor(self):
        s = self._sess([self._turn(60_000), self._turn(5_000, side=True),
                        self._turn(90_000)])
        assert s.base_context == 60_000

    def test_the_floor_is_unchanged_without_delegation(self):
        s = self._sess([self._turn(60_000), self._turn(90_000)])
        assert s.base_context == 60_000

    def test_an_all_sidechain_session_falls_back_to_its_own_turns(self):
        s = self._sess([self._turn(5_000, side=True), self._turn(9_000, side=True)])
        assert s.base_context == 5_000

    def test_an_empty_session_is_zero(self):
        assert self._sess([]).base_context == 0

    def test_the_debt_baseline_uses_the_property(self):
        """Two modules had inlined the same `min()`; they now share one answer."""
        from adder.measure.spend.debt import decompose_read_cost

        s = self._sess([self._turn(60_000), self._turn(5_000, side=True),
                        self._turn(90_000)])
        _, base, _ = decompose_read_cost({"s": s})
        assert base > 0


# Which turns answer a person. `--pause-cold` is priced on these and no others. The
# replay first took any reply after an idle hour as somebody coming back, and a build that
# ran for an hour looks the same from the timestamps.
def _user(content="fix the parser", **kw):
    return {"type": "user", "entrypoint": "cli", "message": {"content": content}, **kw}


def _answer(mid, out=5, **kw):
    return {"type": "assistant", "sessionId": "S", "timestamp": "2026-12-01T10:00:00Z", **kw,
            "message": {"id": mid, "model": "claude-opus-5-6", "content": [],
                        "usage": {"input_tokens": 10, "output_tokens": out}}}


def _typed(write_jsonl, *records):
    return [t.typed for t in iter_file(write_jsonl(records) / "s.jsonl")]


@pytest.mark.parametrize("prompt", [
    _user(), _user([{"type": "text", "text": "look at this"}, {"type": "image"}]),
    _user(origin={"kind": "human"}), _user(entrypoint="claude-vscode")])
def test_a_typed_prompt_marks_the_first_reply_only(write_jsonl, prompt):
    result = _user([{"type": "tool_result", "content": "ok"}])
    assert _typed(write_jsonl, prompt, _answer("a"), _answer("a", out=9), result,
                  _answer("b")) == [True, False]


@pytest.mark.parametrize("other", [
    _user([{"type": "tool_result", "content": "fix the parser"}]),
    _user("<task-notification>done</task-notification>"), _user("/compact"),
    _user(origin={"kind": "peer"}), _user(isMeta=True), _user(isSidechain=True),
    _user("This session is being continued", isCompactSummary=True),
    _user(entrypoint="sdk-cli"), _user(entrypoint=None), _user(None), _user([]), _user("  ")])
def test_nothing_else_does(write_jsonl, other):
    assert _typed(write_jsonl, other, _answer("a")) == [False]


def test_a_subagents_reply_does_not_use_it_up(write_jsonl):
    assert _typed(write_jsonl, _user(), _answer("a", isSidechain=True), _answer("b")) == [False, True]


@pytest.mark.parametrize("later,typed", [
    (_user("[Request interrupted by user]"), False), (_user("/review"), False),
    (_user("<task-notification>done</task-notification>"), False),
    (_user(isMeta=True, origin={"kind": "peer"}), False),
    # None of these is a prompt, so the one before is still what gets answered.
    (_user(isMeta=True), True), (_user(isSidechain=True), True),
    (_user("This session is being continued", isCompactSummary=True), True),
    (_user([{"type": "tool_result", "content": "ok"}]), True)])
def test_a_later_prompt_replaces_one_never_answered(write_jsonl, later, typed):
    assert _typed(write_jsonl, _user(), later, _answer("a")) == [typed]


@pytest.mark.parametrize("outs", [(5, 900, 40), (900, 5, 40), (40, 5, 900)])
@pytest.mark.parametrize("done", [0, 1, 2])
def test_records_of_one_message_keep_the_fullest_count_in_any_order(write_jsonl, outs, done):
    """Keeping the last one instead passed every other test here."""
    records = [_answer("a", out=n) for n in outs]
    for i, r in enumerate(records):
        r["message"]["content"] = [{"type": "tool_use", "id": f"t{i}", "name": f"Tool{i}"}]
    records[done]["message"]["stop_reason"] = "end_turn"
    [t] = iter_file(write_jsonl(records) / "s.jsonl")
    assert t.out == 900 and t.final and set(t.tools) == {"Tool0", "Tool1", "Tool2"}


_SKIPPED = Skipped("glm-9", "s", "p", False, None)


class _Payload:
    def __init__(self, target):
        self.target = target

    def __reduce__(self):
        import os

        return os.mkdir, (str(self.target),)


def test_a_tampered_cache_cannot_run_code(tmp_path, monkeypatch):
    import pickle

    from adder.core import trace

    ran, cache = tmp_path / "ran", tmp_path / "cache"
    cache.write_bytes(pickle.dumps({"v": trace.CACHE_VERSION, "files": _Payload(ran)}))
    monkeypatch.setattr(trace, "CACHE_PATH", cache)
    assert trace._cache_load() == {} and not ran.exists()
    pickle.loads(cache.read_bytes())
    assert ran.exists(), "the payload has to be one that works"


def test_the_cache_gives_back_every_kind_it_stores(write_jsonl, tmp_path, monkeypatch):
    """A type it refused would only show as a slow run: a failed load is silent."""
    from adder.core import trace

    monkeypatch.setattr(trace, "CACHE_PATH", tmp_path / "cache")
    odd = _answer("b")
    odd["message"]["model"] = "totally-made-up-9"
    root = write_jsonl([_answer("a"), odd])
    trace.load_sessions(root)
    [entry] = trace._cache_load().values()
    assert "Turn(" in repr(entry) and "Skipped(" in repr(entry)


@pytest.mark.parametrize("spoil", [
    lambda key, entry: [], lambda key, entry: "x", lambda key, entry: None,
    lambda key, entry: {key: 5}, lambda key, entry: {key: entry[:2]},
    lambda key, entry: {key: (entry[0], [5], {})},
    lambda key, entry: {key: (entry[0], [], {5: 1})},
    lambda key, entry: {key: (entry[0], None, {})},
    lambda key, entry: {key: (*entry[:2], [])},
    lambda key, entry: {key: (*entry[:2], {_SKIPPED: 1})}])
def test_a_cache_of_the_wrong_shape_costs_a_reparse_and_nothing_else(
        write_jsonl, tmp_path, monkeypatch, spoil):
    from adder.core import trace

    monkeypatch.setattr(trace, "CACHE_PATH", tmp_path / "cache")
    root = write_jsonl([_answer("a")])
    trace.load_sessions(root)
    [(key, entry)] = trace._cache_load().items()
    trace._cache_store(spoil(key, entry))
    [s] = trace.load_sessions(root, unknown={}).values()
    assert s.n_turns == 1


def test_two_sessions_in_one_file_keep_their_own_compactions(tmp_path):
    cut = {"type": "system", "subtype": "compact_boundary", "uuid": "b", "sessionId": "x"}
    p = _write(tmp_path, [_rec("m1", session="x"), _rec("m2", session="y"), cut,
                          _rec("m3", session="y"), _rec("m4", session="x")])
    assert [t.msg_id for t in iter_file(p) if t.compacted] == ["m4"]


def test_a_token_count_too_big_for_a_float_is_not_one():
    from adder.core.trace import _count

    assert _count(10 ** 400) == 0 and _count(7) == 7


def test_a_directory_is_searched_once_while_listed_once_is_in_force(tmp_path, monkeypatch):
    from adder.core import trace

    (tmp_path / "a.jsonl").write_text("")
    searched = []
    search = trace._search
    monkeypatch.setattr(trace, "_search", lambda r: searched.append(r) or search(r))
    with trace.listed_once():
        first = trace.transcripts(tmp_path)
        first.clear()                               # a caller's own list, to do as it likes
        assert len(trace.transcripts(tmp_path)) == 1
    assert len(searched) == 1
    (tmp_path / "b.jsonl").write_text("")
    assert len(trace.transcripts(tmp_path)) == 2
