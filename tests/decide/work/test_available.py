"""Which models are offered, in what order, and why the rest are not."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from adder.decide.route.classify import Tier
from adder.decide.work.available import after, available, installed, models_of, ranked
from adder.decide.work.streams import RUNNERS

NAMES = ("best", "mid", "cheap", "wide", "weak", "chatty", "unrated")
PAIRS = [("pi", f"lab/{n}") for n in NAMES]


def names(options) -> list[str]:
    return [o.entry.key for o in options]


class TestRanked:
    def test_the_cheapest_that_clears_the_bar_comes_first(self, cat):
        options, _ = ranked(PAIRS, Tier.T1, cat=cat)
        assert names(options)[0] == "cheap" and "weak" not in names(options)

    def test_hard_work_asks_for_a_better_model_than_easy_work(self, cat):
        easy, hard = (names(ranked(PAIRS, t, cat=cat)[0]) for t in (Tier.T0, Tier.T3))
        assert "cheap" in easy and "cheap" not in hard and "best" in hard

    def test_a_chat_rating_is_not_set_against_a_coding_one(self, cat):
        """It put 12B models first for code: most of a gateway's list has only that rating."""
        more = [*PAIRS, *[("pi", f"lab/chat{i}") for i in range(9)]]
        for i in range(9):
            cat.add(replace(cat.get("lab/chatty"), key=f"chat{i}", id=f"lab/chat{i}"))
        options, out = ranked(more, Tier.T0, cat=cat)
        assert not [n for n in names(options) if n.startswith("chat")]
        assert any("lab/chatty" in x and "webdev" in x for x in out)

    def test_every_model_left_out_says_why(self, cat):
        options, out = ranked([*PAIRS, ("pi", "nobody/knows")], Tier.T1, cat=cat)
        assert len(options) + len(out) == len(PAIRS) + 1
        assert any("unrated" in x and "no Arena rating" in x for x in out)
        assert any("nobody/knows" in x and "no price" in x for x in out)

    def test_one_model_needs_no_yardstick(self, cat):
        (only,), _ = ranked([("pi", "lab/mid")], Tier.T3, cat=cat)
        assert only.p_fail == 0.0

    def test_no_claude_model_is_needed(self, cat, monkeypatch):
        monkeypatch.setenv("ADDER_MODEL", "a-model-nobody-lists")
        assert ranked(PAIRS, Tier.T1, cat=cat)[0]


class TestAfter:
    def test_a_better_model_then_the_best(self, cat):
        options, _ = ranked(PAIRS, Tier.T1, cat=cat)
        first = options[0]
        second = after(options, [first], full=False, last=False)
        assert second.p_loss < first.p_loss
        assert after(options, [first], full=False, last=True).entry.key == "best"

    def test_out_of_room_means_a_bigger_window(self, cat):
        options, _ = ranked(PAIRS, Tier.T1, cat=cat)
        assert after(options, [options[0]], full=True, last=False).entry.key == "wide"

    def test_with_nothing_better_the_best_of_the_rest(self, cat):
        options, _ = ranked(PAIRS, Tier.T1, cat=cat)
        best = next(o for o in options if o.entry.key == "best")
        rest = after(options, [best], full=False, last=False)
        assert rest.entry.key == "mid"
        assert after([best], [best], full=False, last=False) is None


class TestAvailable:
    def test_an_agent_is_asked_for_its_models(self, pi):
        assert models_of(RUNNERS["pi"]) == [f"lab/{n}" for n in NAMES]
        assert [r.name for r in installed()] == ["pi"]

    def test_named_models_replace_the_list(self, pi, cat):
        pairs, lost = available(installed(), "best, pi:lab/mid", cat)
        assert sorted(pairs) == [("pi", "lab/best"), ("pi", "lab/mid")] and lost == []

    def test_a_model_for_an_agent_that_is_not_here_is_reported(self, pi, cat):
        pairs, lost = available(installed(), "goose:lab/mid,pi:lab/best", cat)
        assert pairs == [("pi", "lab/best")] and lost == ["goose:lab/mid"]

    def test_a_tag_is_not_an_agent(self, pi, cat):
        pairs, _ = available(installed(), "qwen3-coder:30b", cat)
        assert pairs == [("pi", "qwen3-coder:30b")]

    def test_codex_uses_the_list_its_server_sent(self, isolated_home):
        f = Path.home() / ".codex" / "models_cache.json"
        assert models_of(RUNNERS["codex"]) == []
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"models": [{"slug": "a", "visibility": "list"},
                                            {"slug": "b", "visibility": "hide"}]}))
        assert models_of(RUNNERS["codex"]) == ["a"]
