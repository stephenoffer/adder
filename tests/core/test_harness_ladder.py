"""The dispatch ladder a vendor-pinned harness can actually reach.

On Codex or Gemini CLI the shipped Claude ladder names models that cannot be
dispatched, and the fix used to be a setting written by hand with model ids
looked up elsewhere. `vendor_ladder` derives it. These tests check the
properties that make it a ladder, not which ids it picks, because the ids move
every time the catalog is refreshed.
"""

from __future__ import annotations

import pytest

from adder.core import harness, settings
from adder.pricing.registry import provider_for, rate


def _price(model: str) -> float:
    return rate(model).inp


@pytest.mark.parametrize("name,org", [("codex", "openai"), ("gemini-cli", "google")])
class TestVendorLadder:
    def test_every_rung_is_the_pinned_vendor(self, name, org):
        got = harness.vendor_ladder(harness.get(name), "")
        assert got is not None and set(got) == {"T0", "T1", "T2", "T3"}
        assert {provider_for(m).name for m in got.values()} == {org}

    def test_climbing_never_gets_cheaper(self, name, org):
        got = harness.vendor_ladder(harness.get(name), "")
        prices = [_price(got[r]) for r in ("T0", "T1", "T2", "T3")]
        assert prices == sorted(prices)


class TestAnchor:
    def test_the_top_rung_is_the_model_you_run(self):
        got = harness.vendor_ladder(harness.get("codex"), "gpt-5.3-codex")
        assert got["T2"] == got["T3"] == "gpt-5.3-codex"
        assert _price(got["T0"]) < _price("gpt-5.3-codex")

    def test_an_anchor_from_another_vendor_is_ignored(self):
        got = harness.vendor_ladder(harness.get("codex"), "claude-opus-5")
        assert provider_for(got["T2"]).name == "openai"


class TestWhereItApplies:
    def test_claude_code_keeps_the_shipped_ladder(self):
        assert harness.vendor_ladder(harness.get("claude-code"), "") is None

    def test_a_harness_that_pins_nothing_is_left_alone(self):
        assert harness.vendor_ladder(harness.get("opencode"), "") is None

    def test_classify_uses_it_on_codex(self, isolated_home, monkeypatch):
        from adder.decide.route.classify import ladder, ladder_mismatch

        monkeypatch.setenv("ADDER_HARNESS", "codex")
        assert {provider_for(m).name for m in ladder().values()} == {"openai"}
        assert ladder_mismatch() == []

    def test_a_partial_override_keeps_vendor_rungs(self, isolated_home, monkeypatch):
        from adder.decide.route.classify import ladder

        monkeypatch.setenv("ADDER_HARNESS", "codex")
        monkeypatch.setenv("ADDER_LADDER", "T0=gpt-5-nano")
        got = ladder()
        assert got["T0"] == "gpt-5-nano"
        assert provider_for(got["T2"]).name == "openai"

    def test_the_subagent_estimate_is_priced_on_the_vendor(self, isolated_home,
                                                           monkeypatch):
        monkeypatch.setenv("ADDER_HARNESS", "codex")
        assert provider_for(settings.sub_model()).name == "openai"


class TestAHarnessThatPinsNothing:
    """The vendor comes from the model in use, because the harness names none."""

    def _ladder(self, model, name="opencode"):
        return harness.vendor_ladder(harness.get(name), model)

    def test_the_rungs_come_from_the_models_own_vendor(self):
        got = self._ladder("deepseek-v4-pro")
        assert got["T2"] == "deepseek-v4-pro"
        assert {provider_for(m).name for m in got.values()} == {"deepseek"}

    def test_a_gateway_slug_opens_every_vendor_and_keeps_slugs(self):
        got = self._ladder("deepseek/deepseek-v4-pro")
        assert all("/" in m for m in got.values())
        prices = [_price(got[r]) for r in ("T0", "T1", "T2", "T3")]
        assert prices == sorted(prices)

    @pytest.mark.parametrize("model", ["claude-opus-5-6", "no-such-model", ""])
    def test_otherwise_the_shipped_ladder_stands(self, model):
        assert self._ladder(model) is None


class TestClaudeCodeThroughOpenRouter:
    @pytest.mark.parametrize("url,org", [
        ("https://openrouter.ai/api", ""),
        ("https://eu.openrouter.ai/api", ""),
        ("https://openrouter.ai.evil.example/api", "anthropic"),
        ("https://proxy.corp.example/anthropic", "anthropic"),   # still only sells Claude
        ("", "anthropic")])
    def test_the_main_session_is_pinned_unless_openrouter_serves_it(
            self, url, org, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        assert harness.get("claude-code").main_session_org == org


def test_a_model_on_your_own_machine_is_every_rung(isolated_home, monkeypatch, tmp_path):
    """Its endpoint serves one model. The hosted ladder names three it does not."""
    import json

    from adder.pricing import registry

    monkeypatch.chdir(tmp_path)
    oc = harness.get("opencode")
    assert harness.vendor_ladder(oc, "vllm/openai/gpt-oss-120b") is None     # no price yet
    (tmp_path / ".adder").mkdir()
    (tmp_path / ".adder" / "catalog.json").write_text(json.dumps({"schema": 1, "models": [
        {"key": "local/gpt-oss-120b", "id": "vllm/openai/gpt-oss-120b",
         "inp": 0.1, "out": 5.0, "context": 131_072}]}))
    registry.reset_cache()
    harness._vendor_ladder.cache_clear()       # memoised for the life of one command
    assert set(harness.vendor_ladder(oc, "vllm/openai/gpt-oss-120b").values()) == {
        "vllm/openai/gpt-oss-120b"}
    registry.reset_cache()
    harness._vendor_ladder.cache_clear()
