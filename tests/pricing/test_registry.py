"""Resolving any model, from any provider, to something the cost model can use.

Two failure modes dominate this file, and they are opposites:

* Refusing to price a model that is perfectly well known, which is what the
  Claude-only table did to every other vendor.
* Pricing a model that is *not* known, off whatever nearby key happened to
  match. That one is worse: an unknown model reported as unknown is a caveat
  in the output, but an unknown model priced off a wildcard is a wrong number
  presented as a measurement.
"""

from __future__ import annotations

import json

import pytest

from adder.pricing import providers, registry
from adder.pricing.catalog import SCHEMA

OPUS, HAIKU, SONNET = "claude-opus-5", "claude-haiku-4-5", "claude-sonnet-5"


@pytest.fixture(autouse=True)
def _clean_registry_cache():
    """Resolution is memoized on the catalog layer sources; tests move those."""
    registry.reset_cache()
    yield
    registry.reset_cache()


class TestFirstPartyStillWins:
    def test_claude_resolves_from_the_hand_checked_table(self):
        s = registry.resolve(OPUS)
        assert s.first_party and s.verified
        assert (s.inp, s.out) == (5, 25)
        assert s.source == "first-party:prices.py"

    def test_the_intro_rate_still_expires(self, scheduled_intro):
        """Only the first-party layer has a time dimension, and it keeps it."""
        from datetime import date
        assert registry.rate(SONNET, date(2026, 8, 31)) == (2, 10)
        assert registry.rate(SONNET, date(2026, 9, 1)) == (3, 15)

    def test_per_model_cache_minimums_are_not_flattened_to_a_provider_default(self):
        """The minimum is model-scoped and NOT monotonic across generations.

        A provider-level default would quietly say 1024 for all of them and
        make every sub-4K delegation on Haiku look like it caches when it does
        not.
        """
        assert registry.cache_min("claude-opus-5") == 512
        assert registry.cache_min("claude-haiku-4-5") == 4096
        assert registry.cache_min("claude-opus-4-6") == 4096

    def test_the_context_suffix_and_dated_ids_still_resolve(self):
        assert registry.resolve("claude-opus-5[1m]").id == "claude-opus-5"
        assert registry.resolve("claude-haiku-4-5-20251001").id == "claude-haiku-4-5"

    def test_sonnet_4_6_never_resolves_as_sonnet_5(self):
        assert registry.resolve("claude-sonnet-4-6-20260101").id == "claude-sonnet-4-6"


class TestOtherProviders:
    @pytest.mark.parametrize("model", ["gpt-5", "gemini-3-flash", "deepseek-v4-pro"])
    def test_a_non_claude_model_prices_instead_of_raising(self, model):
        """The whole point: the Claude-only table raised `UnknownModel` here."""
        s = registry.resolve(model)
        assert s.priced and not s.first_party

    def test_a_vendor_prefixed_routing_slug_resolves(self):
        assert registry.resolve("anthropic/claude-opus-4.6").id == "claude-opus-4-6"

    def test_cache_economics_come_from_the_right_provider(self):
        """Anthropic pays a write premium; OpenAI does not. Same arithmetic,
        different provider, and the difference is not a rounding error."""
        claude = registry.resolve(OPUS)
        gpt = registry.resolve("gpt-5")
        assert claude.cache_write_rate() > claude.rate().inp     # 1.25x premium
        assert gpt.cache_write_rate() == pytest.approx(gpt.rate().inp)


class TestNoCacheIsPricedAsNoCache:
    def test_re_reads_cost_full_input_rate_when_there_is_no_cache(self):
        """The correction that matters most in a long session.

        Borrowing Anthropic's 0.10x for a provider with no cache understates
        the carry term tenfold, and carry is ~76% of spend on the measured
        transcripts. That is not a bad recommendation, it is one pointed the
        wrong way.
        """
        spec = registry.ModelSpec(id="m", org="Nobody", provider=providers.UNKNOWN,
                           inp=2.0, out=8.0, context=100_000)
        assert spec.cache_read_rate() == 2.0
        assert spec.cache_write_rate() == 2.0
        assert not spec.caches(1_000_000)

    def test_a_published_cache_rate_is_evidence_the_endpoint_caches(self):
        """Half the hosted open-weight endpoints have no provider entry but do
        publish a materially discounted cached-input price. Ignoring that
        overstates carry and refuses delegations that are in fact profitable.
        """
        s = registry.resolve("kimi-k2")
        assert s.provider.caches
        assert s.cache_read_rate() < s.rate().inp

    def test_a_cache_rate_equal_to_input_is_not_a_cache(self):
        """Some aggregators echo the input rate into the cache field."""
        prov = registry._sanity_checked_provider(
            providers.UNKNOWN, registry.Entry(key="k", id="k", inp=1.0, cache_read=1.0))
        assert not prov.caches


class TestWriteRateVersusStorageRate:
    def test_a_per_hour_storage_rate_is_not_used_as_a_write_rate(self):
        """The aggregator puts both in one field.

        Google's `cache_write` is per-million *per hour* of storage. For
        `gemini-3.7-flash` that was 0.0208 against an input rate of 0.75. Taken
        for a write rate it prices a cache write at 2.8% of input, a 36x
        understatement of the term that decides whether a token should enter
        the context at all. The figure moves with the snapshot; being storage
        does not.
        """
        s = registry.resolve("gemini-3.7-flash")
        assert 0 < s.cache_storage_abs == s.entry.cache_write < s.inp
        assert s.cache_write_abs is None
        assert s.cache_write_rate() == pytest.approx(s.rate().inp)

    def test_storage_is_kept_rather_than_discarded(self):
        """It is a real charge; it is just a different one."""
        assert registry.resolve("gemini-2.5-pro").cache_storage_abs == pytest.approx(0.375)


class TestFastMode:
    def test_a_cache_read_doubles_when_the_input_rate_doubles(self):
        """A cache read is a fraction *of the input rate*. Pricing reads at the
        standard rate while pricing output at the fast rate understated a
        fast-mode session by most of its carry term."""
        s = registry.resolve(OPUS)
        assert s.cache_read_rate(speed="fast") == pytest.approx(
            2 * s.cache_read_rate())
        assert s.cache_write_rate(speed="fast") == pytest.approx(
            2 * s.cache_write_rate())

    def test_a_model_without_fast_mode_refuses_rather_than_guessing(self):
        from adder.pricing.prices import UnsupportedSpeedError
        with pytest.raises(UnsupportedSpeedError):
            registry.resolve("gpt-5").rate(speed="fast")


class TestPrefixMatchingDoesNotInventPrices:
    def test_an_unknown_generation_does_not_match_a_floating_alias(self):
        """The bundled catalog holds `~openai/gpt-latest`, which normalizes to
        the bare key `gpt`. Under a plain `startswith` every unrecognised
        OpenAI id matched it and was silently priced at that alias's rate, with
        no warning, because resolution had *succeeded*.
        """
        assert not registry.is_known("gpt-9-turbo")
        assert not registry.is_known("gpt-77")

    def test_a_real_variant_still_resolves_to_its_own_record(self):
        assert registry.resolve("gpt-5-mini").id != registry.resolve("gpt-5").id

    def test_a_mid_token_match_is_rejected(self):
        """`gpt-5` is a prefix of the string `gpt-50` and not of the model."""
        assert not registry.is_known("gpt-50")

    def test_a_model_nobody_has_heard_of_is_unknown(self):
        assert not registry.is_known("frobnicator-7")
        with pytest.raises(registry.UnknownModelError):
            registry.resolve("frobnicator-7")

    def test_an_empty_id_is_unknown_rather_than_a_wildcard(self):
        with pytest.raises(registry.UnknownModelError):
            registry.resolve("")


class TestUnknownIsNotUnpriced:
    def test_a_known_model_with_no_published_price_refuses_to_invent_one(self,
                                                                        tmp_path,
                                                                        monkeypatch):
        cat = tmp_path / "cat.json"
        cat.write_text(json.dumps({
            "schema": SCHEMA, "provenance": {},
            "models": [{"key": "mystery-1", "id": "mystery-1", "org": "Nobody",
                        "context": 100_000}],
        }))
        monkeypatch.setenv("ADDER_CATALOG", str(cat))
        registry.reset_cache()
        assert registry.is_known("mystery-1")
        assert not registry.is_priced("mystery-1")
        with pytest.raises(registry.UnpricedModelError):
            registry.resolve("mystery-1").rate()


class TestFeasibilityGates:
    def test_an_unknown_context_window_does_not_pass_the_fits_gate(self):
        """A gate that passes because it does not know is not a gate."""
        spec = registry.ModelSpec(id="m", org="x", provider=providers.UNKNOWN, inp=1, out=1,
                           context=None)
        assert not spec.fits(1)

    def test_context_limit_reports_none_rather_than_infinity(self, tmp_path,
                                                             monkeypatch):
        cat = tmp_path / "cat.json"
        cat.write_text(json.dumps({
            "schema": SCHEMA, "provenance": {},
            "models": [{"key": "mystery-1", "id": "mystery-1", "inp": 1, "out": 2}],
        }))
        monkeypatch.setenv("ADDER_CATALOG", str(cat))
        registry.reset_cache()
        assert registry.context_limit("mystery-1") is None

    def test_a_prefix_under_the_minimum_does_not_cache(self):
        assert not registry.caches("claude-haiku-4-5", 4095)
        assert registry.caches("claude-haiku-4-5", 4096)


class TestCandidates:
    def test_candidates_are_cheapest_first_and_all_fit(self):
        got = registry.candidates(min_context=200_000)
        assert got, "the bundled catalog should hold something this large"
        assert all(s.fits(200_000) for s in got)
        rates = [s.inp for s in got]
        assert rates == sorted(rates)

    def test_caching_only_excludes_endpoints_with_no_prompt_cache(self):
        got = registry.candidates(min_context=100_000, caching_only=True)
        assert all(s.provider.caches for s in got)

    def test_cheapest_that_fits_respects_the_context_gate(self):
        s = registry.cheapest_that_fits(900_000)
        assert s is None or s.fits(900_000)


class TestProvenanceIsReportable:
    def test_every_spec_can_say_where_its_cache_rates_came_from(self):
        assert registry.resolve("gpt-5").rate_provenance == "published"
        assert "multiplier" in registry.resolve(OPUS).rate_provenance
        spec = registry.ModelSpec(id="m", org="x", provider=providers.UNKNOWN, inp=1, out=1)
        assert "no cache" in spec.rate_provenance


class TestCacheInvalidation:
    def test_pointing_at_a_new_catalog_is_seen(self, tmp_path, monkeypatch):
        """Resolution is memoized. Without keying on the layer sources, a test
        that writes a catalog file sees whatever the previous test loaded."""
        cat = tmp_path / "cat.json"
        cat.write_text(json.dumps({
            "schema": SCHEMA, "provenance": {},
            "models": [{"key": "only-me", "id": "only-me", "inp": 9, "out": 9}],
        }))
        monkeypatch.setenv("ADDER_CATALOG", str(cat))
        registry.reset_cache()
        assert registry.resolve("only-me").inp == 9
        assert not registry.is_known("gpt-5")      # replaced the whole stack


class TestFirstPartySkipsTheCatalogKey:
    def test_a_claude_model_resolves_without_building_the_key(self, monkeypatch):
        """The key calls `getcwd`; a replay resolves models over a million times."""
        registry.reset_cache()
        def boom():
            raise AssertionError("first-party lookup built the catalog key")
        monkeypatch.setattr(registry, "_cache_key", boom)
        assert registry.resolve("claude-opus-5-5[1m]").id == "claude-opus-5-5"
        registry.reset_cache()


# The `[1m]` context suffix on a model that resolves through the catalog.
#
# First-party ids stripped it before lookup, so `claude-opus-5-5[1m]` always
# resolved. A catalog id did not: the remainder `[1m]` passed the separator test
# in `_best_prefix` and then its `1` tripped the guard that rejects a new
# generation, so `claude-sonnet-4-5[1m]` was an unknown model and its turns were
# dropped from every total.
@pytest.mark.parametrize("model", ["claude-sonnet-4-5", "claude-opus-4-5", "claude-sonnet-4"])
def test_the_suffix_resolves_to_the_same_model(model):
    assert registry.resolve(f"{model}[1m]").id == registry.resolve(model).id


def test_a_digit_after_a_dash_is_still_a_new_generation():
    assert not registry.is_known("claude-opus-6")


def test_a_gateways_fast_slug_bills_the_fast_rate():
    from adder.pricing.registry import is_priced, resolve

    assert resolve("anthropic/claude-opus-5.6-fast").inp == 8
    assert not is_priced("anthropic/claude-sonnet-5.6-fast")


@pytest.mark.parametrize("name", [
    "RedHatAI/GLM-5.3-FP8-dynamic", "glm-5.3-exl2", "glm-5.3-autoround", "glm-5.3-oQ4",
    "glm-5.3-UD-IQ1_S", "glm-5.3-GGUF:Q4_K_M", "glm-5.3-abliterated", "gpt-4o-turbo",
    "deepseek-v3.1-maas",
    "o3-deep-research", "gpt-4o-realtime-preview", "gemini-3.7-flash-lite"])
def test_a_rebuild_or_a_sibling_product_takes_nobodys_price(name):
    from adder.pricing.registry import is_priced

    assert not is_priced(name)


def test_the_bundled_glm_does_not_reread_for_free():
    from adder.pricing.cost import Rates

    assert Rates.for_model("z-ai/glm-5.3").cache_read > 0


@pytest.mark.parametrize("name", ["kimi-k3-us", "glm-5.3-somethingnew", "o3-deep-research",
                                  "gpt-4o-realtime-preview", "deepseek-v4-pro:variant2",
                                  "deepseek-v3.1-maas"])
def test_an_ending_nobody_has_seen_is_not_the_model_before_it(name):
    assert not registry.is_known(name)


@pytest.mark.parametrize("name,model", [
    ("moonshotai/kimi-k2.7-code-instruct", "moonshotai/kimi-k2.7-code"),
    # A bare name is its maker's, with an effort or a date on it too.
    ("kimi-k3-high", "kimi-k3"), ("kimi-k3-20251231", "kimi-k3"),
    ("glm-5.2-thinking", "glm-5.2"),
    ("z-ai/glm-5.3[1m]", "z-ai/glm-5.3")])
def test_an_ending_that_never_changes_the_model_keeps_its_price(name, model):
    assert registry.resolve(name).inp == registry.resolve(model).inp


@pytest.mark.parametrize("name", ["claude-opus-5-6-mini", "claude-opus-5-60", "claude-opus-5-6-nvfp4",
                                  "claude-haiku-5-5-ultra", "claude-opus-5-6-deep-research",
                                  "claude-opus-5-6-search", "anthropic/claude-opus-5.6-search"])
def test_a_claude_name_with_an_unknown_ending_is_unpriced(name):
    assert not registry.is_known(name)


@pytest.mark.parametrize("name,model", [
    # The date begins with a 2, which `claude-fable-5-2` took for its own.
    ("claude-fable-5-20260609", "claude-fable-5"), ("claude-mythos-5-20260609", "claude-mythos-5"),
    ("claude-opus-5-6-20261101[1m]", "claude-opus-5-6"), ("claude-opus-5-6@default", "claude-opus-5-6"),
    ("claude-opus-5-6-high", "claude-opus-5-6"), ("claude-opus-4-6-thinking-32k", "claude-opus-4-6"),
    ("claude-haiku-4-5-20251001-v1:0", "claude-haiku-4-5")])
def test_a_dated_claude_name_is_that_model(name, model):
    assert registry.resolve(name).id == model


@pytest.mark.parametrize("name,listed", [
    ("gpt-3.5-turbo-instruct", "openai/gpt-3.5-turbo-instruct"),
    ("qwen3-vl-30b-a3b-thinking", "qwen/qwen3-vl-30b-a3b-thinking"),
    ("qwen3.5-plus-20260420", "qwen/qwen3.5-plus-20260420")])
def test_a_listed_model_keeps_its_ending_and_its_price(name, listed):
    got, want = registry.resolve(name), registry.resolve(listed)
    assert (got.inp, got.out) == (want.inp, want.out)


def test_the_command_for_a_self_hosted_model_has_every_flag_it_needs():
    """It was printed without them, and failed when pasted."""
    import re
    import subprocess
    import sys

    from adder.pricing.registry import how_to_price

    [line] = how_to_price(["glm-5.3-nvfp4"])
    said = set(re.findall(r"--[a-z-]+", line))
    usage = subprocess.run([sys.executable, "-m", "adder", "models", "local", "--help"],
                           capture_output=True, text=True, check=True).stdout.split("positional")[0]
    needed = set(re.findall(r"--[a-z-]+", re.sub(r"\[[^]]*\]", "", usage)))
    assert needed and said == needed


def test_fast_mode_with_no_rate_is_not_sent_to_the_catalog():
    """The label is not a model id, so an entry under it would never be read."""
    from adder.pricing.registry import FAST_MODE_ON, how_to_price

    for model in ("claude-sonnet-5-6", "glm-5.3-nvfp4"):
        [line] = how_to_price([FAST_MODE_ON + model])
        assert model in line and "refresh" not in line and "models local" not in line


@pytest.mark.parametrize("model", ["claude-opus-5@", "claude-x-@"])
def test_a_claude_id_with_an_empty_version_is_unknown(model):
    """It was looked up under its own name until Python ran out of stack."""
    from adder.pricing.registry import UnknownModelError, is_priced, resolve

    assert not is_priced(model)
    with pytest.raises(UnknownModelError):
        resolve(model)


@pytest.mark.parametrize("model", [
    "claude-opus-5@default:nitro:thinking", "claude-opus-5 :nitro", "claude-opus-5@default"])
def test_every_ending_comes_off_a_claude_id(model):
    from adder.pricing.registry import resolve

    assert resolve(model).inp == resolve("claude-opus-5").inp


def test_a_hint_that_is_part_of_a_catalog_id_stays_on_it():
    from adder.pricing.registry import resolve

    own = resolve("qwen/qwen-plus-2025-07-28:thinking")
    assert own.inp != resolve("qwen/qwen-plus-2025-07-28").inp
    assert resolve("qwen/qwen-plus-2025-07-28:thinking:nitro").inp == own.inp
