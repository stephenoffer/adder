"""Hosts of one model, ranked by a session's bill and not by list price."""

from __future__ import annotations

import json

import pytest

from adder.pricing import hosts, registry
from adder.pricing.catalog import Entry, Tier
from adder.pricing.hosts import Host, Session
from adder.pricing.sources import FetchFailedError, parse_hosts, parse_offers


def host(tag, inp, out, read=None, *, context=1_000_000, quant="fp8", **kw) -> Host:
    return Host(tag, Entry(key="m", id="v/m", inp=inp, out=out, cache_read=read,
                           context=context, **kw), quant)


CHEAP_LIST = host("cheap/fp8", 0.30, 1.0)                   # no cached rate
CHEAP_SESSION = host("cached/fp8", 0.60, 1.0, 0.06)
S = Session(context=100_000, turns=2, growth=1_000, out=500, hit=1.0)


class TestSessionCost:
    def test_by_hand(self):
        # Turn 1 writes 100,000 at 0.60. Turn 2 reads them at 0.06, adds 1,000.
        want = (100_000 * 0.60 + 100_000 * 0.06 + 1_000 * 0.60 + 2 * 500 * 1.0) / 1e6
        assert hosts.session_cost(CHEAP_SESSION.entry, S) == pytest.approx(want)

    def test_a_host_with_no_cached_rate_bills_every_turn_in_full(self):
        want = (201_000 * 0.30 + 1_000 * 1.0) / 1e6
        assert hosts.session_cost(CHEAP_LIST.entry, S) == pytest.approx(want)

    def test_a_write_premium_is_charged_and_a_storage_price_is_not(self):
        plain = hosts.session_cost(CHEAP_SESSION.entry, S)
        storage = host("a", 0.60, 1.0, 0.06, cache_write=0.02)
        premium = host("b", 0.60, 1.0, 0.06, cache_write=0.75)
        assert hosts.session_cost(storage.entry, S) == plain
        assert hosts.session_cost(premium.entry, S) == pytest.approx(
            plain + 101_000 * 0.15 / 1e6)

    def test_a_long_prompt_tier_is_charged_on_the_turns_that_cross_it(self):
        tiered = host("t", 0.60, 1.0, 0.06, tiers=(Tier(100_500, 1.20, 2.0, 0.12, None),))
        want = (100_000 * 0.60 + 500 * 1.0
                + 100_000 * 0.12 + 1_000 * 1.20 + 500 * 2.0) / 1e6
        assert hosts.session_cost(tiered.entry, S) == pytest.approx(want)

    def test_a_session_that_outgrows_the_window_has_no_price(self):
        assert hosts.session_cost(host("x", 1, 1, context=101_499).entry, S) is None
        assert hosts.session_cost(host("x", 1, 1, context=101_500).entry, S) is not None


class TestRank:
    def test_the_lowest_list_price_is_not_the_cheapest_session(self):
        ok, _ = hosts.rank([CHEAP_LIST, CHEAP_SESSION], Session(turns=50))
        assert [r.host.tag for r in ok] == ["cached/fp8", "cheap/fp8"]
        # And moved between hosts on every turn, the order reverses.
        assert ok[0].cold > ok[1].cold

    def test_undeclared_precision_does_not_pass_a_floor(self):
        ok, out = hosts.rank([host("a", 1, 1, quant=""), host("b", 1, 1, quant="int4"),
                              host("c", 1, 1, quant="fp8")], S, min_bits=8)
        assert [r.host.tag for r in ok] == ["c"]
        assert {h.tag for h, _ in out} == {"a", "b"}

    def test_the_flip_is_where_the_order_really_changes(self):
        both, s = [CHEAP_LIST, CHEAP_SESSION], Session(turns=50)
        share, other = hosts.flips_at(both, s)
        assert other.tag == "cheap/fp8"

        def first(hit):
            ok, _ = hosts.rank(both, Session(turns=50, hit=hit))
            return ok[0].host.tag
        assert first(share) == "cheap/fp8" and first(share + 0.05) == "cached/fp8"

    def test_no_flip_when_one_host_wins_on_everything(self):
        assert hosts.flips_at([CHEAP_SESSION, host("dear", 2, 2, 1)], S) is None

    def test_two_offers_under_one_tag_can_tie(self):
        twin = Host("cheap/fp8", CHEAP_LIST.entry, "fp8", 99.0)
        assert hosts.flips_at([CHEAP_SESSION, CHEAP_LIST, twin], Session(turns=50)) is not None


class TestTheFile:
    def test_a_second_model_does_not_drop_the_first(self, tmp_path):
        p = tmp_path / "hosts.json"
        hosts.save("v/a", [CHEAP_LIST], "2026-12-01", p)
        hosts.save("v/b", [CHEAP_SESSION], "2026-12-02", p)
        assert hosts.load("v/a", p) == ([CHEAP_LIST], "2026-12-01")
        assert [f.name for f in tmp_path.iterdir()] == ["hosts.json"]

    @pytest.mark.parametrize("text", ["", "[]", "{bad", '{"schema": 1, "models": {"v/a": 3}}',
                                      '{"schema": 1, "models": {"v/a": {"hosts": [1]}}}'])
    def test_a_damaged_file_is_no_hosts(self, tmp_path, text):
        p = tmp_path / "hosts.json"
        p.write_text(text)
        assert hosts.load("v/a", p) == ([], "")


def test_an_endpoint_listing_parses():
    mid, got = parse_hosts(json.dumps({"data": {"id": "v/m", "endpoints": [
        {"tag": "acme/fp8", "provider_name": "Acme", "context_length": 262_144,
         "quantization": "fp8", "uptime_last_1d": 99.5,
         "pricing": {"prompt": "0.0000006", "completion": "0.000002",
                     "input_cache_read": "0.00000006"}},
        {"tag": "quiet", "quantization": "unknown", "pricing": {}},
        {"provider_name": "no tag, so nothing can route to it"}]}}))
    assert mid == "v/m"
    assert [(h.tag, h.bits, h.entry.inp, h.entry.cache_read) for h in got] == [
        ("acme/fp8", 8, 0.6, 0.06), ("quiet", None, None, None)]
    with pytest.raises(FetchFailedError):
        parse_hosts('{"error": "no such model"}')


def _capture(**models):
    """A models.dev payload: one Groq, one Bedrock and one Moonshot model."""
    def row(inp, out, of, **cost):
        return {"tool_call": True, "canonical_model_id": of, "limit": {"context": 200_000},
                "cost": {"input": inp, "output": out, **cost}}

    return {
        "groq": {"models": {"openai/gpt-oss-120b": row(0.33, 0.71, "openai/gpt-oss-120b"),
                            "free-trial": row(0, 0, "x/free-trial")}},
        "amazon-bedrock": {"models": {
            "us.anthropic.claude-opus-5-6": row(
                4.4, 22, "anthropic/claude-opus-5-6", cache_read=0.22, cache_write=5.5),
            "global.anthropic.claude-opus-5-6": row(
                4, 20, "anthropic/claude-opus-5-6", cache_read=0.2, cache_write=5)}},
        "moonshotai": {"models": {"kimi-k3": row(3, 15, "moonshotai/kimi-k3", cache_read=0.3)}},
        "some-reseller": {"models": {"kimi-k3": row(9, 9, "moonshotai/kimi-k3")}},
    }


@pytest.fixture
def offered(tmp_path, monkeypatch):
    """Prices from the capture above, over a catalog with a cheaper gateway row."""
    monkeypatch.setenv("ADDER_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "catalog.json").write_text(json.dumps({"schema": 1, "models": [
        {"key": "gpt-oss-120b", "id": "openai/gpt-oss-120b", "org": "OpenAI",
         "inp": 0.09, "out": 0.36, "sources": ["openrouter"]},
        {"key": "kimi-k3", "id": "moonshotai/kimi-k3", "org": "MoonshotAI",
         "inp": 0.19, "out": 15.9, "sources": ["openrouter"]}]}))
    hosts.save_offers(parse_offers(json.dumps(_capture())), "2099-01-01T00:00:00+00:00")
    registry.reset_cache()
    yield
    registry.reset_cache()


@pytest.mark.parametrize("model,inp", [
    ("groq/openai/gpt-oss-120b", 0.33),
    ("openai/gpt-oss-120b", 0.09),              # a gateway's own id
    ("moonshotai/kimi-k3", 0.19),
    ("kimi-k3", 3),                             # bare: bought from the maker
    ("us.anthropic.claude-opus-5-6-v1:0", 4.4),
    ("bedrock/us.anthropic.claude-opus-5-6", 4.4),
    ("bedrock/us-east-1/us.anthropic.claude-opus-5-6", 4.4),
    ("global.anthropic.claude-opus-5-6-v1:0", 4),
    ("claude-opus-5-6@default", 4),
    ("vertex_ai/claude-opus-5-6@20261101", 4),
    ("databricks-claude-opus-5-6", 4),
])
def test_an_id_that_names_its_provider_gets_that_providers_price(offered, model, inp):
    spec = registry.resolve(model)
    assert spec.inp == inp
    assert registry.resolve(spec.id).inp == inp, "the id must lead back to the same price"


def test_a_regional_claude_keeps_claudes_cache_rules(offered):
    spec = registry.resolve("us.anthropic.claude-opus-5-6-v1:0")
    assert spec.org == "Anthropic" and spec.caches(10_000)
    assert spec.cache_read_rate() == 0.22
    assert spec.cache_write_rate("5m") == 5.5
    assert spec.cache_write_rate("1h") == pytest.approx(8.8)


def test_no_cached_price_on_the_providers_list_means_no_discount(offered):
    assert registry.resolve("groq/openai/gpt-oss-120b").cache_read_rate() == 0.33


def test_a_self_hosted_model_borrows_nobodys_price(offered):
    assert not registry.is_priced("vllm/openai/gpt-oss-120b")


def test_offers_keep_known_providers_and_real_prices():
    got = parse_offers(json.dumps(_capture()))
    assert set(got) == {"groq", "amazon-bedrock", "moonshotai"}
    assert set(got["groq"]) == {"openai/gpt-oss-120b"}
    with pytest.raises(FetchFailedError):
        parse_offers("{}")


def test_a_price_the_two_lists_disagree_on_is_dropped():
    second = {"groq/openai/gpt-oss-120b": {"input_cost_per_token": 1.5e-07,
                                           "output_cost_per_token": 7.1e-07},
              "moonshot/kimi-k3": {"input_cost_per_token": 3e-06,
                                   "output_cost_per_token": 1.5e-05}}
    got = parse_offers(json.dumps(_capture()), json.dumps(second))
    assert "groq" not in got
    assert "kimi-k3" in got["moonshotai"]


def test_interruptible_capacity_is_priced_but_never_ranked():
    offers = hosts.Offers({"providers": {"fireworks-ai": {
        "accounts/fireworks/routers/kimi-k3-spot": {"inp": 1.5, "out": 7.5, "of": "m/kimi-k3"},
        "accounts/fireworks/models/kimi-k3": {"inp": 3, "out": 15, "of": "m/kimi-k3"}}}})
    assert [h.entry.inp for h in offers.of("kimi-k3")] == [3]
    assert offers.find("fireworks_ai/accounts/fireworks/routers/kimi-k3-spot")[1].inp == 1.5


def test_an_older_refresh_does_not_hide_a_newer_snapshot(offered, monkeypatch, tmp_path):
    shipped = hosts.save_offers({"groq": {"m": {"inp": 1, "out": 1}}},
                                "2099-06-01T00:00:00+00:00", tmp_path / "offers.json")
    monkeypatch.setattr(hosts, "BUNDLED_OFFERS", shipped)
    assert hosts.load_offers().fetched_at.startswith("2099-06")


def test_every_bundled_price_is_what_a_log_from_that_provider_gets(monkeypatch, tmp_path):
    monkeypatch.setenv("ADDER_HOME", str(tmp_path))
    raw = json.loads(hosts.BUNDLED_OFFERS.read_text())["providers"]
    for name, rows in raw.items():
        for mid, row in rows.items():
            spec = registry.resolve(registry.sold_by(hosts.PROVIDERS[name][0], mid))
            assert (spec.inp, spec.out) == (row["inp"], row["out"]), (name, mid)


@pytest.mark.parametrize("model,inp", [
    ("kimi-k3[1m]", 3),
    ("groq/openai/gpt-oss-120b[1m]", 0.33),
    ("us.anthropic.claude-opus-5-6-v1:0[1m]", 4.4),
])
def test_the_long_context_suffix_keeps_the_providers_price(offered, model, inp):
    assert registry.resolve(model).inp == inp


@pytest.mark.parametrize("model", [
    "jp.anthropic.claude-opus-5-6-v1:0",        # a region with no row
    "azure/us-gov/gpt-oss-120b",
    "bedrock/eu-west-2/openai.gpt-oss-120b",
    "bedrock/eu-central-1/anthropic.claude-opus-5-6",
    "cerebras/gpt-oss-120b",                    # a provider with no row for it
    "openai/gpt-oss-120b:batch",
    "moonshotai-direct/kimi-k9",
])
def test_an_unknown_offer_is_unpriced_not_borrowed(offered, model):
    assert not registry.is_priced(model)


def test_an_offer_only_litellm_lists_is_added_and_says_so():
    row = {"mode": "chat", "supports_function_calling": True, "input_cost_per_token": 2e-06,
           "output_cost_per_token": 8e-06, "input_cost_per_token_above_200k_tokens": 4e-06,
           "output_cost_per_token_above_200k_tokens": 1.6e-05,
           "cache_creation_input_token_cost_above_200k_tokens": 5e-06}
    got = parse_offers(json.dumps(_capture()), json.dumps({
        "groq/only-here": row, "groq/openai/gpt-oss-120b": {**row},   # disputed, so gone
        "groq/an-embedder": {**row, "mode": "embedding"},
        "jp.anthropic.claude-opus-5-6": {**row, "litellm_provider": "bedrock_converse"},
        "deepseek/x": row}))
    assert "openai/gpt-oss-120b" not in got.get("groq", {})
    assert "deepseek" not in got
    jp = got["amazon-bedrock"]["jp.anthropic.claude-opus-5-6"]
    assert (jp["inp"], jp["out"], jp["src"]) == (2, 8, "litellm")
    assert jp["tiers"] == [{"over": 200_000, "inp": 4, "out": 16, "cache_write": 5}]


def test_a_bedrock_price_is_checked_against_its_own_row_first():
    def row(inp, out):
        return {"input_cost_per_token": inp / 1e6, "output_cost_per_token": out / 1e6}
    got = parse_offers(json.dumps(_capture()), json.dumps({
        "us.anthropic.claude-opus-5-6": row(4, 20),
        "bedrock_mantle/us.anthropic.claude-opus-5-6": row(4.4, 22)}))
    assert "us.anthropic.claude-opus-5-6" not in got["amazon-bedrock"]


def test_missing_long_prompt_rates_come_from_the_second_list():
    got = parse_offers(json.dumps(_capture()), json.dumps({"moonshot/kimi-k3": {
        "input_cost_per_token": 3e-06, "output_cost_per_token": 1.5e-05,
        "input_cost_per_token_above_200k_tokens": 6e-06}}))
    assert got["moonshotai"]["kimi-k3"]["tiers"] == [{"over": 200_000, "inp": 6}]


def test_a_tiers_missing_cached_rate_comes_from_the_second_list():
    capture = {"azure": {"models": {"m": {"tool_call": True, "cost": {
        "input": 30, "output": 180, "tiers": [
            {"input": 60, "output": 270, "tier": {"type": "context", "size": 272_000}}]}}}}}
    got = parse_offers(json.dumps(capture), json.dumps({"azure/m": {
        "input_cost_per_token": 3e-05, "output_cost_per_token": 1.8e-04,
        "cache_read_input_token_cost": 3e-06, "input_cost_per_token_above_272k_tokens": 6e-05,
        "cache_read_input_token_cost_above_272k_tokens": 6e-06}}))
    assert got["azure"]["m"]["tiers"] == [
        {"over": 272_000, "inp": 60, "out": 270, "cache_read": 6}]


def test_a_log_naming_google_does_not_get_a_gateways_price(offered):
    assert registry.sold_by("google", "gemini-unlisted") == "google-direct/gemini-unlisted"
    assert not registry.is_priced("google-direct/gemini-unlisted")


@pytest.mark.parametrize("text", ["[]", '{"schema": 1, "models": ["x"]}',
                                  '{"schema": 1, "models": {"a": 1}}'])
def test_a_malformed_price_file_does_not_stop_pricing(offered, monkeypatch, tmp_path, text):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".adder").mkdir()
    (tmp_path / ".adder" / "catalog.json").write_text(text)
    registry.reset_cache()
    assert registry.resolve("kimi-k3").inp == 3


@pytest.mark.parametrize("model,inp", [
    ("arn:aws:bedrock:us-east-1:1:inference-profile/us.anthropic.claude-opus-5-6", 4.4),
    ("vertex_ai/claude-sonnet-4-5@20250929", 3),        # in the catalog, not in prices.py
])
def test_other_spellings_of_a_clouds_claude(offered, model, inp):
    assert registry.resolve(model).inp == inp


def test_an_unlisted_fast_claude_is_not_the_standard_price(offered):
    assert not registry.is_priced("databricks-claude-opus-5-6-fast")


def test_your_own_price_beats_the_lists(offered, monkeypatch, tmp_path):
    """The recipe in docs/providers.md."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".adder").mkdir()
    (tmp_path / ".adder" / "catalog.json").write_text(json.dumps({"schema": 1, "models": [
        {"key": k, "id": k, "inp": p, "out": 1} for k, p in
        (("groq/my-model", 0.2), ("groq/openai/gpt-oss-120b", 0.01), ("kimi-k3", 0.02))]}))
    registry.reset_cache()
    assert registry.resolve("groq/my-model").inp == 0.2
    assert registry.resolve("groq/openai/gpt-oss-120b").inp == 0.01
    assert registry.resolve("kimi-k3").inp == 0.02
    assert registry.resolve("openai/gpt-oss-120b").inp == 0.09, "one seller's price only"
    assert registry.is_priced("gemini-3.7-flash"), "the rest of the catalog is still there"


def test_a_dated_release_does_not_take_the_undated_price(offered, tmp_path):
    (tmp_path / "home" / "catalog.json").write_text(json.dumps({"schema": 1, "models": [
        {"key": "m", "id": "x/m", "inp": 2.5, "out": 10},
        {"key": "m-2024-05-13", "id": "x/m-2024-05-13", "inp": 5, "out": 15,
         "aliases": ["m-2024-05-13"]}]}))
    hosts.save_offers({"azure": {"m": {"inp": 2.5, "out": 10}}}, "2099-01-01T00:00:00+00:00")
    registry.reset_cache()
    assert registry.resolve("azure/m").inp == 2.5
    assert not registry.is_priced("azure/m-2024-05-13")


def test_a_makers_list_does_not_price_another_labs_model():
    offers = hosts.Offers({"providers": {"minimax": {
        "DeepSeek-Flash": {"inp": 0.15, "out": 0.6, "of": "deepseek/deepseek-flash"},
        "MiniMax-M3": {"inp": 0.3, "out": 1.2, "of": "minimax/minimax-m3"}}}})
    assert offers.maker("deepseek-flash") is None
    assert offers.maker("minimax-m3")[0] == "minimax"


@pytest.mark.parametrize("model", [
    {"limit": "x"}, {"cost": {"input": 1, "output": 2, "tiers": [{"tier": "x"}]}},
    {"cost": {"input": 1, "output": 2, "tiers": 5}},
    {"cost": {"input": 1, "output": 2, "tiers": [{"tier": {"type": "context"}}]}},
])
def test_a_malformed_offer_does_not_stop_a_refresh(model):
    row = {"tool_call": True, "cost": {"input": 1, "output": 2}, **model}
    got = parse_offers(json.dumps({"groq": {"models": {"m": row}}, "azure": 3}), "[]")
    assert got["groq"]["m"]["inp"] == 1


def test_a_missing_cached_rate_comes_from_the_second_list():
    second = {"groq/openai/gpt-oss-120b": {
        "input_cost_per_token": 3.3e-07, "output_cost_per_token": 7.1e-07,
        "cache_read_input_token_cost": 1.65e-07}}
    got = parse_offers(json.dumps(_capture()), json.dumps(second))
    assert got["groq"]["openai/gpt-oss-120b"]["cache_read"] == pytest.approx(0.165)


def test_a_pinned_catalog_is_the_only_price_source(offered, monkeypatch, tmp_path):
    cat = tmp_path / "pinned.json"
    cat.write_text('{"schema": 1, "models": []}')
    monkeypatch.setenv("ADDER_CATALOG", str(cat))
    assert not registry.is_priced("groq/openai/gpt-oss-120b")
    assert not registry.is_priced("kimi-k3")


def test_an_empty_answer_never_replaces_the_offers(monkeypatch, tmp_path, capsys):
    from adder.decide.route import models
    from adder.pricing import sources

    with pytest.raises(FetchFailedError):
        parse_offers('{"openai": {"models": {}}}')
    # One price out of 2,424 is a truncated list, however well formed.
    monkeypatch.setattr(sources, "fetch_offers", lambda *a, **k: (
        {"openai": {"m": {"inp": 1, "out": 2}}}, "2099-01-01T00:00:00+00:00"))
    monkeypatch.setattr(hosts, "save_offers", lambda *a, **k: pytest.fail("saved"))
    assert "FAIL" in models._refresh_offers({}, 1)


def test_an_empty_saved_list_does_not_outrank_the_bundled_one(monkeypatch, tmp_path):
    p = tmp_path / "offers.json"
    p.write_text(json.dumps({"schema": hosts.SCHEMA, "fetched_at": "2099-01-01", "providers": {}}))
    monkeypatch.setattr(hosts, "offers_path", lambda: p)
    assert hosts.load_offers().find("groq/openai/gpt-oss-120b") is not None


@pytest.mark.parametrize("providers", [{}, {"openai": None}, {"openai": {}}, ["x"],
                                       {"openai": {"o3": None}}, {"openai": {"o3": {}}}])
def test_a_newer_list_with_no_price_in_it_does_not_win(tmp_path, monkeypatch, providers):
    import json
    monkeypatch.setenv("ADDER_HOME", str(tmp_path))
    (tmp_path / "offers.json").write_text(json.dumps(
        {"schema": 1, "fetched_at": "2099-01-01T00:00:00+00:00", "providers": providers}))
    assert hosts.load_offers().maker("kimi-k3") is not None
