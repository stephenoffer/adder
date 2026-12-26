"""`adder hosts`: reads a saved list, never fetches one."""

from __future__ import annotations

import json

import pytest

from adder.decide.route.hosts import litellm_config, main, routing_block
from adder.pricing import hosts, registry
from adder.pricing.catalog import Entry
from adder.pricing.hosts import Host

ARGS = ["v/m", "--context", "100000", "--remaining", "50"]


def host(tag, inp, out, read=None, *, context=1_000_000) -> Host:
    return Host(tag, Entry(key="m", id="v/m", inp=inp, out=out, cache_read=read,
                           context=context), "fp8")


CHEAP_LIST = host("cheap/fp8", 0.30, 1.0)                   # no cached rate
CHEAP_SESSION = host("cached/fp8", 0.60, 1.0, 0.06)


@pytest.fixture
def saved(isolated_home, monkeypatch, tmp_path):
    monkeypatch.setenv("ADDER_HOME", str(tmp_path / "cache"))
    hosts.save("v/m", [CHEAP_LIST, CHEAP_SESSION, host("tiny", 0.1, 0.1, context=8_000)],
               "2026-12-24T00:00:00+00:00")


def test_json_names_the_winner_and_the_block_to_route_to_it(saved, capsys):
    assert main([*ARGS, "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert [h["tag"] for h in d["hosts"]] == ["cached/fp8", "cheap/fp8"]
    assert d["routing"]["provider"]["order"] == ["cached/fp8", "cheap/fp8"]
    assert [r["tag"] for r in d["ruled_out"]] == ["tiny"]


def test_text_says_what_the_list_price_hides(saved, capsys):
    assert main(ARGS) == 0
    assert "lowest input price is cheap/fp8" in capsys.readouterr().out


def test_no_saved_hosts_says_how_to_fetch_them(saved, capsys):
    assert main(["v/other"]) == 2
    assert "refresh --hosts v/other" in capsys.readouterr().err


def test_no_host_fits_is_a_failure(saved, capsys):
    assert main(["v/m", "--context", "5000000", "--remaining", "5"]) == 1


def test_the_fallback_is_a_different_company():
    ranked, _ = hosts.rank([host("a/fp8", 1, 1), host("a/turbo", 2, 2), host("b", 3, 3)],
                           hosts.Session())
    assert routing_block(ranked)["provider"]["order"] == ["a/fp8", "b"]


def test_a_provider_sold_direct_is_ranked_and_named_for_litellm(saved, capsys):
    hosts.save_offers({"groq": {"Kimi-K3": {"inp": 0.01, "out": 0.01, "cache_read": 0.001,
                                            "context": 1_000_000, "of": "moonshotai/kimi-k3"}}},
                      "2099-01-01T00:00:00+00:00")
    registry.reset_cache()
    try:
        assert main(["moonshotai/kimi-k3", "--context", "60000", "--remaining", "60",
                     "--json"]) == 0
        got = json.loads(capsys.readouterr().out)
    finally:
        registry.reset_cache()
    assert got["hosts"][0]["litellm"] == "groq/Kimi-K3"
    config = got["litellm_config"]
    assert config == {"model_list": [
        {"model_name": "kimi-k3", "litellm_params": {"model": "groq/Kimi-K3"}}]}
    # The block is for the gateway, which does not sell Groq's own endpoint here.
    assert "groq" not in json.dumps(got["routing"])


def test_the_litellm_fallback_is_another_company_under_another_name():
    ranked, _ = hosts.rank([Host(x, Entry(key="m", id="m", inp=p, out=1, context=1_000_000),
                                 litellm=x) for x, p in
                            (("siliconflow/m", 0.5), ("groq/m", 1), ("groq/m-2", 2), ("azure/m", 3))], hosts.Session())
    config = litellm_config("m", ranked)
    assert [d["litellm_params"]["model"] for d in config["model_list"]] == ["groq/m", "azure/m"]
    # SiliconFlow is cheapest here and LiteLLM cannot call it.
    # One name for both would spread the calls and lose the cache.
    assert config["router_settings"]["fallbacks"] == [{"m": ["m-fallback"]}]
