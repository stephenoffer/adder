"""Parsers for the public sources. No socket is opened anywhere in this file.

The fetchers are one `urlopen` call each and are not worth testing. The parsers
are where a source silently changing shape turns into a wrong recommendation,
so they are tested against captures of the real payload shapes -- including the
malformed ones that a live refresh actually returns.
"""
from __future__ import annotations

import json
from typing import ClassVar

import pytest

from adder.pricing import registry
from adder.pricing.catalog import AgentScore, Catalog, Entry, Tier, merge, shared_board
from adder.pricing.sources import (
    FetchFailedError,
    OfflineError,
    fetch,
    lmarena_entries,
    parse_arena,
    parse_lmarena,
    parse_openrouter,
    refresh,
)


class TestArenaParser:
    def test_every_board_is_extracted_from_the_escaped_payload(self, arena_page):
        boards = parse_lmarena(arena_page)
        assert set(boards) == {"text-overall-style_control", "webdev-overall-raw"}
        assert len(boards["text-overall-style_control"]) == 2

    def test_a_layout_change_raises_instead_of_returning_nothing(self):
        """An empty parse must not look like 'no model is any good'."""
        with pytest.raises(FetchFailedError, match="layout changed"):
            parse_lmarena("<html><body>redesigned</body></html>")

    def test_bytes_and_str_both_parse(self, arena_page):
        assert parse_lmarena(arena_page.encode()) == parse_lmarena(arena_page)

    def test_effort_variants_fold_into_one_entry_keeping_the_best(self, arena_page):
        """The arena ranks -high and -max separately; routing wants the model."""
        entries = {e.key: e for e in lmarena_entries(parse_lmarena(arena_page))}
        assert "claude-opus-5" in entries
        e = entries["claude-opus-5"]
        assert e.elo["webdev"] == 1691.0      # the better of -high and -max
        assert e.elo["text"] == 1500.5

    def test_board_ratings_are_kept_apart(self, arena_page):
        """Folding boards together would rank a prose model as a coding model."""
        e = {x.key: x for x in lmarena_entries(parse_lmarena(arena_page))}["claude-opus-5"]
        assert e.rating() == 1691.0           # code board wins for a coding router
        assert e.rating(boards=("text",)) == 1500.5

    def test_license_carries_through_so_open_weights_is_answerable(self, arena_page):
        entries = {e.key: e for e in lmarena_entries(parse_lmarena(arena_page))}
        assert entries["qwen4"].open_weights
        assert not entries["claude-opus-5"].open_weights

    def test_arena_prices_are_never_marked_verified(self, arena_page):
        for e in lmarena_entries(parse_lmarena(arena_page)):
            assert not e.verified


class TestAggregatorParser:
    def test_prices_convert_from_per_token_to_per_million(self, openrouter_page):
        e = {x.key: x for x in parse_openrouter(openrouter_page)}["claude-opus-5"]
        assert e.inp == 5.0 and e.out == 25.0
        assert e.cache_read == 0.5 and e.cache_write == 6.25

    def test_negative_sentinel_prices_become_unknown(self, openrouter_page):
        """Left alone, a -1 sorts first and the router recommends being paid."""
        e = {x.key: x for x in parse_openrouter(openrouter_page)}["auto"]
        assert e.inp is None and e.out is None and not e.priced

    def test_image_generators_are_not_routing_targets(self, openrouter_page):
        assert "gpt-image-2" not in {x.key for x in parse_openrouter(openrouter_page)}

    def test_capability_metadata_survives(self, openrouter_page):
        e = {x.key: x for x in parse_openrouter(openrouter_page)}["claude-opus-5"]
        assert e.supports_tools and e.supports_reasoning
        assert e.context == 1_000_000 and e.max_output == 128_000
        assert e.coding == 80.0 and e.released == "2026-01-01"

    def test_unexpected_payload_shape_raises(self):
        with pytest.raises(FetchFailedError, match="payload shape"):
            parse_openrouter('{"data": {"not": "a list"}}')


class TestRefresh:
    def test_replaying_captures_needs_no_network(self, tmp_path, monkeypatch, arena_page, openrouter_page):
        monkeypatch.setenv("ADDER_OFFLINE", "1")
        (tmp_path / "a.html").write_text(arena_page)
        (tmp_path / "o.json").write_text(openrouter_page)
        cat, results = refresh(offline_files={"lmarena": tmp_path / "a.html",
                                              "openrouter": tmp_path / "o.json"})
        assert all(r.ok for r in results)
        e = cat.get("claude-opus-5")
        assert e.cache_read == 0.5 and e.rating() == 1691.0
        assert set(e.sources) == {"openrouter", "lmarena"}

    def test_one_dead_source_degrades_instead_of_failing(self, tmp_path, monkeypatch, openrouter_page):
        monkeypatch.setenv("ADDER_OFFLINE", "1")
        (tmp_path / "o.json").write_text(openrouter_page)
        cat, results = refresh(offline_files={"openrouter": tmp_path / "o.json"})
        by = {r.name: r for r in results}
        assert by["openrouter"].ok and not by["lmarena"].ok
        assert cat.get("claude-opus-5") is not None
        assert cat.provenance["sources"][1]["error"]

    def test_offline_env_var_blocks_the_socket(self, monkeypatch):
        monkeypatch.setenv("ADDER_OFFLINE", "1")
        with pytest.raises(OfflineError):
            fetch("https://example.invalid/")

    def test_provenance_records_what_actually_happened(self, tmp_path, monkeypatch, openrouter_page):
        monkeypatch.setenv("ADDER_OFFLINE", "1")
        (tmp_path / "o.json").write_text(openrouter_page)
        cat, _ = refresh(offline_files={"openrouter": tmp_path / "o.json"})
        assert cat.provenance["refreshed_at"]
        names = {s["name"] for s in cat.provenance["sources"]}
        assert names == {"openrouter", "lmarena"}


class TestIntervalsAndVariants:
    """What the arena publishes about its own uncertainty, kept rather than dropped."""

    def test_the_published_interval_survives_the_fold(self, arena_page):
        e = {x.key: x for x in lmarena_entries(parse_lmarena(arena_page))}["claude-opus-5"]
        assert e.elo_lo["text"] == 1490.0 and e.elo_hi["text"] == 1511.0

    def test_a_rating_with_no_interval_carries_none(self, arena_page):
        """The webdev rows in the fixture publish no bounds; do not invent any."""
        e = {x.key: x for x in lmarena_entries(parse_lmarena(arena_page))}["claude-opus-5"]
        assert "webdev" not in e.elo_lo
        assert e.rating_interval() is None      # webdev wins the board preference

    def test_the_variant_that_earned_the_rating_is_recorded(self, arena_page):
        e = {x.key: x for x in lmarena_entries(parse_lmarena(arena_page))}["claude-opus-5"]
        assert e.rating_variant == "claude-opus-5-max"

    def test_an_aggregator_alias_route_reports_its_real_vendor(self):
        """`~anthropic` is a floating alias, not a different company."""
        raw = json.dumps({"data": [{
            "id": "~anthropic/claude-haiku-latest", "name": "Claude Haiku Latest",
            "architecture": {"output_modalities": ["text"]},
            "pricing": {"prompt": "0.000001", "completion": "0.000005"},
            "supported_parameters": ["tools"]}]})
        e = parse_openrouter(raw)[0]
        assert e.org.lower() == "anthropic"


class TestTheOfflineSwitchUsesItsOwnVocabulary:
    """`ADDER_OFFLINE=0` means "not offline" everywhere the setting is defined.

    `settings._as_bool` reads 0/false/no/off as False, and `adder config`
    documents `offline` as a boolean. `fetch` tested the raw environment string
    for truthiness, so the one obvious way to turn the switch off for a single
    command -- `ADDER_OFFLINE=0 adder models refresh` -- refused every fetch.
    """

    @pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on"])
    def test_the_switch_is_on(self, value, monkeypatch):
        from adder.pricing.sources import OfflineError, fetch, is_offline

        monkeypatch.setenv("ADDER_OFFLINE", value)
        assert is_offline() is True
        with pytest.raises(OfflineError):
            fetch("https://example.invalid/x")

    @pytest.mark.parametrize("value", ["0", "false", "no", "off", ""])
    def test_the_switch_is_off(self, value, monkeypatch):
        from adder.pricing.sources import is_offline

        monkeypatch.setenv("ADDER_OFFLINE", value)
        assert is_offline() is False

    def test_it_agrees_with_the_setting(self, monkeypatch):
        from adder.core.settings import get
        from adder.pricing.sources import is_offline

        for value in ("0", "1", "false", "true", "no", "yes"):
            monkeypatch.setenv("ADDER_OFFLINE", value)
            assert is_offline() == bool(get("offline")), value


def test_a_truncated_response_is_a_fetch_failure_not_a_traceback(monkeypatch):
    """`IncompleteRead` is an `http.client.HTTPException`: neither an OSError
    nor a URLError, so it escaped the handler entirely."""
    import http.client
    import urllib.request

    from adder.pricing.sources import FetchFailedError, fetch

    monkeypatch.delenv("ADDER_OFFLINE", raising=False)

    class _Torn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, *a):
            raise http.client.IncompleteRead(b"half")

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _Torn())
    with pytest.raises(FetchFailedError):
        fetch("https://example.invalid/x")


# Prices and names for models that many companies serve.
#
# One open-weight model has a Hugging Face id, a gateway slug, quantized builds,
# and a copy on somebody's own machine. Each has to land on the right price, and
# the last on no price at all until its owner gives one.
@pytest.fixture
def priced(isolated_home, monkeypatch, tmp_path):
    """The registry over a small catalog, and nothing else but the snapshot."""
    monkeypatch.setenv("ADDER_HOME", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)

    def use(*entries: Entry):
        Catalog(entries).save(tmp_path / "cache" / "catalog.json")
        registry.reset_cache()
    yield use
    registry.reset_cache()


ACME = Entry(key="acme-coder-9", id="acme/acme-coder-9", org="Acme", inp=1.0, out=4.0,
             cache_read=0.1, context=200_000, aliases=("acme-coder-9-instruct-hf",))


class TestNames:
    @pytest.mark.parametrize("name", [
        "acme/acme-coder-9", "AcmeAI/Acme-Coder-9-Instruct-HF", "acme/acme-coder-9:nitro",
        "openrouter/acme/acme-coder-9"])
    def test_one_model_many_spellings(self, priced, name):
        priced(ACME)
        assert registry.resolve(name).inp == 1.0

    def test_a_free_route_costs_nothing(self, priced):
        priced(ACME)
        s = registry.resolve("acme/acme-coder-9:free")
        assert (s.inp, s.out) == (0.0, 0.0)

    @pytest.mark.parametrize("name", ["ollama/acme-coder-9", "vllm/acme-coder-9",
                                      "acme-coder-9:30b", "acme-coder-9:latest"])
    def test_your_own_machine_is_not_billed_at_the_hosted_price(self, priced, name):
        priced(ACME)
        with pytest.raises(registry.UnknownModelError, match="models local"):
            registry.resolve(name)
        assert registry.catalog().get(name) is None

    @pytest.mark.parametrize("name", ["acme-coder-9-nvfp4", "acme-coder-9-awq",
                                      "AcmeAI/Acme-Coder-9-FP8"])
    def test_a_named_build_does_not_borrow_the_price(self, priced, name):
        """It says how the weights were packed, not who served them or for what."""
        priced(ACME)
        assert not registry.is_known(name)

    def test_unless_somebody_sells_or_prices_that_build(self, priced):
        sold = Entry(key="acme-coder-9-turbo", id="acme/acme-coder-9-turbo", inp=0.5, out=2.0,
                     aliases=("acme-coder-9-fp8",))
        mine = Entry(key="local/acme-coder-9-awq", id="acme-coder-9-awq", inp=0.2, out=3.0)
        priced(ACME, sold, mine)
        assert registry.resolve("AcmeAI/Acme-Coder-9-FP8").inp == 0.5
        assert registry.resolve("acme-coder-9-awq").inp == 0.2

    def test_another_generation_is_not_a_prefix_match(self, priced):
        priced(Entry(key="acme-chat", id="acme/acme-chat", inp=1.0, out=1.0))
        assert not registry.is_known("acme-chat-v7")


class TestTiers:
    LONG = Entry(key="acme-long", id="acme/acme-long", org="Acme", inp=2.0, out=8.0,
                 cache_read=0.2, context=1_000_000, tiers=(Tier(200_000, 4.0, 12.0, 0.4, None),))

    def test_the_rate_changes_past_the_line_and_not_on_it(self, priced):
        priced(self.LONG)
        assert registry.rate("acme-long", prompt=200_000).inp == 2.0
        long = registry.rate("acme-long", prompt=200_001)
        assert (long.inp, long.out) == (4.0, 12.0)

    def test_it_survives_the_file(self):
        assert Entry.from_json(self.LONG.to_json()) == self.LONG

    def test_a_new_price_does_not_keep_the_old_tier(self):
        over = Entry(key="acme-long", id="acme/acme-long", inp=1.0, out=2.0)
        assert merge(self.LONG, over).tiers == ()


def _or(mid, **kw):
    return {"id": mid, "name": f"Acme: {mid}", "context_length": 200_000,
            "pricing": {"prompt": "0.000001", "completion": "0.000004"}, **kw}


class TestTheIndex:
    def _parse(self, *rows):
        return {e.id: e for e in parse_openrouter(json.dumps({"data": rows}))}

    def test_batch_prices_are_not_an_agents_price(self):
        assert set(self._parse(_or("acme/a"), _or("acme/a:batch"))) == {"acme/a"}

    def test_a_tier_it_cannot_evaluate_is_left_out(self):
        row = _or("acme/a")
        row["pricing"]["overrides"] = [
            {"min_prompt_tokens": 200_000, "prompt": "0.000002"},
            {"min_prompt_tokens": 1, "prompt": "0.0000001", "hours_utc": "0-6"}]
        (t,) = self._parse(row)["acme/a"].tiers
        assert (t.over, t.inp) == (200_000, 2.0)

    def test_a_dated_snapshot_does_not_reprice_the_model(self):
        rows = [_or("acme/a-1"), _or("acme/a-1-2024-05-13"), _or("acme/a-1-2024-08-06"),
                _or("~acme/a-1-latest")]
        rows[1]["pricing"] = {"prompt": "0.000009", "completion": "0.000009"}
        rows[3]["pricing"] = {"prompt": "0.000007", "completion": "0.000007"}
        cat = Catalog(parse_openrouter(json.dumps({"data": rows})))
        assert cat.get("acme/a-1").inp == 1.0
        assert cat.get("a-1-2024-08-06").inp == 1.0
        assert cat.get("acme/a-1-2024-05-13").inp == 9.0
        assert len(cat) == 2

    def test_a_new_rating_does_not_make_an_old_price_look_new(self):
        old = Entry(key="a", id="a", inp=1.0, out=2.0, fetched_at="2026-08-14T00:00:00+00:00")
        rating = Entry(key="a", id="a", elo={"text": 1500.0},
                       fetched_at="2026-12-24T00:00:00+00:00")
        assert merge(old, rating).fetched_at == old.fetched_at
        assert merge(old, Entry(key="a", id="a", inp=1.0, out=2.0,
                                fetched_at=rating.fetched_at)).fetched_at == rating.fetched_at

    def test_only_the_model_itself_owns_its_names(self):
        got = self._parse(_or("acme/a", hugging_face_id="AcmeAI/A-Instruct"),
                          _or("acme/a:free", hugging_face_id="AcmeAI/A-Instruct"))
        assert got["acme/a"].aliases == ("a-instruct",)
        assert got["acme/a:free"].aliases == ()


def _row(name, **kw):
    return {"model_name": name, "organization": "acme", "license": "MIT", **kw}


class TestTheArenaDataset:
    def test_agent_scores_stay_out_of_the_ratings(self):
        """The agent board is centred on zero. As an Elo it is 1,500 points down."""
        boards = parse_arena(json.dumps({
            "webdev": [_row("Acme One", rating=1500.0, rating_lower=1490.0,
                            rating_upper=1510.0, vote_count=900)],
            "agent": [_row("Acme One (High)", score=0.2, score_ci_lower=0.1,
                           score_ci_upper=0.3, output_tokens_per_task_p50=40_000)]}))
        by = {e.key: e for e in lmarena_entries(boards)}
        assert by["acme-one"].elo == {"webdev": 1500.0}
        assert by["acme-one"].agent == AgentScore(0.2, 0.1, 0.3, 40_000, "Acme One (High)")

    def test_overlapping_scores_are_a_tie(self):
        a, b, c = AgentScore(.3, .2, .4), AgentScore(.25, .15, .35), AgentScore(0, -.1, .1)
        assert (a.versus(b), a.versus(c), c.versus(a)) == (0, 1, -1)

    def test_models_rated_on_different_boards_are_not_compared(self):
        web = Entry(key="a", id="a", elo={"webdev": 1900.0})
        text = Entry(key="b", id="b", elo={"text": 1550.0})
        both = Entry(key="c", id="c", elo={"webdev": 1800.0, "text": 1500.0})
        assert shared_board(web, text) is None
        assert shared_board(web, both) == ("webdev", "webdev")
        assert shared_board(text, both) == ("text", "text")


def test_a_zero_cached_rate_on_a_paid_model_is_a_blank():
    from adder.pricing.sources import parse_openrouter

    def row(mid, inp):
        return {"id": mid, "pricing": {"prompt": inp, "completion": inp, "input_cache_read": "0"}}

    paid, free = parse_openrouter(json.dumps({"data": [
        None, row("a/paid", "0.000001"), row("b/free", "0")]}))
    assert paid.cache_read is None and free.cache_read == 0.0


@pytest.mark.parametrize("raw", ['{"data": []}', '{"data": [null]}'])
def test_an_empty_catalog_is_a_failed_fetch(raw):
    from adder.pricing.sources import FetchFailedError, parse_openrouter

    with pytest.raises(FetchFailedError):
        parse_openrouter(raw)


def test_a_new_price_does_not_keep_the_old_cache_rate():
    base = Entry(key="m", id="m", inp=1.0, out=2.0, cache_read=0.12, cache_write=1.25)
    free = merge(base, Entry(key="m", id="m", inp=0.0, out=0.0))
    assert free.cache_read is None and free.cache_write is None
    assert merge(base, Entry(key="m", id="m", inp=1.0, out=2.0)).cache_read == 0.12


def test_a_negative_price_is_no_price():
    assert Entry.from_json({"key": "m", "id": "m", "inp": -5, "out": 1}).inp is None


class TestABadDownloadChangesNoPrice:
    """The saved catalog is the newest one, so whatever is in it wins."""

    GOOD: ClassVar = {"id": "x/acme", "pricing": {"prompt": "0.000009", "completion": "0.00001"}}

    @staticmethod
    def _refresh(tmp_path, monkeypatch, body, name="or.json"):
        import json
        monkeypatch.setenv("ADDER_HOME", str(tmp_path / "home"))
        p = tmp_path / name
        p.write_text(body if isinstance(body, str) else json.dumps(body))
        return refresh(offline_files={"openrouter": p}, sources=("openrouter",))

    @pytest.mark.parametrize("body", ["", "{", {"data": []}, {"data": [None]},
                                      {"data": [{"id": "x/acme", "pricing": None}]},
                                      {"data": [{"id": "x/acme", "pricing": "x"}]},
                                      {"data": [{"id": "x/acme", "pricing": {
                                          "prompt": "0", "completion": "0"}}]}])
    def test_the_prices_and_their_date_stay(self, tmp_path, monkeypatch, body):
        cat, results = self._refresh(tmp_path, monkeypatch, {"data": [self.GOOD]})
        cat.provenance["refreshed_at"] = "2099-01-01T00:00:00+00:00"
        cat.save(tmp_path / "home" / "catalog.json")
        cat, results = self._refresh(tmp_path, monkeypatch, body)
        assert not results[0].ok
        assert cat.get("x/acme").inp == 9.0
        assert cat.provenance["refreshed_at"] == "2099-01-01T00:00:00+00:00"

    def test_a_live_answer_missing_most_models_is_refused(self, tmp_path, monkeypatch):
        import json
        monkeypatch.setenv("ADDER_HOME", str(tmp_path))
        monkeypatch.setattr("adder.pricing.sources.fetch",
                            lambda *a, **k: json.dumps({"data": [self.GOOD]}).encode())
        cat, results = refresh(sources=("openrouter",))
        assert not results[0].ok and "only 1 priced" in results[0].error
        assert cat.get("z-ai/glm-5.3") is not None

    def test_a_row_of_the_wrong_shape_costs_only_itself(self, tmp_path, monkeypatch):
        bad = {"id": "x/odd", "architecture": ["x"], "supported_parameters": 3, "created": 1e20,
               "pricing": {"prompt": "nan", "completion": "inf"}}
        cat, results = self._refresh(tmp_path, monkeypatch, {"data": [bad, self.GOOD]})
        assert results[0].ok and cat.get("x/acme").priced and not cat.get("x/odd").priced
