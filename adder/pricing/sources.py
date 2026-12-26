"""Refresh the catalog from public sources. The only module that opens a socket.

Everything else in this repo is offline by construction, and that is a feature
worth protecting: a cost report that silently depends on a third party is a
cost report that breaks in CI at the worst moment. So the network lives here,
behind one explicit command, with three rules:

* **Opt-in.** Nothing calls `refresh()` implicitly. `ADDER_OFFLINE=1`
  makes even the explicit call refuse.
* **Fail soft, report loud.** One source down degrades the catalog to whatever
  the other one knew; it never leaves a half-written file or a crashed report.
  The provenance block records what succeeded and what did not.
* **Reproducible offline.** Every fetcher has a matching parser that takes raw
  bytes, so `adder models refresh --from lmarena=page.html` replays a saved
  capture. The parsers are what the tests exercise; the sockets are not.

There is no `main()` here on purpose. The command surface lives in
`models.py`, so that the module that can open a socket is a library with one
job and cannot be invoked by accident.

The two sources, and why these two
----------------------------------
**Arena** (formerly LMArena) publishes head-to-head ratings per model, per
board, with vote counts and confidence intervals. It is the only public quality
signal that is (a) updated within days of a launch, (b) comparable across
vendors, and (c) not self-reported by the vendor. Its board split matters:
`webdev` ranks code generation and correlates with what an agent session
actually does, while `text` rewards prose. Routing a coding agent on the text
board picks the wrong model, confidently. Its `agent` board scores real agent
sessions and reports how much output each model needed to finish a task.

**OpenRouter's model index** publishes price, context window, cache rates,
modalities, and supported parameters across ~400 models from every major lab,
without an API key. It is an aggregator, so its prices are *reported*, not
authoritative: entries from it are marked `verified=False`, and first-party
Claude rates always overwrite them.

The rating is a preference vote on chat and web-dev prompts, so everything
derived from it is labelled MODELLED. The agent board is closer to the work, but
it scores somebody else's tasks and not yours, and covers far fewer models.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from adder.pricing.catalog import (
    AgentScore,
    Catalog,
    Entry,
    Tier,
    _strs,
    normalize_key,
    normalize_org,
    plain_name,
    snapshot,
)
from adder.pricing.catalog import _int as _i
from adder.pricing.catalog import _num as _f
from adder.pricing.hosts import PROVIDERS, Host

# The leaderboard's own dataset, published daily by the arena. The web page this
# used to scrape answers 403 to anything that is not a browser, so for a while
# every refresh added models and rated none of them -- and `adder pick` drops an
# unrated model, so a refresh made it find nothing at all.
ARENA_DATASET = "lmarena-ai/leaderboard-dataset"
ARENA_URL = "https://datasets-server.huggingface.co/filter"
ARENA_PAGE = 100                          # the endpoint's own maximum
OPENROUTER_URL = "https://openrouter.ai/api/v1/models"

USER_AGENT = "adder/0.2 (+https://github.com/; catalog refresh)"
TIMEOUT = 30
MAX_BYTES = 32 * 1024 * 1024


class OfflineError(RuntimeError):
    pass


class FetchFailedError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# The values that mean "yes" for `ADDER_OFFLINE`, matching `settings._as_bool`.
#
# `pricing` sits below `core` and may not import the settings module, so the
# vocabulary is restated here rather than shared. It has to be restated
# *correctly*: a bare truthiness check made `ADDER_OFFLINE=0` -- which the
# setting defines as "not offline", and which is the obvious way to turn the
# switch off for one command -- refuse every fetch.
_TRUE = ("1", "true", "yes", "on")


def is_offline(env: dict[str, str] | None = None) -> bool:
    """Whether the offline switch is on, using the `offline` setting's vocabulary."""
    raw = (os.environ if env is None else env).get("ADDER_OFFLINE", "")
    return str(raw).strip().lower() in _TRUE


def fetch(url: str, *, timeout: int = TIMEOUT) -> bytes:
    """GET with a cap. Raises `OfflineError` when the network is switched off."""
    if is_offline():
        raise OfflineError("ADDER_OFFLINE is set; refusing to fetch " + url)
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT,
        "Accept": "application/json, text/html;q=0.9",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read(MAX_BYTES)
    except (urllib.error.URLError, OSError, ValueError,
            http.client.HTTPException) as e:
        # `HTTPException` -- a truncated body is `IncompleteRead` -- is not an
        # OSError and is not a URLError, so a half-delivered response escaped
        # this handler entirely and `models refresh` reported a traceback
        # instead of "that source failed".
        raise FetchFailedError(f"{url}: {e}") from e


# --------------------------------------------------------------------------
# Arena
# --------------------------------------------------------------------------

# Dataset subsets worth asking for: the boards a coding router reads, plus the
# agent board.
ARENA_BOARDS = ("webdev", "text", "document", "agent")


# The dataset server answers in a third of a second or not at all: five of
# sixteen identical requests stalled past 45 seconds when this was written, and
# the retry came straight back. So each attempt is short and there are several.
ARENA_ATTEMPTS = 4
ARENA_TIMEOUT = 8


def fetch_arena(*, timeout: int = TIMEOUT
                ) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    """Today's overall ranking on each board, and the boards that did not answer.

    A board is all or nothing. Half of one would rank the models on the missing
    page as unrated, and unrated models are dropped from a recommendation.
    """
    boards: dict[str, list[dict[str, Any]]] = {}
    failed: list[str] = []
    error: Exception | None = None
    for board in ARENA_BOARDS:
        rows: list[dict[str, Any]] = []
        try:
            while True:
                page = _dataset_rows(_fetch_stalling(ARENA_URL + "?" + urllib.parse.urlencode({
                    "dataset": ARENA_DATASET, "config": board, "split": "latest",
                    "where": "\"category\"='overall'",
                    "offset": len(rows), "length": ARENA_PAGE}), timeout))
                rows += page
                if len(page) < ARENA_PAGE:
                    break
        except (FetchFailedError, ValueError) as e:
            failed.append(board)
            error = e
        else:
            boards[board] = rows
    if not any(boards.values()):
        raise FetchFailedError(f"lmarena: no board could be read ({error})")
    return boards, failed


def _fetch_stalling(url: str, timeout: int) -> bytes:
    for left in range(ARENA_ATTEMPTS - 1, -1, -1):
        try:
            return fetch(url, timeout=min(timeout, ARENA_TIMEOUT))
        except FetchFailedError:
            if not left:
                raise
    raise AssertionError("unreachable")


def _dataset_rows(raw: bytes) -> list[dict[str, Any]]:
    data = json.loads(raw.decode("utf-8", errors="replace"))
    rows = data.get("rows") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise FetchFailedError("lmarena: unexpected dataset payload shape")
    return [r["row"] for r in rows if isinstance(r, dict) and isinstance(r.get("row"), dict)]


def parse_arena(raw: str | bytes) -> dict[str, list[dict[str, Any]]]:
    """A saved capture: `{board: [dataset row, ...]}`, or the old leaderboard page."""
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    if not text.lstrip().startswith("{"):
        return parse_lmarena(text)
    data = json.loads(text)
    boards = {str(k): [r for r in v if isinstance(r, dict)]
              for k, v in data.items() if isinstance(v, list)}
    if not any(boards.values()):
        raise FetchFailedError("lmarena: no leaderboards in the capture")
    return boards


def _named(row: dict[str, Any], *names: str) -> Any:
    """The first of these columns the row has. The page and the dataset differ."""
    return next((row[n] for n in names if row.get(n) is not None), None)



_BOARD_ID = re.compile(
    r"leaderboard-sets/public/leaderboards/([a-z0-9_-]+)/leaderboard-snapshots/latest")

# Boards that rank text-ish models. The rest rank image and video generators,
# which are not routing targets for a coding agent.
TEXT_BOARDS = ("text", "webdev", "vision", "document", "search", "image_to_webdev")

# The board a coding router should attribute a model's headline rating to.
CODING_BOARD = "webdev"


def _unescape(payload: str) -> str:
    return payload.replace('\\"', '"').replace("\\\\", "\\")


def _slice_array(s: str, start: int) -> str | None:
    """Return the JSON array beginning at `start`, by bracket matching."""
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return None


def parse_lmarena(html: str | bytes) -> dict[str, list[dict[str, Any]]]:
    """Pull every leaderboard out of the page's embedded payload.

    The page is a server-rendered React stream, so the data is present but
    JSON-escaped inside a JS string. Extracting it is a scrape, and scrapes
    break: a parse that finds no boards raises rather than quietly returning
    an empty catalog that would look like "no models are any good".
    """
    if isinstance(html, bytes):
        html = html.decode("utf-8", errors="replace")
    flat = _unescape(html)
    boards: dict[str, list[dict[str, Any]]] = {}
    for m in _BOARD_ID.finditer(flat):
        name = m.group(1)
        j = flat.find('"entries":[', m.end())
        if j < 0:
            continue
        arr = _slice_array(flat, j + len('"entries":'))
        if not arr:
            continue
        try:
            entries = json.loads(arr)
        except json.JSONDecodeError:
            continue
        if entries:
            boards[name] = entries
    if not boards:
        raise FetchFailedError(
            "lmarena: no leaderboards found in the page; the layout changed "
            "(re-run with --from lmarena=<saved.html> after checking)")
    return boards


def lmarena_entries(boards: dict[str, list[dict[str, Any]]],
                    *, only: Iterable[str] = TEXT_BOARDS,
                    stamp: str | None = None,
                    aliases: dict[str, str] | None = None) -> list[Entry]:
    """Fold per-board rows into one entry per model.

    `aliases` maps an exact name to a catalog key. Two snapshots of one model
    (`DeepSeek-V4.1-Flash-20261214` and `-20261017`) normalize to the same key
    and are different contestants at different prices, so an exact match is tried
    before the date is thrown away.

    A model appears once per board and often several times per board under
    different reasoning efforts. We keep the *best* rating per board, because
    the routing question is "how good can this model be", with effort priced
    separately by the cost model.
    """
    stamp = stamp or _now()
    want = {b.split("-")[0] for b in only}
    acc: dict[str, dict[str, Any]] = {}

    def slot(row: dict[str, Any]) -> tuple[dict[str, Any], str] | None:
        disp = str(_named(row, "modelDisplayName", "modelKey", "model_name") or "")
        key = (aliases or {}).get(plain_name(disp)) or normalize_key(disp)
        if not key:
            return None
        return acc.setdefault(key, {"elo": {}, "lo": {}, "hi": {}, "votes": 0,
                                    "variant": "", "row": row, "agent": None}), disp

    for row in boards.get("agent", ()):
        if (got := slot(row)) is None:
            continue
        a, disp = got
        score = AgentScore.from_json({
            "score": row.get("score"), "lo": row.get("score_ci_lower"),
            "hi": row.get("score_ci_upper"), "variant": disp,
            "out_tokens": row.get("output_tokens_per_task_p50")})
        if score and (a["agent"] is None or score.score > a["agent"].score):
            a["agent"] = score

    for board, rows in boards.items():
        short = board.split("-")[0]
        if short not in want:
            continue
        for r in rows:
            if (got := slot(r)) is None:
                continue
            a, disp = got
            rating = r.get("rating")
            if isinstance(rating, (int, float)) and rating > a["elo"].get(
                    short, float("-inf")):
                a["elo"][short] = float(rating)
                # The interval belongs to the rating it was published with.
                # Taking the best rating from one variant and the interval from
                # another would be a wider claim than either row makes.
                lo, hi = (_named(r, "ratingLower", "rating_lower"),
                          _named(r, "ratingUpper", "rating_upper"))
                if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
                    a["lo"][short], a["hi"][short] = float(lo), float(hi)
                else:
                    a["lo"].pop(short, None)
                    a["hi"].pop(short, None)
                if short == CODING_BOARD or not a["variant"]:
                    a["variant"] = disp
                if short == "text" or "row" not in a:
                    a["row"] = r
            a["votes"] = max(a["votes"], _i(_named(r, "votes", "vote_count")) or 0)

    out = []
    for key, a in acc.items():
        r = a["row"]
        out.append(Entry(
            key=key, id=key,
            name=_named(r, "modelDisplayName", "model_name") or key,
            org=normalize_org(_named(r, "modelOrganization", "organization") or ""),
            license=r.get("license") or "",
            inp=_f(r.get("inputPricePerMillion")),
            out=_f(r.get("outputPricePerMillion")),
            context=_i(r.get("contextLength")),
            elo=a["elo"], elo_lo=a["lo"], elo_hi=a["hi"],
            rating_variant=a["variant"], votes=a["votes"], agent=a["agent"],
            verified=False, sources=("lmarena",), fetched_at=stamp,
        ))
    return out


# --------------------------------------------------------------------------
# OpenRouter
# --------------------------------------------------------------------------

def parse_openrouter(raw: str | bytes, *, stamp: str | None = None) -> list[Entry]:
    """Price, context, cache rates, modalities, and tool support per model.

    Prices arrive as USD *per token* in strings; everything else in this repo
    is per million, so convert once here rather than at every call site. A
    price of exactly 0 is kept as 0.0 (some open-weight endpoints really are
    free) but a missing key becomes None, which the gates treat as "unknown"
    rather than "cheap".
    """
    stamp = stamp or _now()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    data = json.loads(raw)
    rows = data.get("data") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise FetchFailedError("openrouter: unexpected payload shape")

    out = []
    for m in map(_obj, rows):
        mid = str(m.get("id") or "")
        if not mid:
            continue
        arch = _obj(m.get("architecture"))
        if "text" not in (_strs(arch.get("output_modalities")) or ("text",)):
            continue                      # image/video generators are not routable here
        if mid.endswith(":batch"):
            # Half price because it is asynchronous. An agent waiting on its next
            # turn cannot use it, and as a row it won every ranking on price.
            continue
        p, top = _obj(m.get("pricing")), _obj(m.get("top_provider"))
        bench = _obj(_obj(m.get("benchmarks")).get("artificial_analysis"))
        inp, read = _per_m(p.get("prompt")), _per_m(p.get("input_cache_read"))
        created = _f(m.get("created"))
        released = None
        if created and 0 < created < 1e11:              # seconds, up to the year 5138
            released = datetime.fromtimestamp(created, tz=timezone.utc).date().isoformat()
        out.append(Entry(
            key=normalize_key(mid),
            id=mid,
            name=str(m.get("name") or mid),
            org=normalize_org(
                str(m.get("name") or "").split(":")[0]
                if ":" in str(m.get("name") or "") else mid.split("/")[0]),
            inp=inp,
            out=_per_m(p.get("completion")),
            # Zero on a paid model is a blank, and made every re-read free.
            cache_read=read if read or not inp else None,
            cache_write=_per_m(p.get("input_cache_write")),
            tiers=_tiers(p.get("overrides")), aliases=_aliases(m),
            license=_LICENSE.get(m.get("is_open_weight"), ""),
            context=_i(m.get("context_length")) or _i(top.get("context_length")),
            max_output=_i(top.get("max_completion_tokens")),
            modalities=_strs(arch.get("input_modalities")),
            params=_strs(m.get("supported_parameters")),
            intelligence=_f(bench.get("intelligence_index")),
            coding=_f(_named(bench, "coding_agent_index", "coding_index")),
            agentic=_f(bench.get("agentic_index")),
            released=released,
            verified=False, sources=("openrouter",), fetched_at=stamp,
        ))
    if not out:
        raise FetchFailedError("openrouter: no models in the answer")
    return _one_per_key(out)


def _one_per_key(entries: list[Entry]) -> list[Entry]:
    """Settle the rows that normalize to one key, instead of letting the last win.

    `openai/gpt-4o` and `openai/gpt-4o-2024-05-13` share a key and not a price,
    and the older snapshot came last, so GPT-4o was billed at twice its rate. The
    shortest real id is the model itself. A snapshot at another price keeps its
    own dated name; one at the same price adds nothing.
    """
    groups: dict[str, list[Entry]] = {}
    for e in entries:
        groups.setdefault(e.key, []).append(e)
    out = []
    for rows in groups.values():
        rows.sort(key=lambda e: (e.id.startswith("~"), len(e.id), e.id))
        main, *rest = rows
        out.append(main)
        for e in rest:
            if e.id.startswith("~") or (e.inp, e.out, e.cache_read) == (
                    main.inp, main.out, main.cache_read):
                continue
            own = plain_name(e.id)
            out.append(replace(e, key=own, aliases=tuple(dict.fromkeys(
                (own, *(a for a in e.aliases if a not in main.aliases))))))
    return out


# What the index says about the weights. The arena's row names the actual
# licence and overwrites this where there is one.
_LICENSE = {True: "open weights", False: "Proprietary"}

# Every key a long-prompt price list may carry. An entry with any other key is
# conditional on something adder cannot evaluate -- time of day, usually -- and
# the source says to skip what you do not recognise.
_TIER_KEYS = frozenset({"min_prompt_tokens", "prompt", "completion", "input_cache_read",
                        "input_cache_write", "input_cache_write_1h", "audio",
                        "input_audio_cache"})


def _tiers(raw: Any) -> tuple[Tier, ...]:
    out = []
    for t in raw if isinstance(raw, list) else ():
        if not isinstance(t, dict) or set(t) - _TIER_KEYS:
            continue
        if over := _i(t.get("min_prompt_tokens")):
            out.append(Tier(over, _per_m(t.get("prompt")), _per_m(t.get("completion")),
                            _per_m(t.get("input_cache_read")),
                            _per_m(t.get("input_cache_write"))))
    return tuple(sorted(out, key=lambda t: t.over))


def _aliases(m: dict[str, Any]) -> tuple[str, ...]:
    """The exact names the index gives one model.

    Not for a `:free` or `:tee` row, nor a floating alias: each repeats the
    names of the model it points at and would take them over.
    """
    if ":" in str(m.get("id")) or m.get("alias_target"):
        return ()
    names = (plain_name(str(m.get(k) or "")) for k in ("hugging_face_id", "canonical_slug"))
    return tuple(dict.fromkeys(n for n in names if n))


def parse_hosts(raw: str | bytes, *, stamp: str | None = None) -> tuple[str, list[Host]]:
    """(model id, hosts) from one model's endpoint listing."""
    data = json.loads(raw)
    data = data.get("data") if isinstance(data, dict) else None
    rows = data.get("endpoints") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not data.get("id"):
        raise FetchFailedError("openrouter: unexpected endpoint payload shape")
    mid, stamp = str(data["id"]), stamp or _now()
    out = []
    for h in rows:
        tag = str(h.get("tag") or "") if isinstance(h, dict) else ""
        if not tag:
            continue
        p = h.get("pricing") or {}
        quant = str(h.get("quantization") or "")
        out.append(Host(tag, Entry(
            key=normalize_key(mid), id=mid, name=str(h.get("provider_name") or tag),
            inp=_per_m(p.get("prompt")), out=_per_m(p.get("completion")),
            cache_read=_per_m(p.get("input_cache_read")),
            cache_write=_per_m(p.get("input_cache_write")),
            tiers=_tiers(p.get("overrides")), context=_i(h.get("context_length")),
            params=tuple(h.get("supported_parameters") or ()),
            sources=("openrouter",), fetched_at=stamp),
            "" if quant == "unknown" else quant, _f(h.get("uptime_last_1d"))))
    return mid, out


MODELS_DEV_URL = "https://models.dev/api.json"
LITELLM_URL = ("https://raw.githubusercontent.com/BerriAI/litellm/main/"
               "model_prices_and_context_window.json")


def _agreed(second: dict[str, Any], name: str, mid: str,
            ours: tuple[float, float, float | None]
            ) -> tuple[bool, float | None, list[dict[str, Any]]]:
    """(does LiteLLM's list agree with this offer, its cached rate, its tiers)."""
    keys = [f"{p}/{mid}" for p in PROVIDERS[name]]
    # Bedrock's ids carry no prefix there, and `bedrock_mantle/` is another endpoint
    # with its own price. Elsewhere the bare id is the maker's offer.
    for key in ([mid, *keys] if name == "amazon-bedrock" else [*keys, mid]):
        row = second.get(key)
        if isinstance(row, dict) and row.get("input_cost_per_token"):
            theirs = [_per_m(row.get(f"{k}_cost_per_token"))
                      for k in ("input", "output")]
            read = _per_m(row.get("cache_read_input_token_cost"))
            same = all(t is not None and abs(t - o) <= 0.01 * o
                       for t, o in zip(theirs, ours[:2], strict=True))
            if same and read and ours[2]:
                # Looser: one list rounds Groq's 0.165 to 0.17.
                same = abs(read - ours[2]) <= 0.05 * ours[2]
            return same, ours[2] or read or None, _litellm_tiers(row)
    return True, ours[2], []


def _litellm_tiers(d: dict[str, Any]) -> list[dict[str, Any]]:
    """The long-prompt price lists in one LiteLLM row."""
    return [{k: v for k, v in {
        "over": int(m[1]) * 1000, "inp": _per_m(d[key]),
        "out": _per_m(d.get(key.replace("input", "output", 1))),
        "cache_read": _per_m(d.get(f"cache_read_input_token_cost{m[2]}")),
        "cache_write": _per_m(d.get(f"cache_creation_input_token_cost{m[2]}")),
    }.items() if v is not None} for key in d if (m := re.fullmatch(
        r"input_cost_per_token(?=_above_(\d+)k_tokens$)(.*)", key))]


def _litellm_rows(second: dict[str, Any], name: str) -> dict[str, dict[str, Any]]:
    """This provider's offers in LiteLLM's list, by the id without its prefix.

    models.dev leaves out older models and most regions: it has no `azure/o3` and
    no `jp.` Bedrock price for several Claude models.
    """
    rows: dict[str, dict[str, Any]] = {}
    clash = set()
    for key, d in second.items():
        d = _obj(d)
        if d.get("mode") not in ("chat", "responses") or not d.get("supports_function_calling"):
            continue
        head, slash, rest = key.partition("/")
        if not (slash and head in PROVIDERS[name]):
            # Only these write their own ids without a prefix.
            seller = str(d.get("litellm_provider"))
            if name not in ("openai", "amazon-bedrock") or slash or (
                    seller not in PROVIDERS[name]):
                continue
            rest = key
        inp, out = (_per_m(d.get(f"{k}_cost_per_token")) for k in ("input", "output"))
        if not inp or not out:
            continue
        row = {"inp": inp, "out": out, "tiers": _litellm_tiers(d),
               "cache_read": _per_m(d.get("cache_read_input_token_cost")),
               "cache_write": _per_m(d.get("cache_creation_input_token_cost")),
               "context": _i(d.get("max_input_tokens")), "params": ["tools"],
               "max_output": _i(d.get("max_output_tokens")), "src": "litellm"}
        row = {k: v for k, v in row.items() if v not in (None, [])}
        if rest in rows and (rows[rest]["inp"], rows[rest]["out"]) != (inp, out):
            clash.add(rest)             # two of its prefixes, two prices
        rows[rest] = row
    return {k: v for k, v in rows.items() if k not in clash}


def _obj(v: Any) -> dict[str, Any]:
    return v if isinstance(v, dict) else {}


def _offer(m: dict[str, Any], check: dict[str, Any], name: str, mid: str
           ) -> dict[str, Any] | None:
    """One models.dev model as a price row, or None when it has no usable price."""
    cost = _obj(m.get("cost"))
    inp, price = _f(cost.get("input")), _f(cost.get("output"))
    if not m.get("tool_call") or not inp or not price or inp < 0 or price < 0:
        return None
    same, read, theirs = _agreed(check, name, mid, (inp, price, _f(cost.get("cache_read"))))
    if not same:
        return None
    limit = _obj(m.get("limit"))
    row = {"inp": inp, "out": price, "cache_read": read,
           "cache_write": _f(cost.get("cache_write")),
           "tiers": _tiers_joined(cost.get("tiers"), theirs) or theirs,
           "context": _i(limit.get("context")), "max_output": _i(limit.get("output")),
           "params": ["tools"], "of": m.get("canonical_model_id")}
    return {k: v for k, v in row.items() if v not in (None, [], "")}


def _tiers_joined(listed: Any, theirs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """models.dev's long-prompt rates, each missing one filled from LiteLLM's."""
    by_size = {t["over"]: t for t in theirs}
    out = []
    for t in listed if isinstance(listed, list) else ():
        kind = _obj(_obj(t).get("tier"))
        if kind.get("type") != "context" or not _i(kind.get("size")):
            continue
        ours = {"over": kind["size"], "inp": t.get("input"), "out": t.get("output"),
                "cache_read": t.get("cache_read"), "cache_write": t.get("cache_write")}
        out.append({**by_size.get(kind["size"], {}),
                    **{k: v for k, v in ours.items() if v is not None}})
    return out


def parse_offers(raw: str | bytes, second: str | bytes | None = None
                 ) -> dict[str, dict[str, dict[str, Any]]]:
    """{provider: {model id: price row}} from models.dev, for the providers adder knows.

    Its prices are already per million. A row at zero is a trial tier or a
    placeholder, not a price, and is dropped rather than read as free.

    `second` is LiteLLM's list. Both are kept by volunteers, so a price the two
    disagree on is dropped: one of them is out of date and nothing says which.
    """
    data = json.loads(raw)
    check = _obj(json.loads(second)) if second is not None else {}
    if not isinstance(data, dict) or not any(p in data for p in PROVIDERS):
        raise FetchFailedError("models.dev: unexpected payload shape")
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for name in PROVIDERS:
        models = _obj(_obj(data.get(name)).get("models"))
        rows = {str(mid): row for mid, m in models.items()
                if (row := _offer(_obj(m), check, name, str(mid))) is not None}
        if rows:
            # Not for a provider whose every price was disputed.
            seen = {str(k).lower() for k in models}
            for mid, row in _litellm_rows(check, name).items():
                if mid.lower() not in seen:
                    rows[mid] = row
            out[name] = rows
    if not out:
        raise FetchFailedError("models.dev: no prices in the answer")
    return out


def fetch_offers(saved: dict[str, Path] | None = None, *, timeout: int = TIMEOUT
                 ) -> tuple[dict[str, dict[str, dict[str, Any]]], str]:
    """(offers, stamp), from the network or from saved captures."""
    if saved is not None:
        check = saved.get("litellm")
        return parse_offers(saved["modelsdev"].read_bytes(),
                            check.read_bytes() if check else None), _now()
    return parse_offers(fetch(MODELS_DEV_URL, timeout=timeout),
                        fetch(LITELLM_URL, timeout=timeout)), _now()


def fetch_hosts(model_id: str, *, timeout: int = TIMEOUT) -> tuple[str, list[Host]]:
    """Every host selling one model, live. Explicit, like `refresh`."""
    return parse_hosts(fetch(
        f"{OPENROUTER_URL}/{urllib.parse.quote(model_id, safe='/:')}/endpoints",
        timeout=timeout))


def _per_m(v: Any) -> float | None:
    """Per-token string -> USD per million, rejecting sentinels.

    Aggregator rows for meta-models (`openrouter/auto` and friends) carry
    negative prices to mean "resolved at request time". Left alone, a negative
    rate sorts first in every ranking and produces a router that recommends
    being paid to run inference.
    """
    f = _f(v)
    if f is None or f < 0:
        return None
    return round(f * 1_000_000, 6)


# --------------------------------------------------------------------------
# Refresh
# --------------------------------------------------------------------------

@dataclass
class SourceResult:
    name: str
    ok: bool
    count: int = 0
    error: str = ""
    origin: str = ""


def refresh(
    *,
    offline_files: dict[str, Path] | None = None,
    timeout: int = TIMEOUT,
    sources: Iterable[str] = ("lmarena", "openrouter"),
) -> tuple[Catalog, list[SourceResult]]:
    """Build a catalog from public data. Returns whatever succeeded.

    Order matters: the aggregator lands first because it carries the structural
    facts (context window, cache rates, tool support), then the arena overlays
    quality and license. Both are unverified; `catalog.load()` puts the
    first-party Claude table on top afterwards.
    """
    offline_files = offline_files or {}
    stamp = _now()
    cat, known = Catalog(), snapshot()
    priced_at: str | None = stamp
    results: list[SourceResult] = []

    def _read(name: str, url: str) -> tuple[bytes, str]:
        p = offline_files.get(name)
        if p is not None:
            return Path(p).read_bytes(), f"file:{p}"
        return fetch(url, timeout=timeout), url

    if "openrouter" in sources:
        try:
            raw, origin = _read("openrouter", OPENROUTER_URL)
            entries = parse_openrouter(raw, stamp=stamp)
            # An answer that lost its prices, or most of its models, is a bad
            # download. Saved, it was the newest catalog and beat the good one.
            # A capture somebody chose may be small, but not empty of prices.
            n = sum(e.priced and e.inp > 0 for e in entries)
            if not n or (origin == OPENROUTER_URL and n < sum(
                    "openrouter" in e.sources for e in known if e.priced and e.inp > 0) / 2):
                raise FetchFailedError(f"openrouter: only {n} priced models in the answer")
            for e in entries:
                cat.add(e)
            results.append(SourceResult("openrouter", True, len(entries), origin=origin))
        except (FetchFailedError, OfflineError, OSError, ValueError) as e:
            results.append(SourceResult("openrouter", False, error=str(e)))
            # Ratings alone are not a catalog: keep the prices there were, and
            # their date, or a refresh that failed would call itself fresh.
            cat = known
            priced_at = known.provenance.get("refreshed_at")

    if "lmarena" in sources:
        try:
            saved = offline_files.get("lmarena")
            if saved is not None:
                boards, origin = parse_arena(Path(saved).read_bytes()), f"file:{saved}"
            else:
                boards, missing = fetch_arena(timeout=timeout)
                origin = f"huggingface.co/datasets/{ARENA_DATASET}"
                if missing:
                    origin += f", no answer for {', '.join(missing)}"
            entries = lmarena_entries(boards, stamp=stamp, aliases={
                a: e.key for e in cat for a in e.aliases})
            for e in entries:
                # The index spells vendors the way the provider table knows them;
                # the arena says `zai` and `moonshot`.
                had = cat.get(e.key)
                cat.add(replace(e, org=had.org, id=had.id, name=had.name)
                        if had and had.org else e)
            results.append(SourceResult(
                "lmarena", True, len(entries),
                origin=f"{origin} ({len(boards)} boards)"))
        except (FetchFailedError, OfflineError, OSError, ValueError) as e:
            results.append(SourceResult("lmarena", False, error=str(e)))

    cat.provenance = {
        "refreshed_at": priced_at,
        "sources": [
            {"name": r.name, "ok": r.ok, "models": r.count,
             "origin": r.origin, "error": r.error}
            for r in results
        ],
    }
    return cat, results
