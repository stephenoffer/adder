"""`adder hosts MODEL`: which provider to run an open-weight model on, from here.

`adder pick` chooses a model and prices it at one host's rates. For an
open-weight model that is half the decision. The same weights are on sale at a
dozen hosts, the list price sorts them one way, and the rest of a long session
sorts them another. This prints both orders and says when they disagree.

It ends with the block to paste into the request, because a gateway left to
itself balances load across hosts on its own criteria. A cache belongs to one
host, so each move re-bills the whole prompt at full price; the `cold` column is
that, on every turn.
"""

from __future__ import annotations

import argparse
import json
import sys

from adder.pricing import hosts as _hosts
from adder.pricing.catalog import load, normalize_key
from adder.pricing.registry import offers
from adder.util import render


def _slug(name: str) -> str | None:
    """The gateway's id for a model, or None when there is not one to use."""
    e = load(include_first_party=False).get(name)
    if e is not None and "/" in e.id:
        return e.id
    return name if "/" in name else None


def _session(a: argparse.Namespace) -> tuple[_hosts.Session, str]:
    """The session to price: what was passed, then the live one, then defaults."""
    d = _hosts.Session()
    ctx, turns, out, basis = d.context, d.turns, d.out, "default session shape"
    if a.context is None or a.remaining is None:
        try:
            from adder.measure.session.live import analyse, current_session

            if (s := current_session()) is not None:
                r = analyse(s)
                ctx, turns = r.context, max(1, round(r.carry_turns))
                out = r.out_per_turn or out
                basis = "your current session"
        except Exception:
            pass        # no readable session; the defaults stand and are named
    if a.context is not None and a.remaining is not None:
        basis = "the numbers you passed"
    return _hosts.Session(
        context=ctx if a.context is None else a.context,
        turns=max(1, turns if a.remaining is None else a.remaining),
        growth=a.growth, out=out if a.out_tokens is None else a.out_tokens,
        hit=a.hit), basis


def _callable(h: _hosts.Host) -> str:
    """The id LiteLLM can call this host by, or an empty string."""
    return "" if h.litellm.split("/")[0] in _hosts.NOT_IN_LITELLM else h.litellm


def litellm_config(name: str, ranked: list[_hosts.Ranked]) -> dict | None:
    """A LiteLLM proxy config that stays on the cheapest direct provider.

    The second provider is a fallback under its own name and not a second entry
    under the first: LiteLLM spreads calls over entries that share a name, and
    each move leaves the prompt cache behind. Keys come from the environment.
    """
    slugs = [s for r in ranked if (s := _callable(r.host))]
    if not slugs:
        return None
    other = next((x for x in slugs if x.split("/")[0] != slugs[0].split("/")[0]), None)
    config: dict = {"model_list": [{"model_name": name, "litellm_params": {"model": slugs[0]}}]}
    if other:
        config["model_list"].append(
            {"model_name": f"{name}-fallback", "litellm_params": {"model": other}})
        config["router_settings"] = {"fallbacks": [{name: [f"{name}-fallback"]}]}
    return config


def routing_block(ranked: list[_hosts.Ranked]) -> dict:
    """The gateway `provider` object that keeps a session on the chosen host.

    An explicit order switches off the gateway's own sticky routing, which is
    harmless: the first host is tried first on every request, so the session
    stays there and moves only when it fails. The second is a different company,
    since two endpoints of one tend to go down together.
    """
    first = ranked[0].host.tag
    other = [r.host.tag for r in ranked[1:]
             if r.host.tag.split("/")[0] != first.split("/")[0]]
    return {"provider": {"order": [first, *other[:1]],
                         "allow_fallbacks": True}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="adder hosts",
        description="rank the hosts of an open-weight model by what the rest of "
                    "this session would cost on each")
    ap.add_argument("model")
    ap.add_argument("--context", type=int, default=None, help="prompt tokens now")
    ap.add_argument("--remaining", type=int, default=None, help="model calls left")
    ap.add_argument("--growth", type=int, default=_hosts.Session.growth,
                    help="tokens each turn adds to the prompt (default %(default)s)")
    ap.add_argument("--out-tokens", type=int, default=None,
                    help="tokens generated per turn")
    ap.add_argument("--hit", type=float, default=_hosts.Session.hit,
                    help="share of the old prompt a warm host serves from cache "
                         "(default %(default)s; nobody publishes this per host)")
    ap.add_argument("--min-bits", type=int, default=0,
                    help="ignore hosts serving fewer bits per weight, or not saying")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if not 0.0 <= a.hit <= 1.0:
        ap.error("--hit is a share, between 0 and 1")

    slug = _slug(a.model)
    found, stamp = _hosts.load(slug) if slug else ([], "")
    gateway = bool(found)
    direct = offers()
    entry = load(include_first_party=False).get(a.model)
    found = found + direct.of(entry.key if entry else normalize_key(a.model))
    if not found:
        name = slug or a.model
        print(f"adder hosts: no saved hosts for {name!r}.\n"
              f"Fetch them with `adder models refresh --hosts {name}`.", file=sys.stderr)
        return 2
    s, basis = _session(a)
    ranked, ruled_out = _hosts.rank(found, s, min_bits=a.min_bits)
    if not any(not r.host.litellm for r in ranked):
        block = None
    else:
        block = routing_block([r for r in ranked if not r.host.litellm])

    config = litellm_config((slug or a.model).split("/")[-1], ranked)

    flip = _hosts.flips_at(found, s, min_bits=a.min_bits)

    if a.json:
        print(json.dumps({
            "model": slug, "fetched_at": stamp, "basis": basis,
            "session": {"context": s.context, "turns": s.turns, "growth": s.growth,
                        "out": s.out, "hit": s.hit},
            "hosts": [{"tag": r.host.tag, "cost": round(r.cost, 4),
                       "cold": round(r.cold, 4), "inp": r.host.entry.inp,
                       "out": r.host.entry.out, "cache_read": r.host.entry.cache_read,
                       "context": r.host.entry.context,
                       "quantization": r.host.quantization, "uptime": r.host.uptime,
                       "litellm": _callable(r.host) or None}
                      for r in ranked],
            "ruled_out": [{"tag": h.tag, "why": why} for h, why in ruled_out],
            "flips_at": {"hit": flip[0], "tag": flip[1].tag} if flip else None,
            "routing": block, "litellm_config": config}, indent=1))
        return 0 if ranked else 1

    print(f"{slug or a.model}  |  {len(found)} host{'' if len(found) == 1 else 's'}, "
          f"fetched {(stamp or direct.fetched_at)[:10] or 'unknown'}")
    print(f"{s.context:,} tok now, {s.turns} turns left, +{s.growth:,} tok and "
          f"{s.out:,} out per turn  ({basis})\n")
    if not ranked:
        print("no host can run this session:")
        for h, why in ruled_out:
            print(f"  {h.tag}: {why}")
        return 1

    rows = [[r.host.tag[:64], render.money(r.cost), render.money(r.cold),
             f"{r.host.entry.inp:g}",
             f"{r.host.entry.cache_read:g}" if r.host.discounts_cache else "none",
             f"{r.host.entry.out:g}", r.host.quantization or "?",
             f"{r.host.uptime:.1f}%" if r.host.uptime is not None else "?"]
            for r in ranked[:a.limit]]
    print("\n".join(render.table(
        rows, ["host", "session", "cold", "$in", "$cached", "$out", "bits", "uptime"],
        align="<>>>>><>")))
    if len(ranked) > a.limit:
        print(f"... {len(ranked) - a.limit} more (--limit)")
    print()

    best = ranked[0]
    listed = min(ranked, key=lambda r: (r.host.entry.inp or 0.0, r.cost))
    if listed.host.tag != best.host.tag and listed.cost > best.cost * 1.05:
        print(f"The lowest input price is {listed.host.tag}, and this session would cost "
              f"{listed.cost / best.cost:.1f}x as much there: it re-reads "
              f"{s.context:,}+ tokens a turn.")
    if flip:
        print(f"This holds while at least {flip[0] + 0.01:.0%} of the old prompt comes from "
              f"cache. Below that, {flip[1].tag} is cheaper. No host publishes its hit rate; "
              "`cached_tokens` in your own responses does.")
    if best.host.bits is not None and best.host.bits < 8:
        print(f"{best.host.tag} serves {best.host.quantization}. Ratings do not say which "
              "precision they were earned at; --min-bits 8 drops these.")
    for h, why in ruled_out[:4]:
        print(f"ruled out: {h.tag} ({why})")
    print(f"\nsession: after the first turn, {s.hit:.0%} of the old prompt is read from cache.")
    print("cold:    no turn does, as when a gateway moves you between hosts.")
    if config:
        print("\nTo use the cheapest direct provider LiteLLM supports, as a LiteLLM proxy config "
              "(JSON is valid YAML):")
        print(json.dumps(config, indent=2))
        print("Keys come from the environment. Azure also needs your deployment name and "
              "api_base.")
    if block:
        print("\nTo stay on the cheapest one OpenRouter routes to, add this to the request:"
              if best.host.litellm else
              "\nTo stay on it, add this to the request (OpenRouter):")
        print("  " + json.dumps(block))
    if not gateway and slug:
        print(f"\nOpenRouter's own hosts are not in this list; `adder models refresh "
              f"--hosts {slug}` adds them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
