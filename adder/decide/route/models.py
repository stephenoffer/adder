"""Browse the catalog, refresh it, and check the hardcoded ladder against it.

`adder models` is the answer to "what can this thing route to today". Five views:

    adder models                what is in the catalog, by value
    adder models refresh        pull the public sources (the only networked command)
    adder models show <name>    everything known about one model
    adder models ladder         the hardcoded tier ladder vs what the data says
    adder models local <name>   a price for a model you serve yourself

`ladder` is the one that matters over time. adder ships a three-rung
ladder -- Haiku, Sonnet, Opus -- written into `classify.py` as constants. Those
constants are correct on the day they are written and quietly wrong afterwards:
a new model lands, prices move, an intro rate expires, and adder keeps
dispatching to last quarter's tier. `ladder` re-derives each rung from the
catalog and prints the drift, so the staleness is visible instead of silent.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from adder.core.harness import LADDER_BANDS
from adder.decide.route.select import Need, cost_of
from adder.pricing.catalog import Catalog, Entry, claude_drift, load, user_cache

_PURPOSE = {
    "T0": "lookups, searches, read-only triage",
    "T1": "scoped edits, mechanical refactors, tests",
    "T2": "multi-file, ambiguous, long-horizon",
}
# (rung, ceiling on input $/Mtok, what the rung is for). The ceilings are the
# ones `harness.vendor_ladder` derives a Codex or Gemini ladder from, so this
# report and the dispatcher cannot disagree about where a band ends.
BANDS = (*((rung, ceiling, _PURPOSE[rung]) for rung, ceiling in LADDER_BANDS),
         ("T2", 99.0, _PURPOSE["T2"]))


def _fmt_price(v: float | None) -> str:
    return "-" if v is None else f"{v:>6.2f}"


def _row(e: Entry, rating: float | None) -> str:
    lic = "open" if e.open_weights else ("prop" if e.license else "?")
    ctx = f"{e.context // 1000}K" if e.context else "-"
    return (f"{e.id[:36]:<36} {_fmt_price(e.inp)} {_fmt_price(e.out)} "
            f"{ctx:>7} {lic:<5} {(f'{rating:,.0f}' if rating else '-'):>6}")


def cmd_list(cat: Catalog, a: argparse.Namespace) -> int:
    entries = cat.find(
        org=a.org,
        open_weights=True if a.open_weights else None,
        needs_tools=a.tools,
        min_context=a.min_context,
        priced_only=not a.include_unpriced,
        rated_only=not a.include_unrated,
    )
    if a.json:
        print(json.dumps([e.to_json() for e in entries], indent=1))
        return 0

    rated = [(e, e.rating()) for e in entries]
    rated.sort(key=lambda t: -(t[1] or 0))
    age = cat.age_days()
    src = cat.provenance.get("sources") or []
    when = cat.provenance.get("refreshed_at", "never")
    print(f"{len(cat)} models in the catalog  |  refreshed {when}"
          + (f"  ({age:.0f}d ago)" if age is not None else ""))
    if src:
        print("  sources: " + ", ".join(
            f"{s['name']}{'' if s.get('ok') else ' (FAILED)'}" for s in src))
    if cat.is_stale():
        print("  ! stale; run `adder models refresh`")
    print()
    print(f"{'model':<36} {'$in':>6} {'$out':>6} {'ctx':>7} {'lic':<5} {'elo':>6}")
    for e, r in rated[:a.limit]:
        print(_row(e, r))
    if len(rated) > a.limit:
        print(f"... {len(rated) - a.limit} more (--limit)")
    return 0


def cmd_show(cat: Catalog, a: argparse.Namespace) -> int:
    e = cat.get(a.name)
    if e is None:
        near = [x.key for x in cat if a.name.lower().replace("/", "-") in x.key][:8]
        print(f"no model matching {a.name!r} in the catalog")
        if near:
            print("  close: " + ", ".join(near))
        return 1
    if a.json:
        print(json.dumps(e.to_json(), indent=1))
        return 0
    print(f"{e.id}   ({e.org or 'unknown org'}, {e.license or 'license unknown'})")
    print(f"  price      ${e.inp}/M in, ${e.out}/M out"
          + (f", ${e.cache_read}/M cached read" if e.cache_read is not None
             else ", cache rates not published"))
    for t in e.tiers:
        print(f"  over {t.over:,} tok of prompt: ${t.inp if t.inp is not None else e.inp}/M in, "
              f"${t.out if t.out is not None else e.out}/M out, on the whole request")
    print(f"  context    {e.context:,} tok" if e.context else "  context    unknown")
    if e.max_output:
        print(f"  max out    {e.max_output:,} tok")
    if e.elo:
        for board, v in sorted(e.elo.items(), key=lambda kv: -kv[1]):
            lo, hi = e.elo_lo.get(board), e.elo_hi.get(board)
            # The interval is the difference between a rating and a claim. A
            # 17-point lead between two overlapping bars is not a lead, and a
            # reader cannot tell without seeing them.
            span = f"  95% [{lo:,.0f}, {hi:,.0f}]" if lo is not None and hi is not None else ""
            print(f"  elo        {v:,.0f}{span}  ({board}, {e.votes:,} votes)")
        if e.rating_variant:
            print(f"  rated as   {e.rating_variant}"
                  + ("   (a reasoning-effort variant; the price above is the "
                     "model's default)" if not e.rating_variant.endswith(e.key) else ""))
    if e.agent:
        wrote = (f", {e.agent.out_tokens:,.0f} output tokens a task"
                 if e.agent.out_tokens else "")
        print(f"  agent      {e.agent.score:+.2f}  95% [{e.agent.lo:+.2f}, {e.agent.hi:+.2f}]"
              f"  (as {e.agent.variant}{wrote})")
    for label, v in (("intelligence", e.intelligence), ("coding", e.coding),
                     ("agentic", e.agentic)):
        if v is not None:
            print(f"  {label:<10} {v}")
    if e.modalities:
        print(f"  inputs     {', '.join(e.modalities)}")
    if e.params:
        print(f"  supports   {', '.join(sorted(e.params)[:12])}")
    print(f"  released   {e.released or 'unknown'}")
    print(f"  sources    {', '.join(e.sources) or 'none'}"
          f"{'  (verified)' if e.verified else '  (unverified prices)'}")
    return 0


def _harness_default() -> str:
    from adder.core import harness as _h
    return _h.default()


def _harness_names() -> list[str]:
    from adder.core import harness as _h
    return _h.names()


def _reference_for(h) -> str:
    """The "do it properly" model to compare a ladder against.

    Anchored on the harness rather than hardcoded, because the reference has to
    be a model the harness can actually run as its main session. Comparing a
    Codex ladder against Claude Opus measures the gap to a placement that user
    does not have.
    """
    from adder.core import settings as _settings
    from adder.pricing.registry import candidates

    # The configured session model, not a literal. A harness that routes freely
    # has no vendor to anchor on, so the honest anchor is the model this machine
    # says it runs -- which is the whole point of the `model` setting.
    fallback = _settings.session_model()
    if not h.pins_main_session:
        return fallback
    best = candidates(org=h.main_session_org, needs_tools=True, priced_only=True)
    return best[-1].id if best else fallback


def cmd_ladder(cat: Catalog, a: argparse.Namespace) -> int:
    """Re-derive each rung from the catalog and show the drift."""
    from adder.core import harness as _harness
    from adder.decide.route.classify import ladder as _ladder

    LADDER = _ladder()

    h = _harness.get(a.harness)
    need = Need(context_tokens=a.context, remaining_turns=a.remaining,
                est_read_tokens=a.read_tokens, harness=a.harness)
    ref = cat.get(_reference_for(h))

    rows = []
    for rung, ceiling, purpose in BANDS:
        current = LADDER.get(rung, "")
        cands = [
            e for e in cat.find(needs_tools=True, priced_only=True, rated_only=True,
                                min_context=a.read_tokens + 8_000)
            if e.inp is not None and e.inp <= ceiling
            and h.allows_main_session(e.org)
        ]
        # Within a price band the rung should hold the strongest model, not the
        # cheapest: the band already bought the saving.
        cands.sort(key=lambda e: -(e.rating() or 0))
        best = cands[0] if cands else None
        # One model has several ids: `gpt-6.2-sol` to Codex, `openai/gpt-6.2-sol`
        # to a gateway. Compared as strings they read as drift.
        now = cat.get(current) if current else None
        if best is not None and now is not None and now.key == best.key:
            best = replace(best, id=current)
        rows.append((rung, purpose, ceiling, current, best))

    if a.json:
        print(json.dumps([{
            "rung": r, "purpose": p, "max_input_price": c, "current": cur,
            "suggested": (b.id if b else None),
            "suggested_elo": (b.rating() if b else None),
            "drift": bool(b and b.id != cur),
        } for r, p, c, cur, b in rows], indent=1))
        return 0

    print(f"harness={a.harness}  |  band ceiling is input $/Mtok\n")
    print(f"{'rung':<5} {'hardcoded':<22} {'catalog says':<22} {'elo':>6}  purpose")
    drift = 0
    for rung, purpose, _ceiling, current, best in rows:
        sug = best.id if best else "-"
        elo = f"{best.rating():,.0f}" if best and best.rating() else "-"
        mark = " " if (best and best.id == current) or best is None else "*"
        if mark == "*":
            drift += 1
        print(f"{rung:<5} {current:<22} {mark}{sug:<21} {elo:>6}  {purpose}")
    print()
    if drift:
        print(f"* {drift} rung(s) differ from the constants in classify.py.")
        print("  Drift is not automatically an upgrade: a rung is only worth")
        print("  changing if the new model also holds the context and its price")
        print("  survives `adder savings` on your own history.")
    else:
        print("Ladder matches the catalog.")

    from adder.decide.route.classify import ladder_warnings

    for w in ladder_warnings():
        print(f"\n!  {w}")

    if ref is not None and not h.pins_main_session:
        c = cost_of(ref, need)
        print(f"\nreference {ref.id}: ${c.best:,.3f} for this shape of task")
    return 0


def cmd_refresh(a: argparse.Namespace) -> int:
    """Pull the public sources. The one command in the tool that uses a socket.

    Imported here rather than at module scope so that `adder models list` -- and
    every other report -- cannot reach the network even by accident.
    """
    from adder.pricing.sources import refresh

    # `--if-stale` exists so this can be wired into a cron job or a session
    # hook without hammering two public endpoints on every invocation. The
    # check is local: it reads the catalog already on disk and returns before
    # any socket is opened.
    if a.if_stale:
        current = load()
        age = current.age_days()
        if not current.is_stale(max_age_days=a.max_age):
            print(f"catalog is {age:.0f}d old (limit {a.max_age:.0f}d); "
                  "nothing to do")
            return 0
        print(f"catalog is {'missing' if age is None else f'{age:.0f}d old'}; "
              "refreshing")

    if a.hosts:
        return _refresh_hosts(a)

    offline = {}
    for spec in a.from_files:
        name, _, path = spec.partition("=")
        if not path:
            print(f"bad --from {spec!r}; expected NAME=PATH")
            return 2
        offline[name] = Path(path)

    # Before the catalog, and reported beside it: a failure here leaves the
    # previous provider prices standing.
    offered = _refresh_offers(offline, a.timeout) if not a.out else None
    offline = {k: v for k, v in offline.items() if k not in ("modelsdev", "litellm")}
    if a.from_files and not offline:
        print(offered or "")
        return 0 if offered and offered.lstrip().startswith("ok") else 1

    cat, results = refresh(offline_files=offline, timeout=a.timeout)
    if not any(r.ok for r in results):
        for r in results:
            print(f"  ! {r.name}: {r.error}")
        print("no source succeeded; catalog left unchanged")
        return 1

    out = a.out or user_cache()
    cat.save(out)
    if a.json:
        print(json.dumps({"path": str(out), "models": len(cat),
                          "sources": cat.provenance["sources"]}, indent=1))
        return 0
    for r in results:
        print(f"  {'ok ' if r.ok else 'FAIL'} {r.name:<12} "
              f"{f'{r.count} models  {r.origin}' if r.ok else r.error}")
    if offered:
        print(offered)
    both = len([e for e in cat if e.priced and e.rating() is not None])
    print(f"\n{len(cat)} models -> {out}")
    print(f"  {len([e for e in cat if e.priced])} priced, "
          f"{len([e for e in cat if e.rating() is not None])} rated, {both} both")
    print("  prices from an aggregator are unverified; first-party Claude rates "
          "still come from prices.py")
    if not a.out:
        for line in claude_drift():
            print(f"  ! {line}")
    return 0


def _refresh_offers(saved: dict[str, Path], timeout: int) -> str | None:
    """Update what each provider charges direct. Returns the line to print.

    Skipped when captures were passed and this one was not among them: a replay
    is how somebody runs this without a network.
    """
    from adder.pricing.hosts import BUNDLED_OFFERS, save_offers
    from adder.pricing.sources import FetchFailedError, OfflineError, fetch_offers

    if saved and "modelsdev" not in saved:
        return None
    try:
        rows, stamp = fetch_offers(saved or None, timeout=timeout)
    except (FetchFailedError, OfflineError, OSError, ValueError) as e:
        return f"  FAIL {'models.dev':<12} {e}"
    # A live answer that lost half the list is a bad download, and saving it
    # would outrank the good one for being newer.
    had = json.loads(BUNDLED_OFFERS.read_text(encoding="utf-8"))["providers"]
    if not saved and sum(map(len, rows.values())) < sum(map(len, had.values())) / 2:
        return f"  FAIL {'models.dev':<12} less than half the known prices; list left unchanged"
    path = save_offers(rows, stamp)
    return (f"  ok  {'models.dev':<12} {sum(map(len, rows.values()))} prices from "
            f"{len(rows)} providers  {path}")


def _refresh_hosts(a: argparse.Namespace) -> int:
    """Fetch who sells each named model, and leave the catalog alone."""
    from adder.decide.route.hosts import _slug
    from adder.pricing import hosts
    from adder.pricing.sources import FetchFailedError, OfflineError, _now, fetch_hosts

    failed = 0
    for name in a.hosts:
        slug = _slug(name)
        try:
            if slug is None:
                raise FetchFailedError("not in the catalog; use its OpenRouter id, vendor/model")
            mid, got = fetch_hosts(slug, timeout=a.timeout)
        except (FetchFailedError, OfflineError, ValueError) as e:
            print(f"  FAIL {name}: {e}")
            failed += 1
            continue
        # Saved under the id that was asked for: `adder hosts` looks it up the
        # same way, and the endpoint may answer with a canonical spelling.
        path = hosts.save(slug, got, _now())
        print(f"  ok   {mid}: {len(got)} host{'' if len(got) == 1 else 's'} -> {path}")
    return 1 if failed else 0


def _tps(v: str) -> float:
    n = float(v)
    if not 0 < n < float("inf"):
        raise argparse.ArgumentTypeError("must be a positive number")
    return n


def cmd_local(a: argparse.Namespace) -> int:
    """Print a price for a model served on hardware the user pays for by the hour.

    Tokens on your own GPU have no list price, and there are two wrong answers
    on offer: zero, and what an API charges for the same weights. The hourly
    cost divided by the throughput you sustain is the right one. It is printed,
    not saved: the file it belongs in is the user's to edit.
    """
    from adder.pricing.catalog import local_key

    def per_m(tps: float) -> float:
        return round(a.per_hour / 3600.0 / tps * 1_000_000, 6)

    entry = {"key": local_key(a.name), "id": a.name, "org": "self-hosted",
             "license": "open weights", "inp": per_m(a.input_tps),
             "out": per_m(a.output_tps), "context": a.context, "params": ["tools"],
             "sources": ["self-hosted"]}
    if a.cached_tps:
        entry["cache_read"] = per_m(a.cached_tps)
    print(json.dumps({"schema": 1, "models": [entry]}, indent=1))
    print("\nSave that as .adder/catalog.json here, or add the model to the one you have.\n"
          "Use the throughput you sustain, not the peak: an idle GPU bills the same hour."
          + ("" if a.cached_tps else
             "\nNo --cached-tps, so every re-read is priced as a full prefill."),
          file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="adder models",
                                 description="browse and refresh the model catalog")
    sub = ap.add_subparsers(dest="cmd")

    p_list = sub.add_parser("list", help="what is in the catalog (default)")
    for p in (p_list, ap):
        p.add_argument("--org", default=None, help="filter by organisation")
        p.add_argument("--open-weights", action="store_true")
        p.add_argument("--tools", action="store_true", help="tool-use capable only")
        p.add_argument("--min-context", type=int, default=0)
        p.add_argument("--include-unrated", action="store_true")
        p.add_argument("--include-unpriced", action="store_true")
        p.add_argument("--limit", type=int, default=25)
        p.add_argument("--json", action="store_true")

    p_show = sub.add_parser("show", help="everything known about one model")
    p_show.add_argument("name")
    p_show.add_argument("--json", action="store_true")

    p_lad = sub.add_parser("ladder", help="hardcoded tier ladder vs the catalog")
    p_lad.add_argument("--harness", default=_harness_default(),
                       choices=_harness_names(),
                       help="agent runtime; pinning harnesses restrict the "
                            "ladder to their own vendor")
    p_lad.add_argument("--context", type=int, default=200_000)
    p_lad.add_argument("--remaining", type=int, default=100)
    p_lad.add_argument("--read-tokens", type=int, default=40_000)
    p_lad.add_argument("--json", action="store_true")

    p_loc = sub.add_parser("local", help="price a model you serve yourself, from what "
                                         "the hardware costs an hour")
    p_loc.add_argument("name", help="the id your agent logs, e.g. ollama/qwen3-coder:30b")
    p_loc.add_argument("--per-hour", type=_tps, required=True, metavar="USD",
                       help="what the machine costs an hour, running this")
    p_loc.add_argument("--input-tps", type=_tps, required=True,
                       help="prompt tokens a second it sustains")
    p_loc.add_argument("--output-tps", type=_tps, required=True,
                       help="output tokens a second it sustains, across all requests")
    p_loc.add_argument("--cached-tps", type=_tps, default=None,
                       help="prompt tokens a second on a prefix-cache hit")
    p_loc.add_argument("--context", type=int, required=True, help="context window")

    p_ref = sub.add_parser("refresh",
                           help="pull public sources (the only networked command)")
    p_ref.add_argument("--from", dest="from_files", action="append", default=[],
                       metavar="NAME=PATH",
                       help="replay a saved capture instead of fetching "
                            "(lmarena=arena.json, openrouter=models.json, "
                            "modelsdev=api.json, litellm=prices.json)")
    p_ref.add_argument("--hosts", action="append", default=[], metavar="MODEL",
                       help="fetch who sells this model and at what price, for "
                            "`adder hosts`, instead of the catalog")
    p_ref.add_argument("--out", type=Path, default=None)
    p_ref.add_argument("--timeout", type=int, default=30)
    p_ref.add_argument("--json", action="store_true")
    p_ref.add_argument("--if-stale", action="store_true",
                       help="only fetch when the catalog is older than --max-age")
    p_ref.add_argument("--max-age", type=float, default=21.0,
                       metavar="DAYS", help="staleness threshold (default 21)")

    a = ap.parse_args(argv)
    if a.cmd == "refresh":
        return cmd_refresh(a)
    if a.cmd == "local":
        return cmd_local(a)
    cat = load()
    if a.cmd == "show":
        return cmd_show(cat, a)
    if a.cmd == "ladder":
        return cmd_ladder(cat, a)
    return cmd_list(cat, a)


if __name__ == "__main__":
    raise SystemExit(main())
