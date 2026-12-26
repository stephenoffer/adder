"""The models you can use from here, best value first.

`adder pick` ranks the whole catalog, and most of it needs an account the reader does not
have. This asks the agents that are installed what they can run, and ranks only that. No
model is special: the yardstick is the best one *you* have, by Arena rating, so it works
where there is no Claude model at all.

Where a list comes from, because "available" is a claim about somebody's account:

* OpenCode, Kilo Code and Pi have a command that prints it.
* Codex keeps the list its server sent.
* Claude Code takes Anthropic's current models. Your plan may not include all of them.
* Copilot CLI, Goose and Qwen Code have no list, so it is the model you last used there.

`models` (or `--models`) replaces all of that with the ones you name. A model that turns
out not to work is skipped when it is tried, and said to be.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

from adder.core import native
from adder.decide.route.classify import TIER_DIFFICULTY, Tier
from adder.decide.route.select import Need, cost_of, rank, rating_stand_in
from adder.decide.work.streams import RUNNERS, Runner
from adder.pricing.catalog import CODING_BOARDS, Catalog, Entry, load
from adder.pricing.prices import CURRENT

# A listing that needs longer than this is one waiting for a person or a network.
LIST_SECONDS = 60
# What a task of each tier reads, as `adder pick` assumes. It sets the ratio of input to
# output in the comparison, and every candidate is priced on the same one.
READS = {Tier.T0: 8_000, Tier.T1: 20_000, Tier.T2: 60_000, Tier.T3: 120_000}


@dataclass(frozen=True)
class Option:
    """One model that can be used, through the agent that can run it."""

    agent: str
    model: str              # as that agent spells it
    entry: Entry
    rating: float
    # Modelled share of comparisons the best model here wins against this one.
    p_loss: float
    p_fail: float
    run: float              # modelled dollars for the task
    expected: float         # with the chance of redoing it on the best model here
    note: str = ""


def installed(only: str = "") -> list[Runner]:
    """The agents that are on PATH, the one `harness` names first."""
    from adder.core import harness

    first = harness.default()
    found = [r for r in RUNNERS.values() if shutil.which(r.program) and only in ("", r.name)]
    return sorted(found, key=lambda r: r.name != first)


def _asked(runner: Runner) -> list[str]:
    """What the program prints when asked for its models."""
    try:
        done = subprocess.run([shutil.which(runner.program) or runner.program, *(runner.lists or ())],
                              capture_output=True, text=True, errors="replace",
                              stdin=subprocess.DEVNULL, timeout=LIST_SECONDS)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if done.returncode:
        return []
    rows = [line.split() for line in done.stdout.splitlines()]
    if runner.name == "pi":                      # a table: provider, model, and the rest
        return [f"{r[0]}/{r[1]}" for r in rows if len(r) > 2 and r[:2] != ["provider", "model"]]
    return [r[0] for r in rows if len(r) == 1 and "/" in r[0]]


def _codex_models() -> list[str]:
    try:
        d = json.loads((Path.home() / ".codex" / "models_cache.json").read_text(encoding="utf-8"))
        return [m["slug"] for m in d["models"]
                if isinstance(m.get("slug"), str) and m.get("visibility") == "list"]
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return []


def models_of(runner: Runner) -> list[str]:
    """The model ids this agent can be started with, as far as can be told."""
    if runner.lists:
        return _asked(runner)
    if runner.name == "claude-code":
        return list(CURRENT.values())
    listed = _codex_models() if runner.name == "codex" else []
    root = native.root_for(runner.name)
    last = native.latest_model(root) if root and not listed else ""
    return listed or ([last] if last else [])


def available(runners: list[Runner], named: str = "",
              cat: Catalog | None = None) -> tuple[list[tuple[str, str]], list[str]]:
    """(agent, model) pairs to choose from, and the named models nobody here can run.

    `named` is a comma-separated list. `agent:model` says which agent runs it. A bare name
    goes to the agent that lists it, or to the only one installed.
    """
    names = [n.strip() for n in named.split(",") if n.strip()]
    here = {r.name for r in runners}
    pairs: list[tuple[str, str]] = []
    bare: list[str] = []
    lost: list[str] = []
    for n in names:
        agent, _, model = n.partition(":")
        agent = native.canonical(agent) or agent
        if model and agent in RUNNERS:
            # Never given to another agent: that is another account's money.
            if agent in here:
                pairs.append((agent, model))
            else:
                lost.append(n)
        else:
            bare.append(n)
    if names and not bare:
        return pairs, lost
    listed = [(r.name, m) for r in runners for m in models_of(r)]
    if not names:
        return listed, []
    cat = cat or load()

    def same(a: str, b: str) -> bool:
        ea, eb = cat.get(a), cat.get(b)
        return a == b or (ea is not None and eb is not None and ea.key == eb.key)

    for n in bare:
        hit = next((p for p in listed if same(p[1], n)), None)
        if hit is None and len(runners) == 1:
            hit = (runners[0].name, n)
        if hit:
            pairs.append(hit)
        else:
            lost.append(n)
    return pairs, lost


def ranked(pairs: list[tuple[str, str]], tier: Tier,
           cat: Catalog | None = None) -> tuple[list[Option], list[str]]:
    """The usable ones by expected cost, and why each of the others was left out.

    The bar is `adder pick`'s: within 150 points of the best one here on ordinary work,
    more on easy work and less on hard. `policy`'s own for a substitute is 40 to 120
    points, and with a frontier model available it left that model alone on the list.
    """
    cat = cat or load()
    chosen: dict[str, tuple[str, str, Entry, str]] = {}
    out = []
    for agent, model in pairs:
        e = cat.get(model)
        if e is None or not e.priced:
            out.append(f"{model}: no price known")
            continue
        bar = rating_stand_in(cat, e)
        if bar.rating() is None:
            out.append(f"{model}: no Arena rating")
            continue
        note = ""
        if bar is not e:
            note = f"not rated yet; {bar.id}'s rating is used"
            e = replace(e, elo=bar.elo, elo_lo=bar.elo_lo, elo_hi=bar.elo_hi)
        # First agent wins, and that is the one the user drives.
        chosen.setdefault(e.key, (agent, model, e, note))
    entries = [c[2] for c in chosen.values()]
    if not entries:
        return [], out
    # One scale for all of them, the coding board wherever two are on it. Taking the board
    # that rated the most put the comparison on chat, where 400 points separate a frontier
    # model from a 12B one, and small old models came out as the best value for code.
    board = next((b for b in CODING_BOARDS
                  if sum(e.board_key(b) is not None for e in entries) >= min(2, len(entries))), "")
    rated = [e for e in entries if e.board_key(board)]
    out += [f"{c[1]}: not rated on Arena's {board or 'coding'} board, where the others are"
            for c in chosen.values() if c[2] not in rated]
    if not rated:
        return [], out
    best = max(rated, key=lambda e: (e.elo[e.board_key(board) or ""], e.key))
    need = Need(est_read_tokens=READS[tier], difficulty=TIER_DIFFICULTY[tier],
                reference=best.id, session_model=best.id, harness="any")
    pool = Catalog(rated)
    top = cost_of(best, need).subagent
    options = []
    for p in rank(need, cat=pool, limit=len(rated)):
        agent, model, _, note = chosen[p.entry.key]
        own = p.entry.key == best.key
        loss, fail = (0.0, 0.0) if own else (p.p_loss, p.p_fail)
        if loss is None or fail is None or p.rating is None:
            continue
        run = cost_of(p.entry, need, session=best).subagent
        options.append(Option(agent, model, p.entry, p.rating, loss, fail, run,
                              run + fail * top, note))
    used = {o.entry.key for o in options}
    out += [f"{chosen[e.key][1]}: rated too far below {best.id} for this task, or its window "
            "is too small" for e in rated if e.key not in used]
    return sorted(options, key=lambda o: (o.expected, o.model)), out


def after(options: list[Option], tried: list[Option], *, full: bool, last: bool) -> Option | None:
    """What to try next. `full`: the last one ran out of room. `last`: the final try.

    Something better than the model that failed, if there is one. Otherwise the best of
    the rest: another model that clears the bar may well not get stuck in the same place.
    """
    now = tried[-1]
    left = [o for o in options if o not in tried]
    if full:
        left = [o for o in left if (o.entry.context or 0) > (now.entry.context or 0)]
    better = [o for o in left if o.p_loss < now.p_loss]
    if better and not last:
        return better[0]
    # On the last try cost is no longer the point: another failure wastes all of them.
    return min(left, key=lambda o: o.p_loss, default=None)
