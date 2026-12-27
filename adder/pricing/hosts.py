"""One open-weight model, many hosts: which one is cheapest for *this* session.

Open weights are sold by whoever runs them, and the hosts disagree about more
than the headline price. A gateway's model page quotes one of them. When this was
written Kimi K3 was listed at $0.19 per million input by a host that charges
$0.18 to re-read those tokens from cache, and at $1.18 by one that charges
$0.12. A coding session re-reads its whole context every turn, so over 120 turns
from 150K tokens the host with six times the list price costs $4.01 and the
cheap-looking one $5.34. Lose the cache and the order reverses: $30 against $6.

So a host is priced on the turns a session still has to run. The arithmetic is
the carry term the rest of this package is built on, applied to one model's
price lists side by side.

What it does not know
---------------------
* **Whether a host's cache hits as often as it could.** Nobody publishes a hit
  rate per host. Every host is given the same one, and `cold` is
  printed beside it: what the session costs if every turn lands on a host that
  has not seen it. `flips_at` says how low the rate can go before the
  recommendation changes.
* **Whether two hosts serve the same quality.** `fp4` is a different set of
  numbers from the `fp8` the arena probably rated. Quantization is carried on
  the row and never folded into the cost.

This module reads a file. `sources.fetch_hosts` is what opens the socket, behind
`adder models refresh --hosts MODEL`.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from adder.pricing.catalog import Entry, home, normalize_key, served_name

M = 1_000_000.0
SCHEMA = 1


@dataclass(frozen=True)
class Host:
    """One provider's offer of one model."""

    tag: str                    # what a gateway's `provider.order` takes
    entry: Entry                # its price list, window and tiers
    quantization: str = ""      # fp8, int4, ... or "" when undeclared
    uptime: float | None = None  # percent, last day
    litellm: str = ""           # the id LiteLLM calls it by, when sold direct

    @property
    def bits(self) -> int | None:
        """Bits per weight, or None when the host does not say."""
        m = re.search(r"(\d+)$", self.quantization)
        return int(m.group(1)) if m else None

    @property
    def discounts_cache(self) -> bool:
        e = self.entry
        return e.cache_read is not None and e.inp is not None and e.cache_read < e.inp

    def to_json(self) -> dict[str, Any]:
        return {"tag": self.tag, "entry": self.entry.to_json(),
                "quantization": self.quantization, "uptime": self.uptime}

    @staticmethod
    def from_json(d: dict[str, Any]) -> Host:
        up = d.get("uptime")
        return Host(str(d["tag"]), Entry.from_json(d["entry"]),
                    str(d.get("quantization") or ""),
                    float(up) if isinstance(up, (int, float)) else None)


@dataclass(frozen=True)
class Session:
    """The rest of a session, as the four numbers a host's bill depends on."""

    context: int = 100_000      # tokens in the prompt now
    turns: int = 100            # model calls left
    growth: int = 1_000         # tokens each turn adds to the prompt
    out: int = 400              # tokens each turn generates
    # Share of the old prompt a warm host serves from cache. MODELLED: `adder
    # carry` measured re-reads at 0.115x input against a published 0.10x, which
    # is a miss rate of 1.3% with writes at 1.25x. At a perfect 1.0 the ranking
    # favoured hosts that win only when nothing ever misses.
    hit: float = 0.98


def session_cost(e: Entry, s: Session, *, warm: bool = True) -> float | None:
    """What a host bills for the rest of the session, moving to it now.

    The first turn is always cold: a cache belongs to the host that wrote it. A
    host that publishes no cached rate bills every turn in full, which is what
    it charges. None when the model has no price or the session outgrows the
    window before it ends.
    """
    peak = s.context + s.growth * max(0, s.turns - 1)
    if not e.priced or e.context is None or peak + s.out > e.context:
        return None
    total, seen = 0.0, 0
    for i in range(s.turns):
        prompt = s.context + s.growth * i
        r = e.at_prompt(prompt)
        inp = r.inp or 0.0
        # A write premium counts only above the input rate. Below it the field
        # holds a storage price; see `registry.split_write_and_storage`.
        write = max(inp, r.cache_write or 0.0)
        read = inp if r.cache_read is None else min(inp, r.cache_read)
        cached = seen * s.hit if warm else 0.0
        total += (cached * read + (prompt - cached) * write + s.out * (r.out or 0.0)) / M
        seen = prompt
    return total


@dataclass(frozen=True)
class Ranked:
    host: Host
    cost: float
    cold: float


def rank(hosts: Iterable[Host], s: Session, *, min_bits: int = 0
         ) -> tuple[list[Ranked], list[tuple[Host, str]]]:
    """Hosts by what the rest of the session costs, and the ones ruled out."""
    ok: list[Ranked] = []
    out: list[tuple[Host, str]] = []
    for h in hosts:
        if min_bits and (h.bits or 0) < min_bits:
            out.append((h, (f"{h.quantization or 'undeclared precision'}, "
                            f"under {min_bits} bits")))
            continue
        cost = session_cost(h.entry, s)
        cold = session_cost(h.entry, s, warm=False)
        if cost is None or cold is None:
            window = h.entry.context
            out.append((h, "no published price" if not h.entry.priced else
                        f"window {window:,} is too small" if window else
                        "no published window"))
            continue
        ok.append(Ranked(h, cost, cold))
    ok.sort(key=lambda r: (r.cost, r.host.tag))
    return ok, out


def flips_at(hosts: Iterable[Host], s: Session, *, min_bits: int = 0
             ) -> tuple[float, Host] | None:
    """The highest cache-hit share at which another host becomes cheapest.

    Scanned down from the rate the ranking assumed, in steps of one percent.
    None means the winner holds even with no cache at all.
    """
    hosts = list(hosts)
    ranked, _ = rank(hosts, s, min_bits=min_bits)
    if not ranked:
        return None
    for pct in range(int(s.hit * 100) - 1, -1, -1):
        at = replace(s, hit=pct / 100)
        best = min(((c, h.tag, h) for r in ranked
                    if (h := r.host) and (c := session_cost(h.entry, at)) is not None),
                   key=lambda x: x[:2])
        if best[1] != ranked[0].host.tag and best[0] < 0.99 * (
                session_cost(ranked[0].host.entry, at) or 0.0):
            return pct / 100, best[2]
    return None


# ---------------------------------------------------------------------------
# Providers sold direct
# ---------------------------------------------------------------------------

# models.dev's name for a provider, the prefix LiteLLM calls it by, and any other
# prefix seen in logs. Only companies that serve the model themselves: a reseller
# repeats somebody else's price.
PROVIDERS: dict[str, tuple[str, ...]] = {
    "openai": ("openai",),
    "google": ("gemini", "google"),
    "mistral": ("mistral",),
    "xai": ("xai", "x-ai"),
    "deepseek": ("deepseek",),
    "moonshotai": ("moonshot", "moonshotai"),
    "zai": ("zai", "z-ai"),
    "alibaba": ("dashscope", "alibaba"),
    "minimax": ("minimax",),
    "cohere": ("cohere_chat", "cohere"),
    "amazon-bedrock": ("bedrock", "bedrock_converse", "bedrock_mantle", "amazon-bedrock"),
    "google-vertex": ("vertex_ai", "google-vertex", "google-vertex-anthropic", "vertex"),
    "azure": ("azure", "azure_ai", "azure-cognitive-services"),
    "databricks": ("databricks",),
    "groq": ("groq",),
    "cerebras": ("cerebras",),
    "togetherai": ("together_ai", "togetherai", "together"),
    "fireworks-ai": ("fireworks_ai", "fireworks-ai", "fireworks", "accounts"),
    "deepinfra": ("deepinfra",),
    "baseten": ("baseten",),
    "nebius": ("nebius",),
    "novita-ai": ("novita", "novita-ai"),
    "sambanova": ("sambanova",),
    "siliconflow": ("siliconflow",),
}
# Sold direct, but LiteLLM has no provider for it to route to.
NOT_IN_LITELLM = frozenset({"siliconflow"})
# Those that sell their own models, so a bare id can mean only them.
MAKERS = tuple(PROVIDERS)[:10]
_BY_PREFIX = {p: name for name, prefixes in PROVIDERS.items() for p in prefixes}
# Prefixes a gateway uses too, for the lab and not for the seller. The bool says
# whether a gateway's price for that lab's models can differ from the lab's own:
# others serve them, or, for Google, the gateway's price is a third one.
_GATEWAY_TOO = {"openai": False, "google": True, "cohere": False, "deepseek": True,
                "minimax": True, "moonshotai": True, "alibaba": True,
                "x-ai": False, "z-ai": True}
_BY_PREFIX |= {f"{p}-direct": _BY_PREFIX[p] for p, shared in _GATEWAY_TOO.items() if shared}
# The part of a LiteLLM path that does not change the price. Any other one is a
# region that might.
_SAME_PRICE = {
    "amazon-bedrock": {"converse", "invoke", "us-east-1", "us-east-2", "us-west-2"},
    "azure": {"global", "global-standard"},
}


def sold_by(offers: Offers, provider: str, model: str) -> str | None:
    """The id to price `model` by when a log says `provider` served it.

    None for a provider not in the table: the log's own id has to do.
    """
    head = provider.strip().lower()
    name = _BY_PREFIX.get(head)
    if name is None:
        return None
    model = model[len(head) + 1:] if model.lower().startswith(f"{head}/") else model
    if head not in _GATEWAY_TOO:
        return f"{head}/{model}"
    # The bare name means its maker. Where others serve it too and the maker's
    # price is not known, the bare name would borrow theirs.
    own = offers.maker(model)
    if (own is not None and own[0] == name) or not _GATEWAY_TOO[head]:
        return model
    return f"{head}-direct/{model}"


BUNDLED_OFFERS = Path(__file__).with_name("data") / "offers.json"


def offers_path() -> Path:
    return home() / "offers.json"


class Offers:
    """What each provider charges for each model it serves itself.

    A model id that names its provider used to be priced from the aggregator's
    row for the bare model, which is its cheapest host: `groq/openai/gpt-oss-120b`
    came out at 0.09 a million against the 0.33 Groq charges.
    """

    def __init__(self, raw: dict[str, Any]):
        self.fetched_at = str(raw.get("fetched_at") or "")
        self._exact: dict[str, dict[str, Entry]] = {}
        self._norm: dict[str, dict[str, Entry | None]] = {}
        self._own: dict[str, Entry] = {}
        self._maker: dict[str, str] = {}
        providers = raw.get("providers")
        labs = {"zhipuai": "zai"}
        for name, rows in (providers.items() if isinstance(providers, dict) else ()):
            exact, norm = self._exact.setdefault(name, {}), self._norm.setdefault(name, {})
            for mid, d in (rows.items() if isinstance(rows, dict) else ()):
                if not isinstance(d, dict):
                    continue
                e = Entry.from_json({**d, "key": normalize_key(str(d.get("of") or served_name(mid))),
                                     "id": mid, "fetched_at": self.fetched_at,
                                     "sources": [str(d.get("src") or "models.dev")]})
                exact[mid.lower()] = e
                # Makers resell each other: MiniMax lists `DeepSeek-Flash`.
                lab = str(d.get("of") or "").split("/")[0]
                if name in MAKERS and (labs.get(lab, lab) == name or (not lab and (
                        name != "alibaba" or mid.lower().startswith("qw")))):
                    self._own.setdefault(mid.lower(), e)
                    self._maker.setdefault(mid.lower(), name)
                k = self._regional(mid)
                # Two rows one name cannot tell apart, at two prices: say neither.
                norm[k] = e if k not in norm or _same_price(norm[k], e) else None

    def __bool__(self) -> bool:
        """Is there a price in it? An empty list must not win for being newer."""
        return any(e.priced for rows in self._exact.values() for e in rows.values())

    @staticmethod
    def _regional(mid: str) -> str:
        """The plain name, with Bedrock's region kept: it is part of the price."""
        m = re.match(r"^(us-gov|us|eu|apac|au|jp|ca|in|global)\.", mid.lower())
        return (m.group(0) if m else "") + normalize_key(served_name(mid))

    @staticmethod
    def seller(model: str) -> tuple[str, str, bool] | None:
        """(provider, the rest of the id, sure?) for an id that says who served it.

        Not sure when a gateway writes the same prefix for the lab.
        """
        low = (model or "").strip().lower()
        if low.startswith("arn:") and ":bedrock:" in low:
            low = f"bedrock/{low.split('/')[-1]}"
        head, slash, rest = low.partition("/")
        name = _BY_PREFIX.get(head) if slash else None
        if name is None:
            rest = low
            if "@" in low:
                name = "google-vertex"
            elif low.startswith(("databricks-", "system.ai.")):
                name = "databricks"
            elif served_name(low) != low and "/" not in low:
                name = "amazon-bedrock"
            else:
                return None
        return name, rest, not (slash and head in _GATEWAY_TOO)

    def find(self, model: str) -> tuple[str, Entry] | None:
        """(provider, its price) for an id that says who served it, else None."""
        got = self.seller(model)
        return self._in(got[0], got[1]) if got is not None else None

    def maker(self, model: str) -> tuple[str, Entry] | None:
        """The price its own maker sells a bare id at, by exact name only.

        Gateways always write `vendor/model`. A bare `kimi-k3` came from Moonshot's
        own API, at 3 a million, and was priced at the 0.19 a gateway headlines.
        """
        low = (model or "").strip().lower()
        return (self._maker[low], self._own[low]) if low in self._own else None

    def _in(self, name: str, rest: str) -> tuple[str, Entry] | None:
        exact = self._exact.get(name, {})
        *path, last = rest.split("/")
        for k in (rest, f"accounts/{rest}"):
            if k in exact:
                return name, exact[k]
        if name in _SAME_PRICE and (extra := set(path) - _SAME_PRICE[name]):
            region = extra.pop()
            if name != "amazon-bedrock" or extra:
                return None
            if region.startswith("us-gov-"):
                last = last if last.startswith("us-gov.") else f"us-gov.{last}"
            elif self._regional(last) == normalize_key(served_name(last)):
                return None         # `eu.` in the id would settle the price
        if last in exact:
            return name, exact[last]
        e = self._norm.get(name, {}).get(self._regional(last))
        return (name, e) if e is not None else None

    def of(self, key: str) -> list[Host]:
        """Every provider selling one model, one row per distinct price.

        Spot and flex capacity is left out. It is half price because it can be
        taken away or made to wait, which an agent mid-session cannot use.
        """
        out: dict[tuple, Host] = {}
        for name, rows in self._exact.items():
            for mid, e in rows.items():
                if e.key == key and not re.search(r"-(?:spot|flex)\b", mid):
                    slug = f"{PROVIDERS.get(name, (name,))[0]}/{e.id}"
                    out.setdefault((name, e.inp, e.out, e.cache_read, e.context),
                                   Host(slug, e, litellm=slug))
        return list(out.values())


def _same_price(a: Entry | None, b: Entry) -> bool:
    return a is not None and (a.inp, a.out, a.cache_read, a.cache_write, a.tiers) == (
        b.inp, b.out, b.cache_read, b.cache_write, b.tiers)


def load_offers() -> Offers:
    """The newer of the refreshed list and the snapshot in the package."""
    found = []
    for p in (offers_path(), BUNDLED_OFFERS):
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(raw, dict) and raw.get("schema") == SCHEMA and (got := Offers(raw)):
            found.append(got)
    return max(found, key=lambda o: o.fetched_at, default=Offers({}))


def save_offers(providers: dict[str, Any], stamp: str, p: Path | None = None) -> Path:
    p = p or offers_path()
    _write(p, {"schema": SCHEMA, "fetched_at": stamp, "providers": providers})
    return p


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------


def path() -> Path:
    """Beside the refreshed catalog, and separate from it.

    A full refresh replaces the catalog; host lists are fetched one model at a
    time and would be lost with it.
    """
    return home() / "hosts.json"


def _read(p: Path) -> dict[str, Any]:
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    models = raw.get("models") if isinstance(raw, dict) and raw.get("schema") == SCHEMA else None
    return models if isinstance(models, dict) else {}


def load(model_id: str, p: Path | None = None) -> tuple[list[Host], str]:
    """The saved hosts for a model and when they were fetched. Empty if none."""
    got = _read(p or path()).get(model_id)
    if not isinstance(got, dict):
        return [], ""
    try:
        return [Host.from_json(d) for d in got["hosts"]], str(got.get("fetched_at") or "")
    except (KeyError, TypeError, ValueError, AttributeError):
        return [], ""


def save(model_id: str, hosts: list[Host], stamp: str, p: Path | None = None) -> Path:
    p = p or path()
    models = {**_read(p), model_id: {"fetched_at": stamp,
                                     "hosts": [h.to_json() for h in hosts]}}
    _write(p, {"schema": SCHEMA, "models": models})
    return p


def _write(p: Path, data: dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f"{p.suffix}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        tmp.replace(p)
    finally:
        tmp.unlink(missing_ok=True)
