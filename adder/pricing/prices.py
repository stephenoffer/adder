"""Date-aware Claude price and capability table.

Rates are USD per million tokens, first-party Claude API list price.

Three things here are load-bearing and usually omitted from cost models:

1. **Time.** Rates move, and not always the way they were announced. Sonnet 5
   launched at an "introductory" $2/$10 due to revert to $3/$15 after
   2026-08-31; the revert was cancelled and $2/$10 became the list price. This
   table modelled the announced revert and billed every Sonnet 5 turn from
   1 September at 1.5x. Every lookup still takes an `on` date, because the next
   introductory rate may well expire as announced.

2. **Context limits.** Haiku 4.5 holds 200K tokens; the measured median session
   context here is 544K. A router that recommends downgrading a 544K
   conversation to Haiku is recommending a 400 error, not a saving. `fits()`
   makes that checkable, and the cost gates refuse rather than "save".

3. **Cache minimums.** The minimum cacheable prefix is model-dependent and
   **not monotonic** across generations: 512 tokens on Opus 5, but 4096 on
   Opus 4.6 and Haiku 4.5. A prefix below the minimum silently does not cache
   -- no error, `cache_creation_input_tokens: 0`. A 2K-token subagent brief
   caches on Opus 5 and does not on Haiku 4.5, which changes the arithmetic of
   every delegation decision.

4. **Prompt length.** Haiku 5.5 bills a request at 5x once its prompt passes
   100K tokens -- all of it, cache reads included, not the part over the line.
   A table with one rate per model calls a 150K-token turn $0.0015 of reads
   when it was billed $0.0075, so a rate lookup takes the prompt it is for.

This table goes stale by standing still. It stopped at Opus 5.5 while Opus 5.6,
Sonnet 5.5 and 5.6, Haiku 5.5 and Fable 5.2 shipped, and because an unlisted
point release is refused rather than guessed at, every turn on them left every
total. `CURRENT` names the model each family alias means today, and the ladder,
the subagent default and the session default all read it, so the next launch is
one row and one name rather than a search.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import NamedTuple


class Rate(NamedTuple):
    """USD per million tokens."""

    inp: float
    out: float


@dataclass(frozen=True)
class Model:
    id: str
    base: Rate
    intro: Rate | None = None
    intro_until: date | None = None
    context: int = 1_000_000
    max_output: int = 128_000
    # Minimum cacheable prefix. Below this, a cache_control marker is a no-op.
    cache_min: int = 1024
    # Fast mode (Claude API only, Opus 5 / Opus 4.8) runs the same model at a
    # premium rate. None means fast mode is unavailable.
    fast: Rate | None = None
    # Effort levels the model accepts, cheapest reasoning first.
    efforts: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
    # Cache read as a fraction of the input rate, where the published rate is
    # not the family's 0.10. None means `CACHE_READ_MULT`.
    cache_read_mult: float | None = None
    # A second price list for long prompts: `long` replaces `base` for the whole
    # request once its prompt (uncached + cache reads + cache writes) is over
    # `long_over` tokens. Cache multipliers apply to whichever rate is in force.
    long: Rate | None = None
    long_over: int = 0

    def rate(self, on: date | None = None, *, speed: str = "standard",
             prompt: int = 0) -> Rate:
        """The rate on a date, for a request whose prompt is `prompt` tokens.

        `prompt=0` means the caller has no request in mind and gets the base
        rate; a caller pricing a real or hypothetical turn has to pass it.
        """
        if speed == "fast":
            if self.fast is None:
                raise UnsupportedSpeedError(f"{self.id} has no fast mode")
            return self.fast
        if self.long is not None and prompt > self.long_over:
            return self.long
        on = on or date.today()
        if self.intro and self.intro_until and on <= self.intro_until:
            return self.intro
        return self.base

    def fits(self, tokens: int) -> bool:
        return tokens <= self.context


class UnknownModelError(KeyError):
    pass


class UnsupportedSpeedError(ValueError):
    pass


# Ordered cheapest-first; `tier_order` depends on this.
MODELS: dict[str, Model] = {
    # Published: $0.10/$0.50 to 100K tokens of prompt, $0.50/$2.50 over it,
    # cache reads at the standard 0.10x of whichever applies.
    "claude-haiku-5-5": Model(
        "claude-haiku-5-5", Rate(0.10, 0.50), cache_min=512,
        long=Rate(0.50, 2.50), long_over=100_000,
    ),
    "claude-haiku-4-5": Model(
        "claude-haiku-4-5", Rate(1, 5),
        context=200_000, max_output=64_000, cache_min=4096,
        efforts=(),                      # Haiku 4.5 rejects `effort`
    ),
    # $2/$10 is the list price, not an introductory one: the scheduled move
    # to $3/$15 on 2026-09-01 was cancelled (pricing page, footnote 3).
    "claude-sonnet-5": Model("claude-sonnet-5", Rate(2, 10), cache_min=1024),
    # Sonnet 5's list price, but cache reads publish at $0.10, not $0.20.
    "claude-sonnet-5-5": Model("claude-sonnet-5-5", Rate(2, 10), cache_min=512,
                               cache_read_mult=0.05),
    "claude-sonnet-5-6": Model("claude-sonnet-5-6", Rate(2, 10), cache_min=512,
                               cache_read_mult=0.05),
    "claude-sonnet-4-6": Model("claude-sonnet-4-6", Rate(3, 15), cache_min=1024),
    # Opus 5.5 is cheaper than Opus 5 and was priced as Opus 5 until it had a
    # row: longest prefix resolved `claude-opus-5-5` to `claude-opus-5`, so
    # every turn on it billed 1.25x its input and output and 2.5x its cache
    # reads, which are most of a session. Published: $4/$20, cache read $0.20,
    # fast $8/$40, 512-token cache minimum. Opus 5.6 is the same list.
    "claude-opus-5-5": Model(
        "claude-opus-5-5", Rate(4, 20),
        cache_min=512, fast=Rate(8, 40), cache_read_mult=0.05,
    ),
    "claude-opus-5-6": Model(
        "claude-opus-5-6", Rate(4, 20),
        cache_min=512, fast=Rate(8, 40), cache_read_mult=0.05,
    ),
    "claude-opus-5": Model(
        "claude-opus-5", Rate(5, 25),
        cache_min=512,                   # halved vs 4.8; short prefixes now cache
        fast=Rate(10, 50),
    ),
    "claude-opus-4-8": Model("claude-opus-4-8", Rate(5, 25), cache_min=1024, fast=Rate(10, 50)),
    "claude-opus-4-7": Model("claude-opus-4-7", Rate(5, 25), cache_min=2048),
    "claude-opus-4-6": Model("claude-opus-4-6", Rate(5, 25), cache_min=4096,
                             efforts=("low", "medium", "high", "max")),
    # Cheaper than Fable 5.1 on every line: cache reads publish at $0.20.
    "claude-fable-5-2": Model("claude-fable-5-2", Rate(8, 40), cache_min=512,
                              fast=Rate(16, 80), cache_read_mult=0.025),
    "claude-fable-5": Model("claude-fable-5", Rate(10, 50), cache_min=512),
    # Same list price as Fable 5; cache reads publish at $0.25, not $1.00.
    "claude-fable-5-1": Model("claude-fable-5-1", Rate(10, 50), cache_min=512,
                              cache_read_mult=0.025),
    "claude-mythos-5-2": Model("claude-mythos-5-2", Rate(8, 40), cache_min=512,
                               fast=Rate(16, 80), cache_read_mult=0.025),
    "claude-mythos-5": Model("claude-mythos-5", Rate(10, 50), cache_min=512),
    # Without its own row this resolved to `claude-mythos-5` by prefix and
    # billed cache reads at 4x, marked verified.
    "claude-mythos-5-1": Model("claude-mythos-5-1", Rate(10, 50), cache_min=512,
                               cache_read_mult=0.025),
}

# Claude Code writes an assistant record with this model id when the *client*
# produced the message rather than the API: "API Error: Connection closed
# mid-response", an interrupted stream, a local error placeholder. Their usage
# block is all zeros and nothing was billed for them.
#
# They matter twice. Counted as turns they inflate the turn count and depress
# every per-turn average; counted as an unknown model they raise a "this report
# is a lower bound" warning about spend that does not exist. They are neither,
# so they get their own predicate and `trace` reports them as what they are --
# a count of API failures, which is a quality signal rather than a cost one.
SYNTHETIC_MODELS = frozenset({"<synthetic>"})


def is_synthetic(model: str) -> bool:
    return model in SYNTHETIC_MODELS


# Claude Code aliases -> the model each one runs today. The one place a launch
# has to be written down: `classify.DEFAULT_LADDER`, `cost.DEFAULT_SUB_MODEL`,
# and the `model` setting's fallback are all read from here. Recorded turns
# never go through it; a transcript carries the concrete id.
CURRENT = {
    "haiku": "claude-haiku-5-5",
    "sonnet": "claude-sonnet-5-6",
    "opus": "claude-opus-5-6",
    "fable": "claude-fable-5-2",
}
ALIASES = CURRENT

# Cache pricing multipliers, applied to the input rate.
CACHE_READ_MULT = 0.10
CACHE_WRITE_MULT = {"5m": 1.25, "1h": 2.00}
TTL_SECONDS = {"5m": 300, "1h": 3600}

# `inference_geo: "us"` bills every token category at this much of list, on
# every model that accepts the parameter (Claude 4.6 and later).
US_RESIDENCY_MULT = 1.10

# Batch API: 50% off all token usage, at the cost of async delivery.
BATCH_MULT = 0.50

# A cache breakpoint walks back at most this many content blocks looking for a
# prior entry. Agentic turns that add more blocks than this silently miss.
CACHE_LOOKBACK_BLOCKS = 20


_VERSION = re.compile(r"\d+")


def family(model: str) -> str:
    """`claude-opus-5-5` -> `claude-opus`; "" for a model not in this table."""
    try:
        name = resolve(model).id
    except UnknownModelError:
        return ""
    return name[:m.start()].rstrip("-") if (m := _VERSION.search(name)) else name


def version(model: str) -> tuple[int, ...]:
    """`claude-opus-5-5` -> `(5, 5)`, which orders releases within a family."""
    return tuple(int(n) for n in _VERSION.findall(resolve(model).id))


def resolve(model: str) -> Model:
    """Resolve an alias, exact id, or dated variant (e.g. `-20251001` suffix)."""
    if model in ALIASES:
        model = ALIASES[model]
    if model in MODELS:
        return MODELS[model]
    # Copilot and some gateways write `claude-opus-5.6`. Read literally that is
    # Opus 5 with a suffix, at 2.5x the cache rate, marked verified.
    if model.startswith("claude-"):
        model = _DOTTED.sub("-", model)
    # Transcripts carry dated ids like claude-haiku-4-5-20251001, and Claude
    # Code carries suffixed variants like claude-opus-5[1m]. What follows the
    # name has to be one of those. Anything else is another model: matching by
    # prefix alone priced `claude-opus-5-5` as Opus 5, `claude-fable-5-20260609`
    # as Fable 5.2, and `claude-opus-5-6-mini` as Opus 5.6, all marked verified.
    for mid, m in MODELS.items():
        if not model.startswith(mid) or not (tail := _VARIANT.fullmatch(model[len(mid):])):
            continue
        if not tail["fast"]:
            return m
        if m.fast is not None:
            # Fast mode sold as a model of its own: its one price is the fast rate.
            return replace(m, id=f"{m.id}-fast", base=m.fast,
                           fast=None, intro=None, long=None)
    raise UnknownModelError(
        f"unknown model {model!r}; known: {sorted(MODELS) + sorted(ALIASES)}"
    )


_DOTTED = re.compile(r"(?<=\d)\.(?=\d)")
# A date, a context size, or how hard it was told to think.
_VARIANT = re.compile(
    r"(?P<fast>-fast)?(?:-\d{8}|\[\w+\]|@[\w-]+|"
    r"-v\d+(?::\d+)?|-(?:thinking(?:-\d+k)?|latest|minimal|low|medium|high|xhigh|max))*")


def rate(model: str, on: date | None = None, *, speed: str = "standard",
         prompt: int = 0) -> Rate:
    return resolve(model).rate(on, speed=speed, prompt=prompt)


def is_known(model: str) -> bool:
    try:
        resolve(model)
        return True
    except UnknownModelError:
        return False


def context_limit(model: str) -> int:
    return resolve(model).context


def fits(model: str, tokens: int) -> bool:
    """Can `model` hold `tokens` of context at all?

    The gate every naive downgrade misses: Haiku 4.5 tops out at 200K, and the
    measured median session context here is 544K.
    """
    return resolve(model).fits(tokens)


def cache_min(model: str) -> int:
    """Smallest prefix that will actually cache. Below this, caching is a no-op."""
    return resolve(model).cache_min


def caches(model: str, prefix_tokens: int) -> bool:
    return prefix_tokens >= cache_min(model)


def supports_effort(model: str, level: str) -> bool:
    return level in resolve(model).efforts


def tier_order() -> list[str]:
    """Model ids cheapest input-rate first, ties broken by output rate."""
    return sorted(MODELS, key=lambda m: (MODELS[m].base.inp, MODELS[m].base.out))


def cheapest_that_fits(tokens: int, *, at_least: str | None = None) -> str | None:
    """Cheapest model whose context window holds `tokens`.

    `at_least` pins a capability floor: never return something cheaper than it.
    """
    floor = resolve(at_least).base.inp if at_least else 0.0
    for mid in tier_order():
        m = MODELS[mid]
        if m.base.inp >= floor and m.fits(tokens):
            return mid
    return None


def intro_expiry(model: str) -> date | None:
    """When this model's introductory rate ends, if it has one."""
    m = resolve(model)
    return m.intro_until if m.intro else None


def expiring_soon(within_days: int = 30, on: date | None = None
                  ) -> list[tuple[str, date, Rate, Rate]]:
    """Models whose introductory rate ends within `within_days`.

    Returns `(model_id, when, intro_rate, base_rate)`, soonest first. Every
    threshold in this repo -- the delegate-above size, the escalation
    break-even, the session-model choice -- is a ratio of two prices, so a rate
    change is a re-tune, not a footnote. Reports surface this rather than
    letting a number quietly become wrong overnight.
    """
    today = on or date.today()
    out = []
    for mid, m in MODELS.items():
        if not (m.intro and m.intro_until):
            continue
        if today <= m.intro_until <= today + timedelta(days=within_days):
            out.append((mid, m.intro_until, m.intro, m.base))
    return sorted(out, key=lambda row: row[1])
