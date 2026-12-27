"""Read a usage record written by anything, not just Claude Code.

Why this exists
---------------
`trace.py` parses one format: the JSONL Claude Code writes to
`~/.claude/projects`. Everything downstream -- every report, every gate, every
dollar in this repo -- is computed from `Turn` records produced by that one
parser. So "adder works with any model" was only ever half true: the cost model
could be taught other providers, but there was no way to get a non-Claude
session *into* it.

This module is the other half. It normalizes a usage record from any of the
common shapes into the same `Turn`, so an OpenAI agent loop, a Gemini session,
a LiteLLM proxy log, or an OpenTelemetry trace gets the same carry analysis,
the same placement gates, and the same reports.

The bug that makes this hard, and that a naive adapter gets wrong
-----------------------------------------------------------------
**Providers disagree about whether the cached prefix is included in the input
count.**

* Anthropic: `input_tokens` is the *uncached* input only. Cached tokens are
  reported separately in `cache_read_input_tokens`. The three are disjoint and
  sum to the context.
* OpenAI: `prompt_tokens` is the *whole* prompt, and
  `prompt_tokens_details.cached_tokens` is the part of that total which was
  served from cache. They overlap.
* Google: same as OpenAI. `promptTokenCount` includes
  `cachedContentTokenCount`.

Read an OpenAI record with Anthropic's semantics and every cached token is
counted twice: once at full input rate inside `prompt_tokens`, and once more at
the cache read rate. On a long agent session the cached prefix *is* the bill, so
this is not a small error -- it roughly doubles the reported input side and it
does it silently, because both numbers are present and both look plausible.
Every adapter below therefore states which convention it is converting *from*,
and the overlapping ones subtract.

The second thing that differs, and why `providers.py` had to come first
----------------------------------------------------------------------
Anthropic reports `cache_creation_input_tokens` because a cache write is an
explicit, separately-priced act. OpenAI and Google report no write count at all,
because under automatic caching there is no write to price -- an uncached prefix
is billed as ordinary input and the cache happens as a side effect. So these
adapters leave `cache_write` at zero and let the uncached tokens carry it, which
is correct precisely because `providers.py` prices an automatic-caching write at
the input rate. Inventing a `cache_write` here to "look like Anthropic" would
have re-introduced a 1.25x premium nobody was charged.
"""

from __future__ import annotations

import json
import re
from collections.abc import Container, Iterable, Iterator
from pathlib import Path
from typing import Any

from adder.core.trace import Turn
from adder.pricing.catalog import self_hosted
from adder.pricing.registry import is_priced, provider_for, sold_by

# Format identifiers, in the order `sniff` tries them.
CLAUDE_CODE = "claude-code"
ANTHROPIC_API = "anthropic-api"
OPENAI_CHAT = "openai-chat"
OPENAI_RESPONSES = "openai-responses"
GEMINI = "gemini"
OTEL = "otel"
OPENINFERENCE = "openinference"
LITELLM = "litellm"
LANGFUSE = "langfuse"
HELICONE = "helicone"
GENERIC = "generic"

FORMATS = (CLAUDE_CODE, ANTHROPIC_API, OPENAI_CHAT, OPENAI_RESPONSES, GEMINI,
           OTEL, OPENINFERENCE, LITELLM, LANGFUSE, HELICONE, GENERIC)


def _int(v: Any) -> int:
    """A non-negative int, or 0. Never raises on a log field.

    NaN and infinity are rejected before the conversion, not after. `int(inf)`
    raises `OverflowError` and `int(nan)` raises `ValueError`, and only the
    second was caught -- so a single `Infinity` anywhere in a usage block took
    down the whole read with an exception this function's own docstring
    promises it does not raise. That is reachable from ordinary input:
    `json.loads` accepts the `Infinity` and `NaN` literals by default, so any
    proxy that serialises a float division emits a record that lands here.

    `catalog._num` already screened both out for the same reason. This is that
    screen, applied to the other coercion helper in the package.
    """
    if v is None or isinstance(v, bool):
        return 0
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return 0
    if f != f or f in (float("inf"), float("-inf")):
        return 0
    try:
        n = int(f)
    except (TypeError, ValueError, OverflowError):
        return 0
    return n if n > 0 else 0


# The public name, for the sibling readers in `native` that share the contract.
count = _int


def admit(t: Turn, *, skip_unknown: bool, unknown: dict[str, int] | None) -> bool:
    """Keep this turn? Tallies a model the registry cannot price either way.

    One rule for every reader that is not `trace`: an unpriceable model is
    counted into `unknown` so the report can name it, and dropped only when the
    caller asked for that. Written once because the per-record path here and
    the per-file path in `native` both need it and must not drift.
    """
    # `is_priced`, not `is_known`: the catalog knows dozens of models it has no
    # price for, and admitting one only moved the failure to `cost()`, where
    # it raised out of every report instead of being counted here.
    if is_priced(t.model):
        return True
    if unknown is not None:
        unknown[t.model] = unknown.get(t.model, 0) + 1
    return not skip_unknown


def _first(d: dict, *keys: str) -> Any:
    if not isinstance(d, dict):
        return None
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _sub(d: Any, *keys: str) -> dict:
    """A nested mapping from an untrusted record, or an empty one.

    `(d.get("usage") or {}).get(...)` reads as safe and is not: a record whose
    `usage` is the string `"lots"` -- or whose `prompt_tokens_details` is a
    number, which a proxy that flattens its logs will emit -- is truthy, so the
    `or {}` never fires and the `.get` raises `AttributeError` out of an
    adapter whose whole contract is to normalise whatever it is handed.
    """
    if not isinstance(d, dict):
        return {}
    for k in keys:
        d = d.get(k)
        if not isinstance(d, dict):
            return {}
    return d


# ---------------------------------------------------------------------------
# Sniffing
# ---------------------------------------------------------------------------

def sniff(d: dict) -> str | None:
    """Which shape is this record? None if it carries no usage at all.

    Per record rather than per file on purpose. A proxy log interleaves calls
    to three providers in one file, and a format decided once from the first
    line would mis-read the other two -- with the input-token convention being
    exactly the thing it got wrong.
    """
    if not isinstance(d, dict):
        return None

    if d.get("type") == "assistant" and isinstance(d.get("message"), dict):
        return CLAUDE_CODE
    if d.get("type") == "message" and "usage" in d and "model" in d:
        return ANTHROPIC_API

    if "usageMetadata" in d or "usage_metadata" in d:
        return GEMINI

    # Before the rest: each of these also carries a field a later test matches.
    if "call_type" in d and "prompt_tokens" in d:
        return LITELLM
    if isinstance(_first(d, "usageDetails", "usage_details"), dict):
        return LANGFUSE
    if "prompt_cache_read_tokens" in d or "helicone_user" in d:
        return HELICONE

    # A trace span: its attributes flat, nested or in OpenTelemetry's own list.
    attrs = _attributes(d)
    if any(k.startswith(("gen_ai.usage.", "ai.usage.")) for k in attrs):
        return OTEL
    if any(k.startswith("llm.token_count.") for k in attrs):
        return OPENINFERENCE

    usage = d.get("usage")
    if isinstance(usage, dict):
        if "prompt_tokens" in usage or "completion_tokens" in usage:
            return OPENAI_CHAT
        if "input_tokens" in usage or "output_tokens" in usage:
            # Both the Responses API and the Anthropic Messages API use these
            # names, and they mean different things -- see `_from_openai_responses`.
            # Either cache field is a tell: both are Anthropic-only spellings.
            #
            # Keying on `cache_creation_input_tokens` alone was not enough. A
            # turn that read a cached prefix and wrote nothing carries only
            # `cache_read_input_tokens`, and any proxy that drops zero-valued
            # fields emits exactly that. Such a record sniffed as OpenAI, and
            # the Responses adapter looks for the cached count under
            # `input_tokens_details.cached_tokens` -- so it found none and the
            # whole cached prefix was silently dropped. On a long session that
            # is ~76% of the bill going to zero, with every number still
            # looking plausible.
            if ("cache_creation_input_tokens" in usage
                    or "cache_read_input_tokens" in usage):
                return ANTHROPIC_API
            return OPENAI_RESPONSES

    if any(k in d for k in ("input_tokens", "prompt_tokens", "output_tokens",
                            "completion_tokens")):
        return GENERIC
    return None


# ---------------------------------------------------------------------------
# Adapters. Each returns the five token counts plus metadata, or None.
# ---------------------------------------------------------------------------

class Usage:
    """Normalized to Anthropic's disjoint convention, which `Turn` expects.

    `uncached_in`, `cache_read` and `cache_write` never overlap. Every adapter
    is responsible for getting into this convention from whatever its provider
    uses; nothing downstream has to know which provider it came from.
    """

    __slots__ = (
        "cache_read",
        "cache_write",
        "cache_write_1h",
        "effort",
        "model",
        "msg_id",
        "out",
        "session",
        "sidechain",
        "speed",
        "thinking",
        "tools",
        "ts",
        "ttl",
        "uncached_in",
    )

    def __init__(self, **kw: Any):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))

    def to_turn(self, *, session: str, project: str) -> Turn:
        # Every identity field is coerced here rather than in six adapters. A
        # foreign log puts objects in these routinely -- a LiteLLM router
        # rewrites `id` to a dict when it retries -- and a `msg_id` that is not
        # a string is a dict key in `iter_turns` and a set element in
        # `trace.load_sessions`, both of which raise `unhashable type` a long
        # way from the line that caused it.
        return Turn(
            session=str(self.session or session),
            project=project,
            model=self.model,
            uncached_in=self.uncached_in or 0,
            cache_read=self.cache_read or 0,
            cache_write=self.cache_write or 0,
            out=self.out or 0,
            thinking=self.thinking or 0,
            sidechain=bool(self.sidechain),
            ts=self.ts if isinstance(self.ts, str) else None,
            ttl=str(self.ttl or _default_ttl(self.model)),
            speed=str(self.speed or "standard"),
            msg_id=str(self.msg_id or ""),
            tools=tuple(dict.fromkeys(str(x) for x in (self.tools or ()))),
            effort=str(self.effort or ""),
            cache_write_1h=(None if self.cache_write_1h is None
                            else _int(self.cache_write_1h)),
        )


def _default_ttl(model: str | None) -> str:
    """The TTL label to record when the source format does not say.

    Not the string "5m". A record from a provider whose cache lifetime is a
    single non-selectable value should carry *that* label, so the TTL-choice
    reports can tell "this workload picked the short TTL" apart from "this
    provider only has one".
    """
    return provider_for(model or "").default_ttl


def _from_openai_chat(d: dict) -> Usage | None:
    """Chat Completions. `prompt_tokens` INCLUDES the cached part; subtract it.

    This is the conversion that matters. `prompt_tokens: 50000` with
    `cached_tokens: 48000` is a turn that paid full rate for 2,000 tokens and
    the cache rate for 48,000. Carried across verbatim it would report 50,000
    uncached tokens *and* 48,000 cache reads -- a context of 98,000 that never
    existed, priced about twice what it cost.
    """
    u = _sub(d, "usage")
    prompt = _int(_first(u, "prompt_tokens"))
    cached = _int(_sub(u, "prompt_tokens_details").get("cached_tokens"))
    reasoning = _int(_sub(u, "completion_tokens_details").get("reasoning_tokens"))
    cached = min(cached, prompt)          # a log that disagrees with itself
    # OpenRouter reports writes, for the vendors that bill them. Inside the
    # total like the reads, so they come out of it too. Absent means none billed.
    written = min(_int(_sub(u, "prompt_tokens_details").get("cache_write_tokens")),
                  prompt - cached)
    return Usage(
        uncached_in=prompt - cached - written,
        cache_read=cached,
        cache_write=written,
        out=_int(_first(u, "completion_tokens")),
        thinking=reasoning,
        model=_first(d, "model") or "",
        msg_id=_first(d, "id", "request_id") or "",
        ts=_ts(d),
        session=_first(d, "session_id", "conversation_id", "thread_id"),
        effort=str(_first(d, "reasoning_effort") or ""),
        tools=_openai_tools(d),
    )


def _from_openai_responses(d: dict) -> Usage | None:
    """Responses API. Same overlapping convention as Chat Completions.

    The field names (`input_tokens`, `output_tokens`) collide exactly with
    Anthropic's, which mean the opposite thing -- Anthropic's `input_tokens`
    excludes the cache, this one includes it. Two formats, one spelling, and
    the difference is a factor of two on the input side. `sniff` separates
    them on `cache_creation_input_tokens`, which only Anthropic emits.
    """
    u = _sub(d, "usage")
    inp = _int(_first(u, "input_tokens"))
    cached = _int(_sub(u, "input_tokens_details").get("cached_tokens"))
    reasoning = _int(_sub(u, "output_tokens_details").get("reasoning_tokens"))
    cached = min(cached, inp)
    written = min(_int(_sub(u, "input_tokens_details").get("cache_write_tokens")),
                  inp - cached)
    return Usage(
        uncached_in=inp - cached - written,
        cache_read=cached,
        cache_write=written,
        out=_int(_first(u, "output_tokens")),
        thinking=reasoning,
        model=_first(d, "model") or "",
        msg_id=_first(d, "id") or "",
        ts=_ts(d),
        session=_first(d, "conversation", "previous_response_id"),
        effort=str(_sub(d, "reasoning").get("effort") or ""),
        tools=_responses_tools(d),
    )


def _from_anthropic_api(d: dict) -> Usage | None:
    """The Messages API directly, rather than through Claude Code.

    Already in the disjoint convention, so nothing is subtracted. Worth having
    as its own adapter anyway: anyone driving the API themselves has no
    `~/.claude/projects` directory to point adder at.
    """
    u = _sub(d, "usage")
    return Usage(
        uncached_in=_int(u.get("input_tokens")),
        cache_read=_int(u.get("cache_read_input_tokens")),
        cache_write=_int(u.get("cache_creation_input_tokens")),
        out=_int(u.get("output_tokens")),
        thinking=_int(_sub(u, "output_tokens_details").get("thinking_tokens")),
        model=d.get("model") or "",
        msg_id=str(d.get("id") or ""),
        ts=_ts(d),
        ttl=_anthropic_ttl(u),
        cache_write_1h=_anthropic_hour(u),
    )


def _anthropic_ttl(u: dict) -> str | None:
    """Dominant write TTL, from the 5m/1h split when the record carries one."""
    detail = u.get("cache_creation") if isinstance(u, dict) else None
    if not isinstance(detail, dict):
        return None
    five = _int(_first(detail, "ephemeral_5m_input_tokens"))
    hour = _int(_first(detail, "ephemeral_1h_input_tokens"))
    if not five and not hour:
        return None
    return "1h" if hour > five else "5m"


def _anthropic_hour(u: dict) -> int | None:
    """Tokens written at the 1h TTL, so a turn that wrote both is priced at both.

    `_anthropic_ttl` names the larger bucket, and pricing the whole write at it
    was 22% off on a 100K/90K split. None when the record carries no split.
    """
    detail = u.get("cache_creation") if isinstance(u, dict) else None
    if not isinstance(detail, dict) or not any(
            k in detail for k in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")):
        return None
    return _int(_first(detail, "ephemeral_1h_input_tokens"))


def _from_gemini(d: dict) -> Usage | None:
    """`promptTokenCount` INCLUDES `cachedContentTokenCount`; subtract it.

    Gemini also reports `thoughtsTokenCount` *outside* `candidatesTokenCount`,
    unlike every other provider here, where reasoning is part of the output
    count. Thinking is billed at the output rate, so it is added to output --
    leaving it out would under-bill every thinking turn -- and recorded on the
    side in `thinking` as well. Adding it for OpenAI would double-count, which
    is why only this adapter does it.
    """
    u = _sub(d, "usageMetadata") or _sub(d, "usage_metadata")
    prompt = _int(_first(u, "promptTokenCount", "prompt_token_count"))
    cached = _int(_first(u, "cachedContentTokenCount", "cached_content_token_count"))
    out = _int(_first(u, "candidatesTokenCount", "candidates_token_count"))
    think = _int(_first(u, "thoughtsTokenCount", "thoughts_token_count"))
    cached = min(cached, prompt)
    return Usage(
        uncached_in=prompt - cached,
        cache_read=cached,
        cache_write=0,
        out=out + think,          # bill both; `thinking` records the split
        thinking=think,
        model=_first(d, "modelVersion", "model_version", "model") or "",
        msg_id=_first(d, "responseId", "response_id") or "",
        ts=_ts(d),
    )


# Where a span's counts sit. The dotted cache names are the current convention, the
# underscored ones what came before it, and `ai.usage.*` the Vercel AI SDK's older spans.
_OTEL_READ = ("gen_ai.usage.cache_read.input_tokens",)
_OTEL_WRITE = ("gen_ai.usage.cache_write.input_tokens",
               "gen_ai.usage.cache_creation.input_tokens")
_OTEL_KEYS = {
    "uncached_in": ("gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens",
                    "ai.usage.inputTokens", "ai.usage.promptTokens"),
    "cache_read": (*_OTEL_READ, "gen_ai.usage.cache_read_input_tokens",
                   "gen_ai.usage.cached_input_tokens",
                   "ai.usage.inputTokenDetails.cacheReadTokens",
                   "ai.usage.cachedInputTokens"),
    "cache_write": (*_OTEL_WRITE, "gen_ai.usage.cache_creation_input_tokens",
                    "ai.usage.inputTokenDetails.cacheWriteTokens"),
    "out": ("gen_ai.usage.output_tokens", "gen_ai.usage.completion_tokens",
            "ai.usage.outputTokens", "ai.usage.completionTokens"),
    "thinking": ("gen_ai.usage.reasoning.output_tokens", "gen_ai.usage.reasoning_tokens",
                 "ai.usage.outputTokenDetails.reasoningTokens", "ai.usage.reasoningTokens"),
}
# Spans that add up the calls beneath them. Counting one bills those calls twice. Beside
# these, the convention leaves `invoke_*` open for whatever a framework calls its entry point.
_OTEL_SUMS = frozenset({"create_agent", "agent_step", "execute_tool"})
_OPENINFERENCE_SUMS = frozenset({"AGENT", "CHAIN"})
# The convention's provider names that the price lists spell another way.
_OTEL_PROVIDERS = {"aws.bedrock": "amazon-bedrock", "gcp.vertex_ai": "google-vertex",
                   "gcp.gemini": "google", "azure.ai.openai": "azure",
                   "azure.ai.inference": "azure", "x_ai": "xai", "moonshot_ai": "moonshotai"}
# The name a trace of nothing but sums is counted under. See `iter_turns`.
SUMS_ONLY = "trace-totals-only"


def _attributes(d: dict) -> dict:
    """A span's attributes under flat dotted names, however the exporter wrote them.

    Three ways are in use: a flat object, a nested one (Phoenix), and the list of
    `{"key", "value": {"intValue": "12"}}` pairs that OpenTelemetry's JSON uses.
    """
    a = d.get("attributes")
    if isinstance(a, list):
        flat = {}
        for kv in a:
            if isinstance(kv, dict) and isinstance(kv.get("key"), str):
                v = kv.get("value")
                flat[kv["key"]] = next(iter(v.values()), None) if isinstance(v, dict) else v
        return flat
    if not isinstance(a, dict):
        # Phoenix's table export puts the word in front of every column.
        return {k.removeprefix("attributes."): v for k, v in d.items() if isinstance(k, str)}
    flat = {k: v for k, v in a.items() if not isinstance(v, dict)}
    # Only the branches a count or a name can be in. The rest is prompts.
    for top in ("llm", "gen_ai", "session", "openinference"):
        todo = [(top, a[top])] if isinstance(a.get(top), dict) else []
        while todo:
            at, branch = todo.pop()
            for k, v in branch.items():
                if isinstance(v, dict):
                    todo.append((f"{at}.{k}", v))
                else:
                    flat.setdefault(f"{at}.{k}", v)
    return flat


def _span_id(d: dict) -> str:
    context = d.get("context") if isinstance(d.get("context"), dict) else {}
    return str(_first(d, "span_id", "spanId") or context.get("span_id")
               or d.get("context.span_id") or "")


def _trace_id(d: dict) -> str:
    context = d.get("context") if isinstance(d.get("context"), dict) else {}
    return str(_first(d, "trace_id", "traceId") or context.get("trace_id")
               or d.get("context.trace_id") or "")


def _is_sum(d: dict) -> bool:
    """Is this span a total of other spans, rather than a call?"""
    a = _attributes(d)
    kind = _first(a, "openinference.span.kind") or d.get("span_kind")
    does, sdk = str(a.get("gen_ai.operation.name") or ""), str(a.get("ai.operationId") or "")
    return (does in _OTEL_SUMS or does.startswith("invoke_")
            # The AI SDK: `ai.generateText` outside, `ai.generateText.doGenerate` inside.
            or (sdk.startswith("ai.") and ".do" not in sdk)
            or (isinstance(kind, str) and kind.upper() in _OPENINFERENCE_SUMS))


def _sold(model: Any, provider: Any) -> str:
    """A span's model, priced as the provider the span names."""
    if isinstance(provider, str):
        provider = _OTEL_PROVIDERS.get(provider.lower(), provider)
    return _served({"model": model}, provider, "model")


def _out_of_total(inp: int, read: int, write: int) -> int:
    """Input with the cache taken out, where the convention puts the cache inside it.

    Conventions are written with SHOULD. A total smaller than its own parts was
    written by something that leaves them out, and is already the answer.
    """
    return inp - read - write if inp >= read + write else inp


def _from_otel(d: dict) -> Usage | None:
    """OpenTelemetry GenAI semantic conventions, and the Vercel AI SDK's own names.

    The current convention names the cached part `cache_read.input_tokens` and says
    the input total includes it, and includes what was written to the cache. It used
    to say neither. This reader knew only the older spelling
    `cache_read_input_tokens`, so on a current trace it saw no cache at all and
    priced every cached token as fresh input, up to ten times what it cost.

    Under an older name nobody says which way it was counted, and
    instrumentations differ, because each one mirrors the SDK underneath it. There
    the provider decides: for the vendors whose native field overlaps, the cached
    count is subtracted; for the rest it is not.
    """
    if _is_sum(d):
        return None
    a = _attributes(d)
    got = {field: _int(_first(a, *keys)) for field, keys in _OTEL_KEYS.items()}
    model = _first(a, "gen_ai.response.model", "gen_ai.request.model",
                   "ai.response.model", "ai.model.id") or ""
    fresh = a.get("ai.usage.inputTokenDetails.noCacheTokens")
    if fresh is not None:
        got["uncached_in"] = _int(fresh)
    elif _first(a, *_OTEL_READ, *_OTEL_WRITE) is not None:
        got["uncached_in"] = _out_of_total(got["uncached_in"], got["cache_read"],
                                           got["cache_write"])
    elif _overlaps(model):
        got["uncached_in"] = max(0, got["uncached_in"] - got["cache_read"])
    return Usage(
        **got,
        model=_sold(model, _first(a, "gen_ai.provider.name", "gen_ai.system")),
        msg_id=_first(a, "gen_ai.response.id", "ai.response.id") or _span_id(d),
        ts=_ts(d),
        session=_first(a, "gen_ai.conversation.id", "session.id"),
        effort=str(_first(a, "gen_ai.request.reasoning.level",
                          "gen_ai.request.reasoning_effort") or ""),
    )


def _from_openinference(d: dict) -> Usage | None:
    """OpenInference spans: Arize Phoenix, and what its instrumentations send elsewhere.

    `llm.token_count.prompt` is the whole prompt, cache reads and writes included. Its
    Anthropic instrumentation adds them to a count that leaves them out. An
    `AGENT` or `CHAIN` span with counts is a sum of the calls under it.
    """
    if _is_sum(d):
        return None
    a = _attributes(d)
    read = _int(_first(a, "llm.token_count.prompt_details.cache_read",
                       "llm.token_count.prompt_details.cache_input"))
    write = _int(a.get("llm.token_count.prompt_details.cache_write"))
    return Usage(
        uncached_in=_out_of_total(_int(a.get("llm.token_count.prompt")), read, write),
        cache_read=read, cache_write=write,
        out=_int(a.get("llm.token_count.completion")),
        thinking=_int(a.get("llm.token_count.completion_details.reasoning")),
        model=_sold(a.get("llm.model_name"), a.get("llm.provider")),
        msg_id=_span_id(d), ts=_ts(d), session=_first(a, "session.id"),
    )


def _overlaps(model: str) -> bool:
    """Does this provider's input count include the cached prefix?

    Anthropic reports the three counts disjointly. OpenAI and Google report a
    total with the cached part inside it. Anything unrecognised is treated as
    disjoint, because subtracting a cache read that was never included would
    understate the input side, and understating spend is the failure this repo
    is least willing to ship.
    """
    return provider_for(model).name in ("openai", "google")


def _from_generic(d: dict) -> Usage | None:
    """A flat record with recognisable names, e.g. a hand-rolled log.

    Deliberately the last resort. It reads whichever spelling it finds and
    applies the same provider-driven overlap rule as the OTel adapter.
    """
    u = d.get("usage") if isinstance(d.get("usage"), dict) else d
    inp = _int(_first(u, "input_tokens", "prompt_tokens", "in_tokens"))
    cached = _int(_first(u, "cache_read_input_tokens", "cached_tokens",
                         "cache_read", "cached_input_tokens"))
    write = _int(_first(u, "cache_creation_input_tokens", "cache_write"))
    out = _int(_first(u, "output_tokens", "completion_tokens", "out_tokens"))
    model = _first(d, "model", "model_id", "modelId") or ""
    if _overlaps(model):
        cached = min(cached, inp)
        inp -= cached
    return Usage(
        uncached_in=inp, cache_read=cached, cache_write=write, out=out,
        thinking=_int(_first(u, "reasoning_tokens", "thinking_tokens")),
        model=model,
        msg_id=_first(d, "id", "message_id", "request_id") or "",
        ts=_ts(d),
        session=_first(d, "session", "session_id", "conversation_id"),
    )


_LOCAL = re.compile(r"https?://(?:localhost|127\.|0\.0\.0\.0|\[::1\]|host\.docker\.internal"
                    r"|10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.)")


def _served(d: dict, provider: Any, *names: str) -> str:
    """The model id with its provider in front, so it gets that provider's price."""
    model = _first(d, *names)
    if not isinstance(model, str) or not model:
        return ""
    prov = provider.lower() if isinstance(provider, str) else ""
    base = d.get("api_base")
    if isinstance(base, str) and _LOCAL.match(base):
        return f"local/{model}"
    if prov and self_hosted(f"{prov}/x"):
        return f"{prov}/{model}"        # a bare name would borrow the hosted price
    return (sold_by(prov, model) if prov else None) or model


def _object(v: Any) -> dict:
    """A mapping some exports write as a JSON string."""
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except (ValueError, RecursionError):
            return {}
    return v if isinstance(v, dict) else {}


def _from_litellm(d: dict) -> Usage | None:
    """A row of LiteLLM's spend log, or one of its logging callbacks.

    LiteLLM converts every provider to OpenAI's convention, Anthropic included:
    `prompt_tokens` holds the cache reads and the writes. The columns alone do
    not say how much of it was cached; `metadata.usage_object` does. An answer
    LiteLLM served from its own cache reached no provider and cost nothing.
    """
    if str(d.get("cache_hit")).lower() == "true":
        return None
    u = _sub(_object(d.get("metadata")), "usage_object")
    prompt = _int(d.get("prompt_tokens"))
    detail = _sub(u, "prompt_tokens_details")
    read = min(prompt, _int(_first(u, "cache_read_input_tokens")
                            or detail.get("cached_tokens")))
    write = min(prompt - read, _int(_first(u, "cache_creation_input_tokens")
                                    or _first(detail, "cache_creation_tokens",
                                              "cache_write_tokens")))
    # Anthropic's own split, which LiteLLM renames. A 1h write costs 1.6x a 5m one.
    hour = _anthropic_hour(u)
    if hour is None:
        hour = _anthropic_hour({"cache_creation": _sub(detail, "cache_creation_token_details")})
    began = d.get("startTime")
    return Usage(
        uncached_in=prompt - read - write, cache_read=read, cache_write=write,
        cache_write_1h=hour, out=_int(d.get("completion_tokens")),
        thinking=_int(_sub(u, "completion_tokens_details").get("reasoning_tokens")),
        model=_served(d, d.get("custom_llm_provider"), "model"),
        msg_id=_first(d, "request_id", "id") or "",
        ts=_ts({"created": began} if isinstance(began, (int, float)) else d),
        session=_first(d, "session_id", "trace_id"),
    )


def _from_langfuse(d: dict) -> Usage | None:
    """A Langfuse observation. Every usage key is its own bucket; none overlap.

    So reasoning is added to the output, where OpenAI's own record already has
    it inside. The keys are whatever the caller sent, hence the match by word.
    """
    got = dict.fromkeys(("in", "read", "write", "hour", "out", "think"), 0)
    usage = _sub(d, "usageDetails") or _sub(d, "usage_details")
    for key, v in usage.items():
        k, n = str(key).lower(), _int(v)
        if "cache" in k:
            if "creat" in k or "write" in k:
                got["write"] += n
                got["hour"] += n if "1h" in k else 0
            else:
                got["read"] += n
        elif k.startswith(("input", "prompt")):
            got["in"] += n
        elif k.startswith(("output", "completion")) or "reasoning" in k:
            got["out"] += n
            got["think"] += n if "reasoning" in k else 0
    # OpenAI's own names mean Langfuse stored that record as it came: totals.
    if "prompt_tokens" in usage:
        got["in"] = max(0, got["in"] - got["read"] - got["write"])
    if "completion_tokens" in usage:
        got["out"] -= got["think"]
    return Usage(
        uncached_in=got["in"], cache_read=got["read"], cache_write=got["write"],
        cache_write_1h=got["hour"] or None, out=got["out"], thinking=got["think"],
        model=_first(d, "model", "providedModelName", "provided_model_name") or "",
        msg_id=_first(d, "id") or "", ts=_ts(d),
        session=_first(d, "sessionId", "session_id", "traceId", "trace_id"),
    )


def _from_helicone(d: dict) -> Usage | None:
    """A Helicone request, with the cache out of the prompt and reasoning out of
    the completion.

    Except when nothing is left after taking them out: Helicone then falls back to
    the provider's own total, which is exactly the part it took out.
    """
    prompt, out = _int(d.get("prompt_tokens")), _int(d.get("completion_tokens"))
    read = _int(d.get("prompt_cache_read_tokens"))
    write = _int(d.get("prompt_cache_write_tokens"))
    think = _int(d.get("reasoning_tokens"))
    return Usage(
        uncached_in=0 if prompt == read + write else prompt,
        cache_read=read, cache_write=write,
        out=out if out == think else out + think, thinking=think,
        model=_served(d, d.get("provider"), "response_model", "model", "request_model"),
        msg_id=_first(d, "request_id") or "",
        ts=_first(d, "request_created_at") or _ts(d),
        session=_sub(d, "request_properties").get("Helicone-Session-Id"),
    )


_ADAPTERS = {
    LITELLM: _from_litellm,
    LANGFUSE: _from_langfuse,
    HELICONE: _from_helicone,
    ANTHROPIC_API: _from_anthropic_api,
    OPENAI_CHAT: _from_openai_chat,
    OPENAI_RESPONSES: _from_openai_responses,
    GEMINI: _from_gemini,
    OTEL: _from_otel,
    OPENINFERENCE: _from_openinference,
    GENERIC: _from_generic,
}


def _ts(d: dict) -> str | None:
    """An ISO timestamp, from whichever field the format uses.

    Epoch seconds are converted rather than dropped: `created: 1767225600` is a
    timestamp, and without it every idle-gap and TTL report silently has
    nothing to measure.
    """
    for k in ("timestamp", "created_at", "start_time", "startTime", "time"):
        v = d.get(k)
        if isinstance(v, str) and v:
            return v
    for k in ("created", "created_at", "start_time_unix_nano", "startTimeUnixNano"):
        v = d.get(k)
        if isinstance(v, str) and v.isascii() and v.isdigit() and len(v) <= 20:
            v = int(v)                  # JSON has no 64-bit integer, so OTLP quotes it
        if isinstance(v, (int, float)) and v > 0:
            from datetime import datetime, timezone
            try:
                secs = float(v)
                # OTel records nanoseconds; anything this large is not seconds.
                if secs > 1e17:
                    secs /= 1e9
                return datetime.fromtimestamp(secs, tz=timezone.utc).isoformat()
            except (OverflowError, OSError, ValueError):
                return None
    return None


def _openai_tools(d: dict) -> tuple[str, ...]:
    """Tool names invoked by this response, for the per-tool carry report."""
    names: list[str] = []
    for choice in d.get("choices") or ():
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message") or {}
        for call in msg.get("tool_calls") or ():
            if isinstance(call, dict):
                fn = call.get("function") or {}
                name = fn.get("name") or call.get("name")
                if name:
                    names.append(str(name))
    return tuple(dict.fromkeys(names))


def _responses_tools(d: dict) -> tuple[str, ...]:
    """Tool names invoked by a Responses API turn.

    A different shape from Chat Completions -- calls are `function_call` items
    in the flat `output` array rather than `tool_calls` on a choice's message --
    and the adapter carried no extraction at all, so every Responses record
    arrived with no tools. `adder tools` and `trace --by tool` then filed all of
    that spend under "(no tool call)", which reads as "this workload calls no
    tools" rather than "this format was not read".
    """
    names: list[str] = []
    for item in d.get("output") or ():
        if not isinstance(item, dict):
            continue
        if item.get("type") not in ("function_call", "custom_tool_call",
                                    "tool_call"):
            continue
        name = item.get("name") or (item.get("function") or {}).get("name")
        if name:
            names.append(str(name))
    return tuple(dict.fromkeys(names))


# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------

def usage_from(d: dict, *, fmt: str | None = None) -> Usage | None:
    """Normalize one record, or None if it carries no usage.

    `fmt` forces an adapter. Use it when a log is known to be one shape and the
    sniffer would have to guess -- but prefer letting it sniff, because a mixed
    proxy log is the common case and the whole point of sniffing per record.
    """
    kind = fmt or sniff(d)
    if kind is None or kind == CLAUDE_CODE:
        # Claude Code has its own parser in `trace`, which also handles the
        # per-content-block deduplication this module has no view of.
        return None
    fn = _ADAPTERS.get(kind)
    if fn is None:
        return None
    got = fn(d)
    if got is None:
        return None
    # A model id that is not a string cannot be resolved, and reaching the
    # registry with one raises `TypeError: unhashable type` from inside an
    # `lru_cache` -- far from the log line that caused it. Foreign logs put
    # objects in this field routinely: LiteLLM writes `{"model": {"name": ...}}`
    # when a router rewrites the request.
    got.model = got.model if isinstance(got.model, str) else ""
    if not got.model:
        return None
    if not any((got.uncached_in, got.cache_read, got.cache_write, got.out)):
        return None
    return got


def turn_from(d: dict, *, session: str, project: str = "",
              fmt: str | None = None) -> Turn | None:
    got = usage_from(d, fmt=fmt)
    return None if got is None else got.to_turn(session=session, project=project)


def iter_records(path: Path) -> Iterator[dict]:
    """Yield JSON objects from a `.json` or `.jsonl` file.

    An envelope yields what is in it. See `_unwrap`.
    """
    for row in _objects(path):
        yield from _unwrap(row)


def _unwrap(row: dict) -> Iterator[dict]:
    """The records inside an envelope, or the row itself when it is not one.

    `{"data": [...]}` is an API response saved whole, as Langfuse and Helicone return
    it. `{"resourceSpans": [...]}` is a batch from an OpenTelemetry collector's file
    exporter: spans in scopes in resources, many calls to a line.
    """
    def dicts(v: Any) -> Iterator[dict]:
        return (x for x in (v if isinstance(v, list) else ()) if isinstance(x, dict))

    if isinstance(row.get("resourceSpans"), list):
        for resource in dicts(row["resourceSpans"]):
            for scope in dicts(resource.get("scopeSpans")):
                yield from dicts(scope.get("spans"))
    elif isinstance(row.get("data"), list) and sniff(row) is None:
        yield from dicts(row["data"])
    else:
        yield row


def _objects(path: Path) -> Iterator[dict]:
    """Each object in the file, as written.

    Handles the three shapes these logs actually come in: one object per line,
    a top-level array, and a single object. A file that is none of them yields
    nothing rather than raising -- a malformed log should degrade one file, not
    the run.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    stripped = text.lstrip()
    if stripped.startswith("["):
        try:
            for row in json.loads(text):
                if isinstance(row, dict):
                    yield row
            return
        except (ValueError, RecursionError):
            return
    saw = False
    # Not `splitlines`, which also cuts at a U+2028 inside a string and loses the record.
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(row, dict):
            saw = True
            yield row
        elif isinstance(row, list):
            for r in row:
                if isinstance(r, dict):
                    saw = True
                    yield r
    if not saw and stripped.startswith("{"):
        try:
            row = json.loads(text)
        except (ValueError, RecursionError):
            return
        if isinstance(row, dict):
            yield row


def iter_turns(path: Path, *, fmt: str | None = None,
               skip_unknown: bool = True,
               unknown: dict[str, int] | None = None) -> Iterator[Turn]:
    """Priced turns from one foreign log file.

    Deduplication is by `msg_id` where the format supplies one, because a
    retried request and a streamed response can both appear more than once --
    the same hazard that inflated the Claude Code numbers 1.78x before it was
    caught. Records with no id are kept in order and never merged, since
    without an id there is no way to tell a duplicate from a second call.
    """
    # An agent CLI's own transcript carries its model and its usage in
    # different records, so no per-record adapter below can price it. Those
    # files go to `native`, which reads them whole.
    from adder.core.native import iter_turns as _iter_native

    got = _iter_native(path, skip_unknown=skip_unknown, unknown=unknown)
    if got is not None:
        yield from got
        return
    project = path.parent.name
    best: dict[str, Turn] = {}
    order: list[Turn] = []
    # Where each message id sits in `order`. `order.index(prev)` was both
    # quadratic and wrong: `Turn` is a plain dataclass, so `index` compares by
    # value and finds the *first equal* turn, which on a log with two identical
    # calls is not the one being replaced. `trace.iter_file` learned the same
    # lesson; this is that fix, applied to the foreign-log reader.
    at: dict[str, int] = {}
    called: set[str] = set()            # traces with a call in them
    summed: dict[str, None] = {}        # traces with a total in them, in order
    for d in iter_records(path):
        t = turn_from(d, session=path.stem, project=project, fmt=fmt)
        if t is None:
            if sniff(d) in (OTEL, OPENINFERENCE) and _is_sum(d):
                summed[_trace_id(d)] = None
            continue
        called.add(_trace_id(d))
        if not admit(t, skip_unknown=skip_unknown, unknown=unknown):
            continue
        if not t.msg_id:
            order.append(t)
            continue
        prev = best.get(t.msg_id)
        if prev is None:
            best[t.msg_id] = t
            at[t.msg_id] = len(order)
            order.append(t)
        elif t.out > prev.out:
            # A later record completed the stream. Replace in place so the
            # original ordering survives.
            order[at[t.msg_id]] = t
            best[t.msg_id] = t
    for trace in (x for x in summed if x not in called):
        # The only count for this trace is a total over calls the file does not hold. Left
        # out in silence it reads as no usage, so it is counted as a turn adder cannot price.
        t = Usage(model=SUMS_ONLY, msg_id=f"{SUMS_ONLY}:{trace}").to_turn(
            session=path.stem, project=project)
        if admit(t, skip_unknown=skip_unknown, unknown=unknown):
            yield t
    yield from order


def detect_formats(paths: Iterable[Path]) -> dict[str, int]:
    """How many records of each shape a set of files holds.

    For `adder doctor` and for telling a user why their log produced nothing:
    "1,200 records, all of them unrecognised" is a far more useful answer than
    an empty report.
    """
    tally: dict[str, int] = {}
    for p in paths:
        for d in iter_records(p):
            kind = sniff(d) or "unrecognised"
            tally[kind] = tally.get(kind, 0) + 1
    return tally


# Agreeing records after which a file's shape is settled. A transcript is
# written by one client; this is a tie-break budget, not a sample size.
DECISIVE = 5


def _head_records(path: Path, n: int) -> Iterator[dict]:
    """Up to `n` records from the front of `path`, reading no further.

    `iter_records` calls `read_text()` before it yields anything, which is the
    right shape for pricing a whole log and catastrophic for sniffing one.
    `classify_files` wants fifty records per file; going through
    `iter_records` it read 278 transcripts end to end to get them and put 22
    seconds onto every `adder doctor`. The cap has to be enforced at the read,
    not at the consumer.

    Two shapes cannot be answered from a prefix and fall back to the full
    reader: a top-level array, and a pretty-printed single object. Neither is
    in the hot path -- under the Claude Code root a `.json` file is
    configuration and `transcripts()` does not return it.
    """
    from itertools import islice

    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            if fh.read(64).lstrip()[:1] == "[":
                yield from islice(iter_records(path), n)
                return
            fh.seek(0)
            count = 0
            for line in fh:
                if count >= n:
                    return
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if isinstance(row, dict):
                    for r in _unwrap(row):
                        count += 1
                        yield r
                elif isinstance(row, list):
                    for r in row:
                        if isinstance(r, dict):
                            count += 1
                            yield r
    except OSError:
        return
    if not count:
        # Nothing line-delimited came out. A single object spread over many
        # lines looks exactly like this, and calling it unreadable would
        # report a perfectly good log as silent.
        yield from islice(iter_records(path), n)


def classify_files(paths: Iterable[Path], *, sample: int = 50,
                   claude: Container[Path] = ()
                   ) -> tuple[dict[str, int], list[Path]]:
    """Modal record shape per file, and the files that carried no usage at all.

    `detect_formats` counts records, which is the right grain for a fixture and
    the wrong one for a person: told "48,000 claude-code records and 12
    unrecognised" nobody can say whether a log was understood. The question
    being asked is per file -- *did adder read my Codex logs, and as what?* --
    so this answers at that grain.

    Only the first `sample` records of each file are inspected. A transcript is
    written by one client, so its shape does not change halfway down; the cap
    is what keeps this affordable to run over a whole history on every
    `adder doctor`. A proxy log genuinely interleaving providers is the case
    this under-reports, and `detect_formats` is the per-record answer for it.

    `claude` is the files a caller has already read a Claude Code turn in. `adder doctor`
    has just read them all, and opening each again was a sixth of its work.
    """
    tally: dict[str, int] = {}
    silent: list[Path] = []
    from adder.core.native import detect as _native

    for p in paths:
        agent = _native(p)
        if agent:
            tally[agent] = tally.get(agent, 0) + 1
            continue
        if p in claude:
            tally[CLAUDE_CODE] = tally.get(CLAUDE_CODE, 0) + 1
            continue
        seen: dict[str, int] = {}
        for d in _head_records(p, sample):
            kind = sniff(d)
            if kind:
                seen[kind] = seen.get(kind, 0) + 1
                # One client writes one transcript, so a handful of agreeing
                # records settles it. The `sample` cap is the guard against a
                # file that opens with records carrying no usage at all; this
                # is the common case, and taking it cuts the scan fourfold.
                if seen[kind] >= DECISIVE:
                    break
        if not seen:
            silent.append(p)
            continue
        best = max(seen, key=lambda k: seen[k])
        tally[best] = tally.get(best, 0) + 1
    return tally, silent


def records_tool_calls(root) -> bool:
    """Does this corpus carry tool-call detail, or only token totals?

    Claude Code transcripts record every tool call and its result. None of the
    other formats do: an OpenAI or Gemini usage record is token counts and a
    model id, and that is all. So `adder tools` and `adder context` come back
    empty on a foreign log for a reason that has nothing to do with the
    workload -- and "tool results 0.0%" reads as "your tool output is free",
    which is the opposite of true on the corpus this tool was built from,
    where `Bash` alone was 80% of context growth.

    False means the reports cannot see tool calls here, not that there are
    none. Cheap: it classifies the head of each file, the same scan
    `adder doctor` already runs.
    """
    from pathlib import Path as _Path

    from adder.core.trace import transcripts

    try:
        paths = transcripts(_Path(root).expanduser())
    except Exception:
        return True                      # unknown: do not add a caveat
    if not paths:
        return True
    tally, _ = classify_files(paths)
    return not tally or CLAUDE_CODE in tally
