#!/usr/bin/env python3
"""UserPromptSubmit hook: warn when a session's context has become expensive.

Runs locally on every prompt and costs **zero model tokens**. Hooks cannot change
the model (there is no such output field), but they can inject `additionalContext`,
which is enough to surface the largest lever: session length.

Context cost grows with turns x context, so a long session is quadratic-ish in
turns. Splitting one into k sessions cuts that roughly k-fold -- on measured data
the single biggest available saving. Only Claude Code can act on that, and only
by suggesting it to the user, so this hook advises rather than acts.

It reads one transcript through a mtime-keyed parse cache, so it adds no
perceptible latency to a prompt.

Install (settings.json):
  {"hooks": {"UserPromptSubmit": [{"hooks": [
     {"type": "command", "command": "python3 /abs/path/session_cost_advisor.py"}]}]}}
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# ROOT is the directory that holds the `adder` package, four levels up from this file
# (`<root>/adder/decide/hooks/`). The same arithmetic works from a checkout and
# from `site-packages`, which is the reason the hooks live inside the package at
# all: a hook that only exists in a git checkout is a hook a `pip install` user
# never gets. Inserted on `sys.path` rather than assumed importable, because the
# harness may invoke this with a different interpreter than the one adder was
# installed into.
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

# Advise once per threshold crossing, not on every prompt.
#
# Resolved through `adder.core.settings`, not from the environment directly.
# `warn_spend` and `warn_context` are declared settings, so `adder config`
# reports whatever `.adder.json` says -- and reading the environment here meant
# the hook used a different number from the one the tool printed. A setting the
# tool reports and the code ignores is the invisible state `settings.py` exists
# to remove.
def _setting(name: str, cast, fallback):
    try:
        from adder.core.settings import get

        return cast(get(name))
    except Exception:
        return fallback


WARN_SPEND = _setting("warn_spend", float, 15.0)        # USD this session
WARN_CONTEXT = _setting("warn_context", int, 400_000)   # tokens
ADVISOR_STATE_NAME = ".adder-advisor.json"
# `Path("")` is `PosixPath('.')`, which is truthy -- so the env var has to be
# tested as a string, not as a Path.
_STATE_ENV = os.environ.get("ADDER_STATE", "").strip()
STATE = Path(_STATE_ENV) if _STATE_ENV else (
    Path(_setting("home", str, str(Path.home() / ".claude"))) / ADVISOR_STATE_NAME)

# Keep the state file from growing without bound across many sessions.
MAX_STATE_ENTRIES = 500

# Assumed share of this advice that is acted on, matching the read guard's
# `guard_advice_taken`. An assumption, and declared as one: nothing in a
# transcript says whether a person split a session because of a sentence.
ADVICE_TAKEN = _setting("guard_advice_taken", float, 0.5)


def _seen(session: str, level: float) -> bool:
    try:
        state = json.loads(STATE.read_text(encoding="utf-8"))
        if not isinstance(state, dict):
            state = {}
    except (OSError, ValueError):
        state = {}
    try:
        if float(state.get(session, 0) or 0) >= level:
            return True
    except (TypeError, ValueError):
        pass
    state.pop(session, None)          # re-insert, so the trim below is LRU
    state[session] = level
    if len(state) > MAX_STATE_ENTRIES:
        # Drop the oldest half; this is a dedup cache, not a record.
        state = dict(list(state.items())[-MAX_STATE_ENTRIES // 2:])
    try:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        # Unique per writer, like every other atomic write in this repo. A
        # fixed `.tmp` is a shared mutable path, and this is the most
        # concurrent thing in the product: it runs on every prompt of every
        # session on the machine. `trace._cache_store` measured 45% of writes
        # lost under three concurrent writers on exactly this pattern.
        tmp = STATE.with_name(f"{STATE.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(state), encoding="utf-8")
            tmp.replace(STATE)
        finally:
            tmp.unlink(missing_ok=True)
    except OSError:
        pass
    return False


def _context_verdict(r, sess, cwd, transcript=None) -> str:
    """The compact-or-restart call, priced, with what a brief would have to name.

    Fails open to the old generic sentence: this runs in front of a prompt, and
    an advisor that raises is an advisor that silently stops advising.
    """
    try:
        verdict, worth = r.context_verdict()
        if verdict == "carry on":
            return (f"Context is not yet worth resetting — sessions this long "
                    f"typically run ~{r.projected_remaining:,} more turns, so "
                    "keep admissions small.")
        from adder.decide.handoff import budget, items_from
        from adder.measure.session.live import current_transcript

        b = budget(sess, remaining=r.carry_turns, read_mult=r.read_mult,
                   limit=r.brief_limit())
        alt = r.compaction_net() if verdict == "restart" else r.restart_net()
        line = (f"[context] {verdict} now: worth ~${worth:,.2f} over the "
                f"~{r.carry_turns:,.0f} turns expected to remain "
                f"(the other option is worth ~${alt:,.2f}).")
        if verdict == "restart" and b.tokens:
            names = [i.name.rsplit("/", 1)[-1]
                     for i in items_from(current_transcript(cwd, transcript=transcript))[:5]]
            # A bound of a quarter-million tokens is not a brief budget, it is
            # "cost is not the constraint". Printing it as a budget invites
            # someone to fill it.
            size = (f" A brief of up to {b.tokens:,} tokens still pays"
                    if b.binding else " Cost is not the constraint on the brief")
            line += size + (f"; it has to name {', '.join(names)}." if names else ".")
        return line
    except Exception:
        return ("If this work has reached a natural boundary, starting a fresh "
                "session is the largest single saving.")


def _moved_on(transcript, msg_id: str) -> bool:
    """Has anything happened to the conversation since the reply `msg_id`?

    Claude Code compacts a conversation left idle, and then the size of that reply's
    context is not what the next prompt sends. A later reply on a model with no price
    is missing from `sess`, which made a busy conversation look idle for hours.
    Unreadable counts as yes: the cost of a wrong yes is a question not asked.
    """
    try:
        with open(transcript, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 8_000_000))
            lines = fh.read().splitlines()
    except (OSError, TypeError):
        return True
    for raw in reversed(lines):
        if b'"assistant"' not in raw and b'"compact_boundary"' not in raw:
            continue
        try:
            d = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(d, dict) or d.get("isSidechain"):
            continue
        if d.get("subtype") == "compact_boundary":
            return True
        # Claude Code writes some replies itself, with no usage behind them.
        msg = d.get("message")
        if (d.get("type") == "assistant" and isinstance(msg, dict)
                and msg.get("model") != "<synthetic>"):
            # The same fallbacks `trace` names a turn by.
            return str(msg.get("id") or d.get("requestId") or d.get("uuid") or "") != msg_id
    return True


def _cold_pause(payload: dict, sess, r, now=None) -> str:
    """Why this prompt is being held, or "" to let it go.

    The one moment a restart costs least: the cache has expired, so going on pays
    to write the whole context again, and a person coming back after an hour is
    already at a break. Said alongside the prompt it would be too late, because
    the prompt is what pays. So it is held, once, and sending it again goes ahead.
    """
    from datetime import datetime, timezone

    from adder.core.trace import INTERACTIVE, is_typed
    from adder.measure.window.carry import COLD_AFTER, COLD_MIN_TOKENS, COLD_MIN_WORTH

    if (not _setting("pause_cold", bool, False)
            or _setting("guard_enforce", str, "off") == "shadow"     # which changes nothing
            # A prompt held under `claude -p` is a job that silently did nothing.
            or os.environ.get("CLAUDE_CODE_ENTRYPOINT") not in INTERACTIVE
            # Commands, and what Claude Code sends itself: nobody would resend those.
            or not is_typed(payload.get("prompt"))
            or r.context < COLD_MIN_TOKENS):
        return ""
    reply = sess.main_turns[-1]
    last = reply.when
    idle = ((now or datetime.now(timezone.utc)) - last).total_seconds() if last else 0.0
    if idle < COLD_AFTER or _moved_on(payload.get("transcript_path"), reply.msg_id):
        return ""
    rebuild = r.rebuild_cost()
    worth = r.restart_net() + rebuild
    if worth < COLD_MIN_WORTH:
        return ""
    # Asked once for each time it went cold. If that cannot be written down the
    # prompt goes through: a hold nobody can get past is worse than any bill.
    key, stamp = f"{sess.id}:cold", last.timestamp()
    if _seen(key, stamp) or not _seen(key, stamp):
        return ""
    return (f"[adder] Held once: this conversation was idle for {idle / 3600:.1f} hours and its "
            f"prompt cache has expired. Going on writes all {r.context:,} tokens again, about "
            f"${rebuild:,.2f} before any reply. Starting fresh is worth about ${worth:,.2f}.\n"
            "  To start fresh: run `adder handoff` in a terminal for what to carry over, then "
            "/clear, and send your prompt with it.\n"
            "  To go on here: send the prompt again.")


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (ValueError, OSError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    transcript = payload.get("transcript_path")

    try:
        from adder.measure.session.live import analyse, current_session
    except ImportError:
        return 0

    try:
        # The transcript the harness names, not the newest one in the repo:
        # with two sessions open here, that was the other one's bill.
        sess = current_session(payload.get("cwd"), transcript=transcript)
        if sess is None:
            return 0
        r = analyse(sess)
    except Exception:
        return 0  # a hook must never break the turn

    try:
        held = _cold_pause(payload, sess, r)
    except Exception:
        held = ""
    if held:
        # The reason is shown to the person and is not added to the context.
        json.dump({"decision": "block", "reason": held}, sys.stdout)
        return 0

    if sess.n_turns < 20:
        return 0
    level = 2 if (r.spent >= WARN_SPEND * 2 or r.context >= 800_000) else 1
    if r.spent < WARN_SPEND and r.context < WARN_CONTEXT:
        return 0
    if _seen(sess.id, level):
        return 0

    # What this advice is arguing for, in dollars, so its own cost can be
    # weighed against it. `None` means the session could not be priced, and an
    # unpriceable saving is not netted against a real cost.
    try:
        worth = max(r.compaction_net(), r.restart_net())
    except Exception:
        worth = None

    per10k = r.admit_cost(10_000)
    parts = [
        (f"[session cost] {r.turns:,} turns, {r.context:,} tokens in context, "
         f"${r.spent:,.2f} spent (${r.per_turn:.3f}/turn). "
         f"One more turn costs ~${r.next_turn_cost:.3f}; every 10K tokens added now "
         f"costs ~${per10k:,.2f} over the rest of this session "
         f"(an output token written now costs {r.debt_multiple:.0f}x its sticker price).")
    ]
    if r.context_pressure >= 0.75:
        # This model's provider's multipliers, not Anthropic's. Under automatic
        # caching there is no write premium and this sentence named a penalty
        # the reader does not pay.
        try:
            from adder.pricing.cost import Rates

            rr = Rates.for_model(r.model, ttl=r.ttl)
            write_x = f"{rr.cache_write / rr.inp:.2f}x" if rr.inp else "full input rate"
            read_x = f"{rr.cache_read / rr.inp:.2f}x" if rr.inp else "full input rate"
        except Exception:
            write_x, read_x = "the write rate", "the cached rate"
        parts.append(
            f"Context is at {r.context_pressure:.0%} of the window — compaction is "
            f"imminent, and it rebuilds the cache at {write_x} instead of "
            f"reading it at {read_x}."
        )
    parts.append(
        "Prefer delegating large reads to a subagent and bounding command output "
        "(head/wc/grep -n)."
    )
    # The generic version of this line -- "starting fresh is the largest saving"
    # -- was true and unusable: it named no price, so it read as a slogan and
    # was ignored for hundreds of turns at a time. The verdict below is the same
    # advice with the two numbers that make it actionable, and it withdraws
    # itself when carrying on is actually cheaper.
    verdict_line = _context_verdict(r, sess, payload.get("cwd"), transcript)
    parts.append(verdict_line)
    message = " ".join(parts)

    # The advice is admitted to the context and re-read on every remaining
    # turn, exactly like a tool result. The read guard learned this the
    # expensive way -- it fired 903 times without ever charging for the
    # sentences it injected -- and the same test applies here: say nothing
    # unless what is being advocated is worth more than saying it.
    #
    # It clears easily and is expected to: this fires at most twice a session
    # and argues for a lever worth hundreds. That is the point of checking
    # rather than assuming, and if it ever stops clearing, the message is too
    # long or the threshold is too low.
    try:
        from adder.util.text import est_tokens

        overhead = r.admit_cost(est_tokens(message))
        if worth is not None and worth * ADVICE_TAKEN <= overhead:
            return 0
    except Exception:
        pass

    out: dict = {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit",
                                        "additionalContext": message}}
    # The person is the only one who can restart a session, and on this event
    # `additionalContext` "does not produce a visible transcript entry" (hooks
    # reference): the priced restart verdict reached the model and nobody else,
    # so the largest lever in the tool depended on the model choosing to
    # repeat it. `systemMessage` is shown to the user and is not added to the
    # context, so it costs no carry. Only a verdict to act on is shown.
    if verdict_line.startswith(("[context] restart", "[context] compact")):
        other = ("compacting instead" if verdict_line.startswith("[context] restart")
                 else "restarting instead")
        shown = (verdict_line.removeprefix("[context] ")
                 .replace("the other option is worth", f"{other} is worth", 1))
        out["systemMessage"] = (f"[adder] ${r.spent:,.2f} over {r.turns:,} turns so far. "
                                + shown[0].upper() + shown[1:])
    json.dump(out, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
