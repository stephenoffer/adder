"""GitHub Copilot CLI sessions: `~/.copilot/session-state/<session>/events.jsonl`.

Current versions write a `session.usage_record` for every model call. Older ones
wrote only a `session.shutdown` with a running total for each model. A total is not
a call: read as one turn it is a context of tens of millions of tokens, and every
report about context size would believe it. So a total from before the first record is
counted as unread, under a name that says why, and its tokens are not priced.

`inputTokens` includes both the cache reads and the cache writes, as Copilot's own
event schema says, and `outputTokens` includes the reasoning. The usage record is not in
that schema. Its fields were checked against a session written by version 1.0.129.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from adder.core.agents.base import Agent, slug, text
from adder.core.ingest import Usage, count, iter_records

TOTALS_ONLY = "copilot-session-total"
# Copilot's own suffix for the long-context variant of a model, not part of its name.
_LONG = re.compile(r"-1m(?:-internal)?$")


def _object(v: Any) -> dict:
    return v if isinstance(v, dict) else {}


def _uncovered_total(data: dict) -> bool:
    """Does this shutdown hold token totals that no usage record accounts for?

    Watermarks say the total covers records, some of them kept with another session.
    """
    return (any(_object(m).get("usage") for m in _object(data.get("modelMetrics")).values())
            and not any(count(v) for v in _object(data.get("usageAccountingWatermarks")).values()))


class Copilot(Agent):
    """Copilot CLI. See the module docstring for the two generations of record."""

    name = harness = "copilot-cli"
    root = (".copilot", "session-state")
    aliases = ("copilot", "github-copilot")

    def claims(self, path: Path, head: str) -> bool:
        return (Path(path).name == "events.jsonl"
                and '"type":"session.' in head.replace(" ", ""))

    def usages(self, path: Path) -> Iterator[tuple[Usage, str, str]]:
        here, project = Path(path).parent.name, ""
        calls, total_at = 0, None
        for i, d in enumerate(iter_records(path)):
            kind, data = d.get("type"), _object(d.get("data"))
            if kind in ("session.start", "session.resume"):
                project = slug(_object(data.get("context")).get("cwd")) or project
            elif kind == "session.shutdown" and not calls and _uncovered_total(data):
                # Before the first record, so no record is in it. An old session
                # resumed on a new version has both.
                total_at = text(d.get("timestamp")) or total_at or ""
            if kind != "session.usage_record" or not isinstance(data.get("usage"), dict):
                continue
            calls += 1
            u = data["usage"]
            inp, out = count(u.get("inputTokens")), count(u.get("outputTokens"))
            read = min(count(u.get("cacheReadTokens")), inp)
            write = min(count(u.get("cacheWriteTokens")), inp - read)
            if not (inp or out):
                continue
            # A record can be copied into another session's file. The pair names the
            # call wherever it turns up, and the session it was made in.
            made = _object(u.get("accounting"))
            session, nth = text(made.get("sourceSessionId")), count(made.get("sequence"))
            known = session is not None and nth > 0
            yield Usage(
                uncached_in=inp - read - write, cache_read=read, cache_write=write, out=out,
                thinking=count(u.get("reasoningTokens")),
                model=_LONG.sub("", text(u.get("model")) or "unknown"),
                ts=text(d.get("timestamp")), effort=text(u.get("reasoningEffort")),
                msg_id=(f"copilot:{session}:{nth}" if known
                        else f"copilot:{here}:{d.get('id') or i}"),
            ), (session if known and session else here), project
        if total_at is not None:
            yield Usage(model=TOTALS_ONLY, ts=total_at or None,
                        msg_id=f"copilot:{here}:total"), here, project
