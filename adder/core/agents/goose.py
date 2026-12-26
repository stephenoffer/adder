"""Goose calls, from the ledger in its session database.

Goose keeps two records of usage. `sessions` has running totals, and `usage_ledger`
has one row per model call. Only the second can be priced as calls. `input_tokens`
there is the whole prompt with cache reads and writes inside it, for every provider:
Goose adds them back in for the ones that report them apart.

A session older than the ledger gets one row holding everything before it, with no
model. That is a sum, not a call, so it is counted as unread rather than priced.

The ledger names the model and not who served it. The session names its provider as it is
now, so calls from before a change of provider are priced as the new one.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

from adder.core.agents.base import Agent, iso_ms, model_id, open_db, slug
from adder.core.ingest import Usage, count

EARLIER_TOTAL = "goose-earlier-total"

_CALLS = """
SELECT l.id, l.session_id, l.created_timestamp, l.model, s.provider_name, s.working_dir,
       l.input_tokens, l.output_tokens, l.cache_read_tokens, l.cache_write_tokens
FROM usage_ledger l LEFT JOIN sessions s ON s.id = l.session_id
ORDER BY l.session_id, l.id
"""


class Goose(Agent):
    """Goose: `~/.local/share/goose/sessions/sessions.db`."""

    name = harness = "goose"
    root = (".local", "share", "goose", "sessions")
    aliases = ("block-goose",)
    db = "sessions.db"
    model_needs_reader = True

    def claims(self, path: Path, head: str) -> bool:
        return head.startswith("SQLite format 3") and Path(path).name == self.db

    def usages(self, path: Path) -> Iterator[tuple[Usage, str, str]]:
        try:
            with closing(open_db(path)) as db:
                for (n, session, at, model, provider, cwd,
                     inp, out, read, write) in db.execute(_CALLS):
                    inp, out = count(inp), count(out)
                    read = min(count(read), inp)
                    write = min(count(write), inp - read)
                    if not (inp or out):
                        continue
                    yield Usage(
                        uncached_in=inp - read - write, cache_read=read, cache_write=write,
                        out=out, model=model_id(model, provider) or EARLIER_TOTAL,
                        ts=iso_ms(count(at) * 1000), msg_id=f"goose:{session}:{n}",
                    ), str(session), slug(cwd)
        except sqlite3.Error:
            # Another program's `sessions.db`, a version without the ledger, or a locked
            # file. No rows, and `adder doctor` names it as one it could not read.
            return
