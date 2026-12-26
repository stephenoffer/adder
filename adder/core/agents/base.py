"""What every agent reader shares: the `Agent` class and the conversions they all need.

It is apart from `native` so that a reader in this package can subclass `Agent`
while `native` lists the readers. In one module they would import each other.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar

from adder.core.ingest import Usage
from adder.core.trace import Turn
from adder.pricing.catalog import self_hosted
from adder.pricing.registry import is_known, sold_by

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def slug(cwd: Any) -> str:
    """A project label in Claude Code's own encoding, so `project_name` applies.

    Claude Code names a project directory by its path with `/` turned into
    `-`. Reusing that spelling means every report that groups or prints by
    project treats a Codex session in `~/app` and a Claude session in `~/app` as
    the same project, which they are.
    """
    if not isinstance(cwd, str) or not cwd:
        return ""
    return cwd.replace("\\", "/").rstrip("/").replace("/", "-")


def iso_ms(v: Any) -> str | None:
    """Epoch milliseconds to ISO-8601, or None."""
    if not isinstance(v, (int, float)) or v <= 0:
        return None
    try:
        return datetime.fromtimestamp(float(v) / 1000.0, tz=timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def text(v: Any) -> str | None:
    """`v` when it is a non-empty string."""
    return v if isinstance(v, str) and v else None


def model_id(raw: Any, provider: Any = "") -> str:
    """A model id the registry can price, trying the provider-qualified form too."""
    if not isinstance(raw, str) or not raw:
        return ""
    if not isinstance(provider, str) or not provider:
        return raw
    qualified = f"{provider}/{raw}"
    # Before `is_known`: the bare name of a model on the user's own machine
    # resolves perfectly well, to somebody else's hosted price.
    if self_hosted(qualified):
        return qualified
    # And before it for the same reason one step out: Groq's price for a model is
    # not the price of the cheapest host that sells it.
    if (sold := sold_by(provider, raw)) is not None:
        return sold
    if is_known(raw):
        return raw
    return qualified if is_known(qualified) else raw


def load_json(path: Path) -> Any:
    """The document in `path`, or None when it cannot be read as one."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError, RecursionError):
        return None


def open_db(path: Path) -> sqlite3.Connection:
    """Somebody else's SQLite database, opened so that nothing is written beside it.

    A database in WAL mode has to be opened with its `-wal` and `-shm` files to see
    recent turns, and both are there while the agent has it open. Without both the
    file is opened as immutable, because a plain read-only open would create one
    next to data that is not ours.
    """
    live = all(Path(f"{path}{end}").exists() for end in ("-wal", "-shm"))
    uri = f"{Path(path).resolve().as_uri()}?mode=ro" + ("" if live else "&immutable=1")
    return sqlite3.connect(uri, uri=True, timeout=2.0)


# ---------------------------------------------------------------------------
# The base class
# ---------------------------------------------------------------------------


class Agent:
    """One agent CLI, described by where it writes and how to read what it wrote.

    Subclasses set the class attributes and implement `claims` and `usages`.
    The base supplies everything derived from those: the transcript directory
    under a home, the turns a file holds, and the deduplication every native
    format needs because every one of them can repeat a call.
    """

    name: ClassVar[str] = ""
    # The harness this agent runs as. Usually its own name; kept separate so an
    # agent and a harness can be renamed independently.
    harness: ClassVar[str] = ""
    # Transcript directory, relative to the home directory. Resolved when
    # asked for, never at import, so a test that moves HOME moves it too.
    root: ClassVar[tuple[str, ...]] = ()
    aliases: ClassVar[tuple[str, ...]] = ()
    # A folder name that is this agent's wherever it is, for one with several homes.
    folder: ClassVar[str] = ""
    # The database it keeps its sessions in, by file name, or "" for plain files.
    db: ClassVar[str] = ""
    # Is the model in use only findable by reading a file through `usages`? True where
    # the provider sits apart from the model, or the model under an unusual key.
    model_needs_reader: ClassVar[bool] = False

    def root_in(self, home: Path | None = None) -> Path:
        """The transcript directory, or the database inside it when there is one."""
        root = (home or Path.home()).joinpath(*self.root)
        return root / self.db if self.db and (root / self.db).is_file() else root

    def claims(self, path: Path, head: str) -> bool:
        """Is `path`, whose first few kilobytes are `head`, one of this agent's files?"""
        return False

    def usages(self, path: Path) -> Iterator[tuple[Usage, str, str]]:
        """Every priced call in `path`, as (usage, session, project)."""
        return iter(())

    def turns(self, path: Path) -> Iterator[Turn]:
        """`usages` converted to turns, each call counted once.

        The id check is here rather than in each reader because the hazard is
        common to all of them: a resumed Codex rollout replays its events into
        a new file, and a Gemini CLI chat file is rewritten whole on every
        message.
        """
        seen: set[str] = set()
        for u, session, project in self.usages(Path(path)):
            t = u.to_turn(session=session, project=project)
            if t.msg_id and t.msg_id in seen:
                continue
            seen.add(t.msg_id)
            yield t
