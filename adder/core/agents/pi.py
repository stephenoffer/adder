"""Pi sessions: `~/.pi/agent/sessions/<cwd>/<time>_<session>.jsonl`.

Input is stored without the cached part and output with the reasoning, which is
already how `Turn` counts, so nothing is converted.

The trap is forking. A fork is a new file that begins with a copy of every entry up
to the point it left, usage included, so reading the files as they are bills the shared
history once per fork. A copied entry keeps its time, and the fork's header has the time it
was made, so an entry from before that belongs to the parent. It is reported as the
parent's, under the same id, and the copies meet when sessions are loaded, which is
by that id alone for Pi. If a file in the chain has been deleted the calls still count, once.

A compaction that cuts a turn in half makes two calls and records their sum as one entry.
Nothing in the entry says so. Its cost is right and its context is up to twice too large.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from adder.core.agents.base import Agent, model_id, slug, text
from adder.core.ingest import Usage, count, iter_records


class Pi(Agent):
    """Pi. Summaries name no model, and are priced as the one in use before them."""

    name = harness = "pi"
    root = (".pi", "agent", "sessions")
    aliases = ("pi-agent", "pi-coding-agent")
    model_needs_reader = True

    def claims(self, path: Path, head: str) -> bool:
        first = head.split("\n", 1)[0].replace(" ", "")
        return (first.startswith("{") and '"type":"session"' in first
                and '"cwd"' in first and '"id"' in first)

    def usages(self, path: Path) -> Iterator[tuple[Usage, str, str]]:
        made, project, model = _lineage(Path(path)), "", ""
        for i, d in enumerate(iter_records(path)):
            kind = d.get("type")
            m = d.get("message") if isinstance(d.get("message"), dict) else {}
            if kind == "session":
                project = slug(d.get("cwd")) or project
            elif kind == "model_change":
                model = model_id(d.get("modelId"), d.get("provider")) or model
            elif kind == "message" and m.get("role") == "assistant":
                model = model_id(m.get("model"), m.get("provider")) or model
            elif kind not in ("usage", "compaction", "branch_summary"):
                continue
            u = m.get("usage") if kind == "message" else d.get("usage")
            if not isinstance(u, dict):
                continue
            used = model_id(d.get("model"), d.get("provider")) if kind == "usage" else model
            inp, out = count(u.get("input")), count(u.get("output"))
            read, write = count(u.get("cacheRead")), count(u.get("cacheWrite"))
            if not (inp or out or read or write):
                continue
            ts = text(d.get("timestamp"))
            content = m.get("content")
            yield Usage(
                uncached_in=inp, cache_read=read, cache_write=write, out=out,
                cache_write_1h=(min(count(u["cacheWrite1h"]), write)
                                if u.get("cacheWrite1h") is not None else None),
                thinking=count(u.get("reasoning")), model=used or "unknown", ts=ts,
                effort=text(m.get("thinkingLevel")),
                tools=[str(c["name"]) for c in (content if isinstance(content, list) else ())
                       if isinstance(c, dict) and c.get("type") == "toolCall" and c.get("name")],
                msg_id=f"pi:{d.get('id') or i}:{ts}",
            ), _owner(made, ts), project


def _lineage(path: Path) -> list[tuple[str, str]]:
    """(session, when it was made) for this file, then for each file it was forked from.

    A parent is looked for by name among the sessions beside this one. The path in the
    header is text from a file, and is never opened as it stands.
    """
    out: list[tuple[str, str]] = []
    here: Path | None = path
    seen: set[str] = set()
    while here is not None and here.name not in seen:
        seen.add(here.name)
        header = _header(here)
        # No header is a parent that is gone. Its name still ends in its session id.
        out.append((text(header.get("id")) or here.stem.split("_", 1)[-1],
                    text(header.get("timestamp")) or ""))
        up = text(header.get("parentSession"))
        name = up.replace("\\", "/").rsplit("/", 1)[-1] if up else ""
        here = _beside(path, name) if name else None
    return out


def _beside(path: Path, name: str) -> Path:
    if name in ("", ".", "..") or len(name.encode("utf-8", "replace")) > 255:
        return path
    for folder in (path.parent, *sorted(p for p in path.parent.parent.glob("*") if p.is_dir())):
        if (folder / name).is_file():
            return folder / name
    return path.with_name(name)


def _header(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            d = json.loads(fh.readline(65_536))
    except (OSError, ValueError, RecursionError):
        return {}
    return d if isinstance(d, dict) and d.get("type") == "session" else {}


def _owner(made: list[tuple[str, str]], ts: str | None) -> str:
    """The session an entry written at `ts` was first written to."""
    for session, start in made[:-1]:
        if not ts or not start or ts > start:
            return session
    return made[-1][0]
