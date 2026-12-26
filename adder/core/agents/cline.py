"""Cline tasks, from its command line and from its editor extension.

The two write different files and count input differently. The extension keeps
`tasks/<id>/ui_messages.json`, where each request's `tokensIn` leaves the cache out.
The command line keeps `sessions/<id>/<id>.messages.json`, where `inputTokens` is the
whole request with the cache inside. Reading either by the other's rule counts the cached
part twice or not at all.

The command line's `outputTokens` can leave the reasoning out and record it nowhere. In
version 3.0.77, on an OpenAI-compatible provider, a reply billed at 51 tokens with 20 of
them reasoning is saved as 31. adder reads what is saved, so there it under-counts.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from adder.core.agents.base import Agent, iso_ms, load_json, model_id, slug, text
from adder.core.ingest import Usage, count

_EXTENSION = ("User", "globalStorage", "saoudrizwan.claude-dev")
_EDITORS = tuple(
    (*base, editor, *_EXTENSION)
    for base in (("Library", "Application Support"), (".config",), ("AppData", "Roaming"))
    for editor in ("Code", "Code - Insiders", "Cursor", "Windsurf", "VSCodium"))
_TASK = "ui_messages.json"
# Rows that add up requests the file does not hold: ones the user deleted, and helpers'.
_SUMS = ("deleted_api_reqs", "subagent_usage")
SUMMED = "cline-summed-requests"
_SESSION = ".messages.json"


class Cline(Agent):
    """Cline. A task that does not name its model is counted as unread, not guessed."""

    name = harness = "cline"
    root = (".cline", "data")
    folder = _EXTENSION[-1]
    model_needs_reader = True          # `modelInfo.modelId`, with the provider beside it

    def root_in(self, home: Path | None = None) -> Path:
        """The command line's folder, or the first editor that holds tasks.

        One folder, because a root is one folder. Somebody using both names the other.
        """
        base = home or Path.home()
        own = base.joinpath(*self.root)
        if any((own / d).is_dir() for d in ("sessions", "tasks")):
            return own
        return next((p for parts in _EDITORS if (p := base.joinpath(*parts, "tasks")).is_dir()),
                    own)

    def claims(self, path: Path, head: str) -> bool:
        name, start = Path(path).name, head.lstrip()[:1]
        return ((name == _TASK and start == "[")
                or (name.endswith(_SESSION) and start == "{"))

    def usages(self, path: Path) -> Iterator[tuple[Usage, str, str]]:
        doc, task = load_json(path), Path(path).parent.name
        if Path(path).name == _TASK:
            for i, m in enumerate(doc if isinstance(doc, list) else ()):
                if isinstance(m, dict) and m.get("say") in ("api_req_started", *_SUMS):
                    yield from self._request(m, task, i)
            return
        about = load_json(Path(path).with_name(f"{task}.json"))
        project = slug(about.get("cwd")) if isinstance(about, dict) else ""
        messages = doc.get("messages") if isinstance(doc, dict) else None
        for i, m in enumerate(messages if isinstance(messages, list) else ()):
            if isinstance(m, dict) and m.get("role") == "assistant":
                yield from self._message(m, task, project, Path(path).name[:-len(_SESSION)], i)

    def _request(self, m: dict, task: str, i: int) -> Iterator[tuple[Usage, str, str]]:
        try:
            u = json.loads(m.get("text") or "")
        except (TypeError, ValueError, RecursionError):
            return
        if m.get("partial") is True or not isinstance(u, dict):
            return
        inp, out = count(u.get("tokensIn")), count(u.get("tokensOut"))
        read, write = count(u.get("cacheReads")), count(u.get("cacheWrites"))
        if not (inp or out or read or write):
            return
        if m["say"] in _SUMS:
            # Not a call, so not priced; and not nothing, so not dropped in silence.
            yield Usage(model=SUMMED, ts=iso_ms(m.get("ts")), msg_id=f"cline:{task}:{i}"), task, ""
            return
        yield Usage(
            uncached_in=inp, cache_read=read, cache_write=write, out=out,
            model=_named(m.get("modelInfo"), "modelId", "providerId"),
            ts=iso_ms(m.get("ts")), msg_id=f"cline:{task}:{i}",
        ), task, ""

    def _message(self, m: dict, task: str, project: str, agent: str, i: int
                 ) -> Iterator[tuple[Usage, str, str]]:
        u = m.get("metrics")
        if not isinstance(u, dict):
            return
        inp, out = count(u.get("inputTokens")), count(u.get("outputTokens"))
        read = min(count(u.get("cacheReadTokens")), inp)
        write = min(count(u.get("cacheWriteTokens")), inp - read)
        if not (inp or out):
            return
        content = m.get("content")
        yield Usage(
            uncached_in=inp - read - write, cache_read=read, cache_write=write, out=out,
            model=_named(m.get("modelInfo"), "id", "provider"),
            ts=iso_ms(m.get("ts")) or text(m.get("timestamp")),
            tools=[str(c["name"]) for c in (content if isinstance(content, list) else ())
                   if isinstance(c, dict) and c.get("type") == "tool_use" and c.get("name")],
            # A helper agent's file sits in the folder of the session that started it.
            sidechain=agent != task,
            msg_id=f"cline:{task}:{agent}:{m.get('id') or i}",
        ), task, project


def _named(info: Any, model: str, provider: str) -> str:
    info = info if isinstance(info, dict) else {}
    return model_id(info.get(model), info.get(provider)) or "unknown"
