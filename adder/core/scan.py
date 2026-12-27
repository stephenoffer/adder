"""One read of the transcripts, for every report that needs the raw records.

`adder doctor` runs three reports that each opened and parsed every transcript:
on 34,000 files that was most of its fourteen minutes. And each had its own idea
of which lines could be skipped unparsed. The one in `tools` skipped the lines
that hold the user's prompts, and counted 2,279 tokens of them in a week that
had 5.4 million.
"""

from __future__ import annotations

import contextlib
import itertools
import json
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import IO, Any

from adder.core.trace import forked_from, transcripts

# A generator that is sent `(path, None)` as each file starts, then
# `(path, record)`, then None once, and returns its report. It yields True while
# it wants every record of the file and not only the kinds in `_KINDS`.
Reader = Generator[bool, Any, Any]

# Everything a report reads is one of these. Close to half the bytes in a
# transcript directory are attachments and request logs.
_KINDS = (b'"assistant"', b'"user"', b'"compact_boundary"', b'"queued_command"')

# Claude Code's log of what it sent. It quotes the conversation, so it holds the words
# above, and no report reads it. It was a sixth of everything parsed here.
_SENT = b'{"type":"api-request-blob"'


# Set on a record that a fork copied and another file has too. Not dropped here: what
# a fork holds in its context is a fact about the fork.
COPY = "adder:copy"

# `/branch` writes the copies first, after two or three records of its own.
_HEAD = 20


class Copies:
    """Which records a forked conversation's file repeats from another file.

    A copy keeps its original's `uuid`, so the first file to hold one keeps it.
    `paths` is the order that makes that the original: forks last, and after what
    they were forked from. Asking only whether a parent's file exists was wrong
    wherever one was missing: it counted turns twice, or not at all.
    """

    def __init__(self, paths: list[Path]) -> None:
        links = {p: up for p in paths if p.suffix == ".jsonl" and (up := _forked_file(p))}
        by_name = {p.stem: up for p, up in links.items()}

        def depth(name: str) -> int:
            passed: list[str] = []
            while name in by_name and name not in passed:
                passed.append(name)
                name = by_name[name]
            return len(passed)

        self.paths = sorted(paths, key=lambda p: (depth(p.stem), p.stem) if p in links else (0, ""))
        self._held: dict[str, Path] = {}
        self._repeated: set[str] = set()
        for path in links:
            with contextlib.suppress(OSError), path.open(encoding="utf-8",
                                                         errors="replace") as fh:
                for line in fh:
                    if '"forkedFrom"' in line and (d := _record(line)) and forked_from(d):
                        self._repeated.add(str(d.get("uuid") or ""))
        self._repeated.discard("")

    def has(self, d: dict, path: Path) -> bool:
        """Is this a repeat of a record already seen in another file? Ask of every record."""
        uid = d.get("uuid")
        # Held by whoever has it first, but only a fork's own record can be the copy.
        return (isinstance(uid, str) and uid in self._repeated
                and self._held.setdefault(uid, path) != path and bool(forked_from(d)))


def _record(line: str) -> dict | None:
    try:
        d = json.loads(line)
    except (ValueError, RecursionError):
        return None
    return d if isinstance(d, dict) else None


def _lines(fh: IO[bytes]) -> Iterator[bytes]:
    """The lines of a file, ended any of the three ways text mode takes for an ending."""
    for line in fh:
        if b"\r" in line:
            yield from line.splitlines()
        else:
            yield line


def _forked_file(path: Path) -> str:
    """The conversation this file was forked from, or ""."""
    if "subagents" in path.parts:
        return ""
    with contextlib.suppress(OSError), path.open(encoding="utf-8", errors="replace") as fh:
        for line in itertools.islice(fh, _HEAD):
            if '"forkedFrom"' in line and (up := forked_from(_record(line))):
                return up
    return ""


def read_records(root: Path | str, readers: list[Reader], *, window=None) -> list[Any]:
    """Send every record under `root` to each reader, and return their reports."""
    for r in readers:
        next(r)
    copies = Copies(transcripts(root, window=window))
    for path in copies.paths:
        # Every reader has to be sent it, so the list comes before the `any`.
        wants = [r.send((path, None)) for r in readers]
        try:
            fh = path.open("rb")            # decoded below, where a line is wanted
        except OSError:
            continue
        with fh:
            for line in _lines(fh):
                # One reader asking for everything must not change what another
                # sees, so each is sent only what it would read alone.
                kind = any(k in line for k in _KINDS) and not line.startswith(_SENT)
                if not kind and not any(wants):
                    continue
                d = _record(line.decode("utf-8", "replace"))
                if d is None:
                    continue
                d[COPY] = copies.has(d, path)       # before the window can hide one
                if window is not None and not window.keeps_record(d, path.parent.name):
                    continue
                wants = [r.send((path, d)) if kind or want else want
                         for r, want in zip(readers, wants, strict=True)]
    return [_finish(r) for r in readers]


def _finish(reader: Reader) -> Any:
    try:
        reader.send(None)
    except StopIteration as done:
        return done.value
    raise RuntimeError("a reader must return when it is sent None")
