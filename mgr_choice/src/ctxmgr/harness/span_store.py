"""Deterministic lossless edits on lines of a rendered CLM transcript.

The caller supplies only the editable portion of the actor's live mirror.
Planning and committing are separate because the native token gate can reject an edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import re

_HEADER = re.compile(r"^\[\[CTX_TURN (\d+) role=([A-Za-z]+)\]\]\n", re.MULTILINE)
_RANGE = re.compile(r"([1-9]\d*)(?:-([1-9]\d*))?")
_ID = re.compile(r"A[1-9]\d*")


@dataclass
class SpanPlan:
    text: str
    added: dict[str, str] = field(default_factory=dict)
    restored: tuple[str, ...] = ()


class SpanStore:
    """Episode-local archive; opaque placeholders refer to exact source text."""

    def __init__(self):
        self.archive: dict[str, str] = {}
        self.tag: str | None = None
        self.next_id = 1

    def marker(self, archive_id: str) -> str:
        return f"[[CTXSPAN:{self.tag}:{archive_id}]]"

    @staticmethod
    def _turns(text):
        matches = list(_HEADER.finditer(text))
        turns = {}
        for i, match in enumerate(matches):
            start = match.end()
            stop = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            if i + 1 < len(matches) and text[start:stop].endswith("\n\n"):
                stop -= 2  # The native renderer's separator belongs to neither turn.
            num = int(match.group(1))
            if num in turns:
                raise ValueError("ambiguous turn headers; cannot address these turns")
            turns[num] = (match.group(2), start, stop, text[start:stop].splitlines(keepends=True))
        return turns

    def read_only(self, action: str, args: list[str], text: str) -> str:
        if action == "LIST":
            turns = self._turns(text)
            if not args:
                return "\n".join(
                    f"{num} {role}: {len(lines)} lines | "
                    + next((line.strip()[:80] for line in lines if line.strip()), "")
                    for num, (role, _, _, lines) in turns.items()
                ) or "(no editable turns)"
            if len(args) != 1 or not args[0].isdigit() or int(args[0]) not in turns:
                raise ValueError("LIST expects an existing turn number or no arguments")
            lines = turns[int(args[0])][3]
            return "\n".join(f"{i}: {line.rstrip()[:120]}" for i, line in enumerate(lines, 1))
        if action == "READ" and len(args) == 1 and args[0] in self.archive:
            return self.archive[args[0]]
        if action == "FIND" and len(args) == 1 and args[0]:
            needle = args[0].casefold()
            return "\n".join(
                f"{key}: {line}" for key, body in self.archive.items()
                for line in body.splitlines() if needle in line.casefold()
            ) or "(no archived matches)"
        raise ValueError("use READ <archive-id> or FIND 'literal text'")

    @staticmethod
    def _indices(parts: str, n: int) -> set[int]:
        if parts == "*":
            return set(range(n))
        selected = set()
        for part in parts.split(","):
            m = _RANGE.fullmatch(part)
            if m is None:
                raise ValueError("use 1-based lines or inclusive ranges, e.g. 1,3-8")
            lo, hi = int(m[1]), int(m[2] or m[1])
            if hi < lo or hi > n:
                raise ValueError(f"range {part} is outside 1..{n}")
            selected.update(range(lo - 1, hi))
        return selected

    def plan(self, action: str, selectors: list[str], text: str) -> SpanPlan:
        if not selectors:
            raise ValueError("at least one selector is required")
        if action == "RESTORE":
            if len(set(selectors)) != len(selectors):
                raise ValueError("duplicate archive ID")
            for key in selectors:
                if not _ID.fullmatch(key) or key not in self.archive:
                    raise ValueError(f"unknown archive ID {key[:40]}")
                marker = self.marker(key)
                # Only a standalone placeholder is a valid insertion site; a tool
                # observation or an assistant quoting its own command is not one.
                locations = list(re.finditer(r"^" + re.escape(marker) + r"(?=\n|$)", text, re.M))
                if len(locations) != 1:
                    raise ValueError(f"{key} does not have one live placeholder; use READ")
                p = locations[0]
                body = self.archive[key]
                if body.endswith("\n") and text[p.end():].startswith("\n"):
                    body = body[:-1]  # marker carries the original trailing newline
                text = text[:p.start()] + body + text[p.end():]
            return SpanPlan(text, restored=tuple(selectors))
        if action not in {"ARCHIVE", "KEEP"}:
            raise ValueError("unknown ctxspan action")
        if self.tag is None:
            self.tag = sha256(text.encode("utf-8")).hexdigest()[:8]
        turns, requested = self._turns(text), {}
        for selector in selectors:
            tid, sep, ranges = selector.partition(":")
            if not sep or not re.fullmatch(r"[1-9]\d*", tid) or int(tid) not in turns:
                raise ValueError("expected an existing turn:line-range, e.g. 2:3-8")
            num = int(tid)
            if num in requested:
                raise ValueError("combine ranges for a turn, e.g. 2:3-8,11")
            requested[num] = self._indices(ranges, len(turns[num][3]))
        added, replacements = {}, []
        for num in sorted(requested):
            _, start, end, lines = turns[num]
            chosen = requested[num]
            remove = chosen if action == "ARCHIVE" else set(range(len(lines))) - chosen
            remove = {i for i in remove if not lines[i].startswith(f"[[CTXSPAN:{self.tag}:")}
            chunks, i = [], 0
            while i < len(lines):
                if i not in remove:
                    chunks.append(lines[i])
                    i += 1
                    continue
                j = i + 1
                while j in remove:
                    j += 1
                body = "".join(lines[i:j])
                key = f"A{self.next_id + len(added)}"
                added[key] = body
                chunks.append(self.marker(key) + ("\n" if body.endswith("\n") else ""))
                i = j
            replacements.append((start, end, "".join(chunks)))
        for start, end, body in reversed(replacements):
            text = text[:start] + body + text[end:]
        return SpanPlan(text, added=added)

    def commit(self, plan: SpanPlan):
        self.archive.update(plan.added)
        self.next_id += len(plan.added)
        # Keep archived copies readable even after restoring.
