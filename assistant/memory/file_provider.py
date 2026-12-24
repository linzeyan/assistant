"""File-backed memory provider.

One append-only JSONL file under the memory dir. Persistence is just the file: a
fresh instance over the same dir sees prior entries.

Search has two modes. With an ``Embedder`` injected (mlx-embeddings installed), each
entry is stored with its embedding and search ranks by cosine similarity — true
semantic recall. Without one, it falls back to keyword-overlap scoring with recency
as the tiebreak. The stored embedding is an implementation detail: it is stripped
from every dict handed back to callers / the API.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import uuid
from array import array
from bisect import bisect
from dataclasses import dataclass, field
from datetime import datetime, timezone
from operator import mul
from pathlib import Path
from typing import TYPE_CHECKING

from .provider import MemoryProvider

if TYPE_CHECKING:
    from assistant.models.mlx_embeddings import Embedder


@dataclass
class _Record:
    line: int  # index of the entry's line in the file
    entry: dict  # what callers and the API see: everything but the embedding
    unit: array | None  # the embedding scaled to length 1


@dataclass
class _Snapshot:
    stamp: tuple[int, int, int] | None = None  # (inode, mtime, size) of the file parsed
    records: list[_Record] = field(default_factory=list)
    lines: int = 0


def _record(line: int, raw: bytes) -> _Record | None:
    if not raw.strip():
        return None
    try:
        entry = json.loads(raw.decode("utf-8", "replace"))
    except json.JSONDecodeError:
        return None  # tolerate a corrupt line rather than losing all memory
    if not isinstance(entry, dict):
        return None
    vector = entry.pop("embedding", None)
    return _Record(line, entry, _unit(vector) if isinstance(vector, list) else None)


def _line(entry: dict, embedding: list[float] | None) -> bytes:
    stored = {**entry, "embedding": embedding} if embedding is not None else entry
    return json.dumps(stored, ensure_ascii=False).encode() + b"\n"


# Cosine floor for semantic recall, measured against the default embedder
# (bge-small-en-v1.5): related pairs score 0.62-0.76 in English but only ~0.51 in
# CJK (the model is English-only), while unrelated pairs span 0.27-0.59. 0.5 keeps
# every measured true hit — no recall regression vs the old unfiltered top-k —
# while dropping the bulk of English-query noise; raising it further has to wait
# for a multilingual embedder.
_MIN_COSINE = 0.5


def _unit(vector: list[float]) -> array:
    norm = math.sqrt(sum(map(mul, vector, vector))) or 1.0
    return array("d", [x / norm for x in vector])


class FileMemoryProvider(MemoryProvider):
    def __init__(self, memory_dir: Path, embedder: "Embedder | None" = None):
        self._path = Path(memory_dir) / "memories.jsonl"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._embedder = embedder
        self._snapshot = _Snapshot()

    def _semantic_enabled(self) -> bool:
        return self._embedder is not None and self._embedder.available()

    def _stamp(self) -> tuple[int, int, int] | None:
        try:
            st = os.stat(self._path)
        except OSError:
            return None
        return (st.st_ino, st.st_mtime_ns, st.st_size)

    def _parse(self) -> _Snapshot:
        # Stamped before reading: a write that lands meanwhile makes the next call parse again.
        stamp = self._stamp()
        if stamp is None:
            return _Snapshot()
        snapshot = _Snapshot(stamp)
        # Lines end at b"\n" only. str.splitlines also cuts at U+2028 and U+0085, which
        # json.dumps leaves as they are inside a memory's text.
        with self._path.open("rb") as f:
            for raw in f:
                if (record := _record(snapshot.lines, raw)) is not None:
                    snapshot.records.append(record)
                snapshot.lines += 1
        return snapshot

    async def _records(self) -> list[_Record]:
        """Every entry, oldest first. The file is parsed only when it changed since last time,
        by us or by anyone else, and off the event loop: thousands of embeddings take a while."""
        while self._snapshot.stamp != self._stamp():
            self._snapshot = await asyncio.to_thread(self._parse)
        return self._snapshot.records

    async def _embed(self, content: str, tags: list[str]) -> list[float] | None:
        if not self._semantic_enabled():
            return None
        # Embed the content (+ tags) so future queries can match it semantically.
        try:
            vectors = await self._embedder.embed([" ".join([content, *tags])])
        except Exception:
            return None  # never let an embedding failure lose the memory itself
        return list(vectors[0]) if vectors else None

    async def write(self, content: str, tags: list[str] | None = None) -> dict:
        entry = {
            "id": uuid.uuid4().hex[:8],
            "content": content,
            "tags": tags or [],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        embedding = await self._embed(content, entry["tags"])
        raw = _line(entry, embedding)
        known = self._snapshot
        current = known.stamp is not None and known.stamp == self._stamp()
        with self._path.open("ab") as f:
            f.write(raw)
        stamp = self._stamp()
        if current and stamp is not None and stamp[2] == known.stamp[2] + len(raw):
            unit = _unit(embedding) if embedding else None
            known.records.append(_Record(known.lines, entry, unit))
            known.lines += 1
            known.stamp = stamp
        return dict(entry)

    async def search(self, query: str, limit: int = 5) -> list[dict]:
        if not query.strip():
            return []
        records = await self._records()
        if self._semantic_enabled():
            hits = await self._semantic_search(records, query, limit)
            if hits is not None:
                # Union in exact-term matches: they bridge what the embedder misses
                # (identifiers, CJK under the English-only default model).
                if len(hits) < limit:
                    seen = {h["id"] for h in hits}
                    extra = [
                        h
                        for h in self._keyword_search(records, query, limit)
                        if h["id"] not in seen
                    ]
                    hits += extra[: limit - len(hits)]
                return hits
        return self._keyword_search(records, query, limit)

    async def _semantic_search(
        self, records: list[_Record], query: str, limit: int
    ) -> list[dict] | None:
        embedded = [(r.unit, r.entry) for r in records if r.unit is not None]
        if not embedded:
            return None  # nothing embedded yet -> let keyword search handle it
        try:
            query_unit = _unit((await self._embedder.embed([query]))[0])
        except Exception:
            return None
        scored = [(sum(map(mul, query_unit, unit)), e) for unit, e in embedded]
        # Below-floor entries are noise, not context: injecting them every turn is
        # how memory becomes a garbage dump. Ties go to the newer entry so a
        # superseding fact outranks the stale one it replaces.
        relevant = [(s, e) for s, e in scored if s >= _MIN_COSINE]
        relevant.sort(key=lambda t: (t[0], t[1].get("created_at", "")), reverse=True)
        return [dict(e) for _, e in relevant[:limit]]

    def _keyword_search(self, records: list[_Record], query: str, limit: int) -> list[dict]:
        terms = query.lower().split()
        if not terms:
            return []
        scored: list[tuple[int, int, dict]] = []
        for idx, r in enumerate(records):  # idx encodes recency (higher == newer)
            e = r.entry
            haystack = (e.get("content", "") + " " + " ".join(e.get("tags", []))).lower()
            score = sum(1 for t in terms if t in haystack)
            if score:
                scored.append((score, idx, e))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [dict(e) for _, _, e in scored[:limit]]

    async def all(self) -> list[dict]:
        return [dict(r.entry) for r in reversed(await self._records())]  # most recent first

    async def update(
        self, entry_id: str, content: str, tags: list[str] | None = None
    ) -> dict | None:
        tags = tags or []
        if not any(r.entry.get("id") == entry_id for r in await self._records()):
            return None
        embedding = await self._embed(content, tags)  # content changed — the old vector is stale
        target = next(
            (r for r in await self._records() if r.entry.get("id") == entry_id), None
        )
        if target is None:
            return None  # deleted while the new text was being embedded
        entry = {**target.entry, "content": content, "tags": tags}
        self._rewrite({target.line: _line(entry, embedding)})
        return entry

    async def delete(self, entry_id: str) -> bool:
        gone = [r.line for r in await self._records() if r.entry.get("id") == entry_id]
        if not gone:
            return False
        self._rewrite(dict.fromkeys(gone))
        return True

    def _rewrite(self, changes: dict[int, bytes | None]) -> None:
        """Replace or (``None``) drop lines, by index. The append-only file is the fast path;
        edit/delete pay a full copy. Written to a temp file then atomically replaced so a crash
        mid-write can't truncate memory."""
        tmp = self._path.with_suffix(".jsonl.tmp")
        with self._path.open("rb") as src, tmp.open("wb") as dst:
            for i, raw in enumerate(src):
                if (new := changes.get(i, raw)) is not None:
                    dst.write(new)
        tmp.replace(self._path)
        known, self._snapshot = self._snapshot, _Snapshot(self._stamp())
        dropped = sorted(i for i, new in changes.items() if new is None)
        for r in known.records:
            line = r.line - bisect(dropped, r.line)
            if r.line not in changes:
                self._snapshot.records.append(_Record(line, r.entry, r.unit))
            elif (new := changes[r.line]) is not None:
                self._snapshot.records.append(_record(line, new))
        self._snapshot.lines = known.lines - len(dropped)
