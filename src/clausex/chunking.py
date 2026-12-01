"""Split a contract into paragraph-sized chunks while keeping character offsets."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .data import Contract


@dataclass
class Chunk:
    start: int
    end: int
    text: str


def chunk_text(text: str, min_chars: int = 200, max_chars: int = 1500) -> list[Chunk]:
    """Split on line breaks, then merge short pieces and split very long ones."""
    pieces = [(m.start(), m.end()) for m in re.finditer(r"[^\n]+", text)]
    chunks: list[Chunk] = []
    cur_start = cur_end = None
    for s, e in pieces:
        if cur_start is None:
            cur_start, cur_end = s, e
        elif cur_end - cur_start < min_chars and e - cur_start <= max_chars:
            cur_end = e
        else:
            chunks.extend(_split_long(text, cur_start, cur_end, max_chars))
            cur_start, cur_end = s, e
    if cur_start is not None:
        chunks.extend(_split_long(text, cur_start, cur_end, max_chars))
    return [c for c in chunks if c.text.strip()]


def _split_long(text: str, start: int, end: int, max_chars: int) -> list[Chunk]:
    out = []
    while end - start > max_chars:
        cut = text.rfind(". ", start, start + max_chars)
        cut = cut + 1 if cut > start + max_chars // 3 else start + max_chars
        out.append(Chunk(start, cut, text[start:cut]))
        start = cut
    out.append(Chunk(start, end, text[start:end]))
    return out


def label_chunks(contract: Contract, chunks: list[Chunk], clause: str) -> list[int]:
    """1 if a chunk overlaps any attorney-labeled span for the clause."""
    spans = contract.gold.get(clause, [])
    return [int(any(s < c.end and e > c.start for s, e in spans)) for c in chunks]
