"""Check a sum.reading_packet.v1 file in Python, independently of the JavaScript engine.

A reading packet is written by single_file_demo/engine.js (the page or scripts/sum_read.mjs). This
checker re-derives what it can without the JavaScript method: the text's SHA-256, that every passage,
tag and reader choice is a span of the text (offsets are UTF-16 code units, converted here explicitly),
that the ranking orders every passage once, that depths grow to the full text, and that each reader
choice changes what the method keeps at its depth. The selection itself is reported as not recomputed:
the method is implemented in JavaScript only.

The recipient's own policy is given on the command line, not taken from the packet: the largest file it
will read (--max-bytes) and, optionally, the text hash it expects from another channel (--expect-sha256).
The packet is unsigned; nothing here shows who made it. Standard library only.

    python scripts/reading_packet_check.py PACKET [--max-bytes N] [--expect-sha256 sha256-HEX] [--depth N] [--json]

Exit status: 0 checked, 1 refused (the reason is printed with a code), 2 usage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

SCHEMA = "sum.reading_packet.v1"
DEFAULT_MAX_BYTES = 64 * 1024 * 1024
MAX_TEXT_UNITS = 25_000_000


class Refused(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


class Utf16Text:
    """A text addressed by UTF-16 code units, as the JavaScript engine addresses it."""

    def __init__(self, text: str) -> None:
        self.units = text.encode("utf-16-le")
        self.length = len(self.units) // 2

    def _unit(self, i: int) -> int:
        return int.from_bytes(self.units[2 * i : 2 * i + 2], "little")

    def _splits_pair(self, i: int) -> bool:
        return 0 < i < self.length and 0xD800 <= self._unit(i - 1) <= 0xDBFF and 0xDC00 <= self._unit(i) <= 0xDFFF

    def span(self, start: Any, end: Any) -> str:
        if not (_is_int(start) and _is_int(end)) or start >= end or end > self.length:
            raise Refused("span_invalid", f"Span [{start}, {end}) is not a non-empty range inside the text.")
        if self._splits_pair(start) or self._splits_pair(end):
            raise Refused("span_invalid", f"Span [{start}, {end}) cuts a character in half.")
        return self.units[2 * start : 2 * end].decode("utf-16-le")

    def codepoint_offsets(self, positions: list[int]) -> dict[int, int]:
        """Code point offsets of ascending UTF-16 positions, in one pass over the text."""
        out: dict[int, int] = {}
        cp = unit = 0
        for target in sorted(set(positions)):
            while unit < target:
                unit += 2 if 0xD800 <= self._unit(unit) <= 0xDBFF else 1
                cp += 1
            out[target] = cp
        return out


def check(packet: Any, expect_sha256: str | None = None) -> dict[str, Any]:
    if not isinstance(packet, dict):
        raise Refused("malformed", "A reading packet is a JSON object.")
    if packet.get("schema") != SCHEMA:
        raise Refused("schema_unknown", f"Unsupported packet schema {str(packet.get('schema'))[:80]!r}.")
    src = packet.get("source")
    if not isinstance(src, dict) or not isinstance(src.get("text"), str) or not isinstance(src.get("text_sha256"), str):
        raise Refused("malformed", "The packet has no source text and hash.")
    text = src["text"]
    try:
        utf8 = text.encode("utf-8")
    except UnicodeEncodeError:
        raise Refused("malformed_text", "The packet's text holds an unpaired surrogate.") from None
    if "\r" in text:
        raise Refused("malformed_text", "The packet's text holds a carriage return; ingest gives every text LF line ends.")
    digest = "sha256-" + hashlib.sha256(utf8).hexdigest()
    if digest != src["text_sha256"]:
        raise Refused("text_hash_mismatch", "The text does not match its hash.")
    if expect_sha256 is not None and digest != expect_sha256:
        raise Refused("unexpected_text", f"The text's hash is {digest}, not the one this recipient expects.")
    t = Utf16Text(text)
    if t.length > MAX_TEXT_UNITS:
        raise Refused("too_large", "The packet's text is over the reader's limit.")
    rec = packet.get("distillation")
    if not isinstance(rec, dict) or not isinstance(rec.get("method"), str) or rec.get("offset_unit") != "utf16-code-unit":
        raise Refused("malformed", "The distillation record is malformed or uses another offset unit.")
    passages = rec.get("passages")
    if not isinstance(passages, list) or not passages:
        raise Refused("malformed", "The record has no passages.")
    prev_end = 0
    for i, p in enumerate(passages):
        if not isinstance(p, list) or len(p) != 3 or not _is_int(p[2]):
            raise Refused("span_invalid", f"Passage {i} is malformed.")
        t.span(p[0], p[1])
        if p[0] < prev_end:
            raise Refused("span_invalid", f"Passage {i} overlaps or precedes the one before it.")
        prev_end = p[1]
    n = len(passages)
    ranking = rec.get("ranking")
    if not isinstance(ranking, list) or len(ranking) != n or not all(_is_int(i) and i < n for i in ranking) or len(set(ranking)) != n:
        raise Refused("ranking_invalid", "The ranking is not an ordering of the passages.")
    if not _is_int(rec.get("ranked_count")) or rec["ranked_count"] > n:
        raise Refused("ranking_invalid", "ranked_count is out of range.")
    depths = rec.get("depths")
    if not isinstance(depths, list) or not depths:
        raise Refused("depth_invalid", "The record has no depths.")
    for i, d in enumerate(depths):
        if not isinstance(d, dict) or not isinstance(d.get("label"), str) or not _is_int(d.get("count")) or not 1 <= d["count"] <= n or not isinstance(d.get("budget"), dict):
            raise Refused("depth_invalid", f"Depth {i} is malformed.")
        if i and d["count"] <= depths[i - 1]["count"]:
            raise Refused("depth_invalid", "Depths must grow.")
    if depths[-1]["count"] != n:
        raise Refused("depth_invalid", "The last depth must be the full text.")
    tags = rec.get("tags")
    if not isinstance(tags, list):
        raise Refused("malformed", "The tags are malformed.")
    for tag in tags:
        if not isinstance(tag, dict) or not _is_int(tag.get("passages")):
            raise Refused("malformed", "The tags are malformed.")
        t.span(tag.get("start"), tag.get("end"))
    reader = packet.get("reader")
    if not isinstance(reader, dict) or not _is_int(reader.get("depth_index")) or reader["depth_index"] >= len(depths) or not isinstance(reader.get("choices"), list):
        raise Refused("choice_invalid", "The reader state is malformed.")
    rank_of = {p: r for r, p in enumerate(ranking)}
    seen: set[tuple[int, int]] = set()
    for c in reader["choices"]:
        if not isinstance(c, dict) or not _is_int(c.get("depth_index")) or c["depth_index"] >= len(depths) or not _is_int(c.get("passage")) or c["passage"] >= n:
            raise Refused("choice_invalid", "A reader choice names no passage.")
        s, e, _ = passages[c["passage"]]
        if c.get("start") != s or c.get("end") != e:
            raise Refused("choice_invalid", f"A reader choice's span is not passage {c['passage']}'s.")
        key = (c["depth_index"], c["passage"])
        if key in seen:
            raise Refused("choice_invalid", "Two reader choices name the same passage at one depth.")
        seen.add(key)
        kept = rank_of[c["passage"]] < depths[c["depth_index"]]["count"]
        if not ((c.get("choice") == "add" and not kept) or (c.get("choice") == "drop" and kept)):
            raise Refused("choice_invalid", "A reader choice does not change what the method keeps at its depth.")
    return {
        "schema": SCHEMA,
        "method": rec["method"],
        "text_hash": "consistent-not-authenticated" if expect_sha256 is None else "matches-recipient-pin",
        "spans": "resolved",
        "selection": "not-recomputed",
        "selection_reason": "the method is implemented in JavaScript only; run scripts/sum_read.mjs verify to recompute it",
        "reader_choices": "unsigned",
        "representation": "recorded-not-rechecked",
        "signature": "absent",
        "meaning": "not-measured",
    }


def view(packet: dict[str, Any], depth: int) -> dict[str, Any]:
    """The depth as the packet stores it, with the reader's changes, in Python's code point offsets too."""
    text = packet["source"]["text"]
    t = Utf16Text(text)
    rec = packet["distillation"]
    if not 0 <= depth < len(rec["depths"]):
        raise Refused("depth_invalid", f"There is no depth {depth}.")
    count = rec["depths"][depth]["count"]
    rule = set(rec["ranking"][:count])
    choice = {(c["depth_index"], c["passage"]): c["choice"] for c in packet["reader"]["choices"]}
    chosen = []
    for i, (s, e, w) in enumerate(rec["passages"]):
        c = choice.get((depth, i))
        if (i in rule and c != "drop") or (i not in rule and c == "add"):
            chosen.append((i, s, e, w, c == "add"))
    cp = t.codepoint_offsets([x for _, s, e, _, _ in chosen for x in (s, e)])
    kept = []
    for i, s, e, w, mine in chosen:
        cs, ce = cp[s], cp[e]
        if text[cs:ce] != t.span(s, e):
            raise Refused("span_invalid", f"Passage {i} reads differently in code points and UTF-16 units.")
        kept.append({"index": i, "utf16": [s, e], "codepoints": [cs, ce], "words": w, "by_reader": mine, "text": text[cs:ce]})
    return {"depth": depth, "label": rec["depths"][depth]["label"], "kept": kept}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("packet")
    ap.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES, help="refuse a file larger than this (recipient policy)")
    ap.add_argument("--expect-sha256", help="the text hash this recipient expects, from another channel")
    ap.add_argument("--depth", type=int, help="also print this depth as stored")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    path = Path(a.packet)
    try:
        size = path.stat().st_size
        if size > a.max_bytes:
            raise Refused("too_large", f"{path.name} is {size} bytes; this recipient reads at most {a.max_bytes}.")
        try:
            packet = json.loads(path.read_bytes())
        except (ValueError, UnicodeDecodeError) as e:
            raise Refused("malformed", f"{path.name} is not JSON: {e}") from None
        result = check(packet, a.expect_sha256)
        shown = view(packet, a.depth) if a.depth is not None else None
    except Refused as e:
        print(json.dumps({"ok": False, "code": e.code, "message": str(e)}) if a.json else f"REFUSED ({e.code}): {e}")
        return 1
    except FileNotFoundError:
        print(f"Not found: {path}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps({"ok": True, **result, **({"view": shown} if shown else {})}, ensure_ascii=False, indent=2))
    else:
        print("Checked in Python: the text matches its hash and every passage, tag and reader choice is a span of it; the selection was not recomputed (JavaScript-only method). The packet is unsigned.")
        print(json.dumps(result, indent=2))
        if shown:
            print(f"\nDepth {shown['depth']}, \"{shown['label']}\":")
            for k in shown["kept"]:
                print(f"[{k['utf16'][0]}-{k['utf16'][1]}]{' (kept by reader)' if k['by_reader'] else ''} {k['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
