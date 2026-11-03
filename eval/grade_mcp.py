#!/usr/bin/env python3
"""Grade the SARA MCP search on the locked 288-question exam.

Same hit rule as the SARA Lite bakeoff grader: an entry hits when
its doc matches a gold (doc_id, section) pair and its section
matches the gold section (or the gold section is None).

Gold doc ids are g0017 ids; they map to this corpus by URL via
data/doc_id_map.jsonl (the same map the pin resolution uses).
Chunk sections are recovered by scanning chunk text in order for
section-number tokens (manuals state the current section as they go).

Variants:
  baseline  pins off, expansion off, title sections off (= pre-port FTS)
  stageA    pins + expansion + title sections (no dense arm)
Dense variants are added once the dense arm lands.
"""
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from retrieval import Store  # noqa: E402

ROOT = Path(__file__).parent.parent
EXAM = Path.home() / "workspace/sara-lite/eval/training/exam_questions.jsonl"
SECTION_RE = re.compile(r"\b(\d{4}\.\d{2}\.\d{2}(?:\.\d{2})?)\b")
SETS = ["eval40", "e8", "masters200"]


SHORT_RE = re.compile(r"\b(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?|s\d{3}|appC-[a-z-]+)\b")
CHAPTER_RE = re.compile(r"Chapter (\d{4})|Ch (\d{4})")


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (s or "").lower())).strip()


def build_maps(db_path: Path):
    cache = Path(__file__).parent / "chunk_section_cache.json"
    if cache.exists() and cache.stat().st_mtime > db_path.stat().st_mtime:
        cached = json.loads(cache.read_text())
        chunk_section = {k: v for k, v in cached.items()}
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        url_to_doc = {}
        doc_title = {}
        for doc_id, title, url in conn.execute(
            "SELECT doc_id, title, url FROM docs"
        ):
            url_to_doc[url] = doc_id
            doc_title[doc_id] = title
        conn.close()
        legacy_url = {}
        for line in (ROOT / "data/doc_id_map.jsonl").open():
            entry = json.loads(line)
            legacy_url[entry.get("doc_id")] = entry.get("url", "")
        gold_to_mine = {gid: url_to_doc.get(url) for gid, url in legacy_url.items()}
        return gold_to_mine, doc_title, chunk_section
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    url_to_doc = {}
    doc_title = {}
    doc_text: dict[str, str] = {}
    for doc_id, title, url, text in conn.execute(
        "SELECT doc_id, title, url, text FROM docs"
    ):
        url_to_doc[url] = doc_id
        doc_title[doc_id] = title
        doc_text[doc_id] = text or ""
    sections_by_key: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for manual_id, section, chapter, text in conn.execute(
        "SELECT manual_id, section, chapter, text FROM sections"
    ):
        sections_by_key.setdefault((manual_id, chapter), []).append(
            (section, text or "")
        )
    chunks_by_doc: dict[str, list[tuple[int, str, str]]] = {}
    for chunk_id, doc_id, seq, text in conn.execute(
        "SELECT chunk_id, doc_id, seq, text FROM chunks ORDER BY doc_id, seq"
    ):
        chunks_by_doc.setdefault(doc_id, []).append((seq, chunk_id, text or ""))
    chunk_section: dict[str, str | None] = {}
    for doc_id, chunks in chunks_by_doc.items():
        title = doc_title.get(doc_id, "")
        manual = None
        chapter = None
        if title.startswith("IHCPPM"):
            manual = "ihcppm"
        elif title.startswith("DFR Policy Manual"):
            manual = "dfr"
        if manual:
            m = CHAPTER_RE.search(title)
            if m:
                chapter = m.group(1) or m.group(2)
        spans: list[tuple[int, str]] = []
        ndoc = ""
        if manual and chapter:
            ndoc = _norm_text(doc_text[doc_id])
            for section, stext in sections_by_key.get((manual, chapter), []):
                probe = _norm_text(stext)[:240]
                if len(probe) < 40:
                    continue
                pos = ndoc.find(probe)
                if pos >= 0:
                    spans.append((pos, section))
            spans.sort()
        running = 0
        current_section: str | None = None
        for _seq, chunk_id, text in chunks:
            if spans:
                nfull = _norm_text(text)
                nchunk = nfull[:240]
                pos = ndoc.find(nchunk, running) if nchunk else -1
                if pos >= 0:
                    running = pos + 1
                    end = pos + len(nfull)
                    overlapped = []
                    for i, (spos, sname) in enumerate(spans):
                        send = spans[i + 1][0] if i + 1 < len(spans) else len(ndoc)
                        if spos < end and send > pos:
                            overlapped.append(sname)
                    chunk_section[chunk_id] = overlapped or None
                else:
                    chunk_section[chunk_id] = None
            else:
                found = SHORT_RE.search(text)
                if found:
                    current_section = found.group(1)
                chunk_section[chunk_id] = (
                    [current_section] if current_section else None
                )
    conn.close()
    cache.write_text(json.dumps(chunk_section))
    legacy_url = {}
    for line in (ROOT / "data/doc_id_map.jsonl").open():
        entry = json.loads(line)
        legacy_url[entry.get("doc_id")] = entry.get("url", "")
    gold_to_mine = {
        gid: url_to_doc.get(url) for gid, url in legacy_url.items()
    }
    return gold_to_mine, doc_title, chunk_section


def pin_entry(pin, gold_to_mine, doc_title):
    if pin.get("kind") == "section":
        return {"pin_section": pin["section"], "pin_manual": pin.get("manual")}
    return {"doc_id": pin.get("doc_id"), "section": None}


def is_hit(entry, pairs, gold_to_mine, doc_title, doc_only=False):
    for gold_doc, gold_section in pairs:
        my_doc = gold_to_mine.get(gold_doc)
        if "pin_section" in entry:
            if gold_section is not None and entry["pin_section"] == gold_section:
                title = doc_title.get(my_doc or "", "")
                manual = entry.get("pin_manual") or ""
                if (manual == "ihcppm" and title.startswith("IHCPPM")) or (
                    manual == "dfr" and title.startswith("DFR")
                ) or not manual:
                    return True
            continue
        if my_doc is None or entry.get("doc_id") != my_doc:
            continue
        if doc_only or gold_section is None:
            return True
        sections = entry.get("section")
        if sections and gold_section in sections:
            return True
    return False


def grade(store: Store, exam, gold_to_mine, doc_title, chunk_section):
    res = {s: {5: 0, 15: 0, 30: 0} for s in SETS + ["total"]}
    sizes = {s: 0 for s in SETS}
    pin_fired = 0
    for row in exam:
        sizes[row["set"]] += 1
        found = store.search(row["question"], 30)
        entries = [
            pin_entry(p, gold_to_mine, doc_title) for p in found["pins"]
        ]
        if found["pins"]:
            pin_fired += 1
        for hit in found["results"]:
            entries.append(
                {
                    "doc_id": hit["doc_id"],
                    "section": chunk_section.get(hit["chunk_id"]),
                }
            )
        for k in (5, 15, 30):
            if any(
                is_hit(e, row["label_pairs"], gold_to_mine, doc_title)
                for e in entries[:k]
            ):
                res[row["set"]][k] += 1
                res["total"][k] += 1
        if any(
            is_hit(e, row["label_pairs"], gold_to_mine, doc_title, doc_only=True)
            for e in entries[:15]
        ):
            res[row["set"]].setdefault("doc15", 0)
            res[row["set"]]["doc15"] += 1
            res["total"].setdefault("doc15", 0)
            res["total"]["doc15"] += 1
    return res, sizes, pin_fired


def main() -> int:
    db_path = Path(os.environ.get("SARA_DB", ROOT / "data/sara.db"))
    exam = [json.loads(l) for l in EXAM.open()]
    gold_to_mine, doc_title, chunk_section = build_maps(db_path)
    mapped = sum(
        1
        for row in exam
        for pair in row["label_pairs"]
        if gold_to_mine.get(pair[0])
    )
    total_pairs = sum(len(row["label_pairs"]) for row in exam)
    print(f"gold pairs mapped: {mapped}/{total_pairs}")
    variants = {
        "baseline": dict(
            use_pins=False, use_expand=False, use_title=False, use_dense=False
        ),
        "stageA": dict(
            use_pins=True, use_expand=True, use_title=True, use_dense=False
        ),
        "full": dict(
            use_pins=True, use_expand=True, use_title=True, use_dense=True
        ),
    }
    for name, flags in variants.items():
        store = Store(db_path, **flags)
        res, sizes, pin_fired = grade(
            store, exam, gold_to_mine, doc_title, chunk_section
        )
        print(f"\n== {name} (pins fired on {pin_fired}/{len(exam)}) ==")
        for s in SETS + ["total"]:
            n = sizes[s] if s != "total" else len(exam)
            print(
                f"  {s:11s} n={n:3d}  top5 {res[s][5]:3d}  "
                f"top15 {res[s][15]:3d}  top30 {res[s][30]:3d}  "
                f"doc15 {res[s].get('doc15', 0):3d}"
            )
    print("\nreference: pins+fusion champion top15 238/288, top5 196/288")
    return 0


if __name__ == "__main__":
    sys.exit(main())
