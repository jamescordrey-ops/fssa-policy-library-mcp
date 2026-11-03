#!/usr/bin/env python3
"""Grade the SARA MCP search with an aligned section labeller.

This is grade_mcp.py with one change: how chunk sections are labelled
for non-manual documents. grade_mcp.py labels those chunks by scanning
chunk text for short section tokens, which produces garbage labels
(``05.06`` out of a form number, ``10.05`` out of ``2615.10.05``), and
it can never produce synthesized ids such as ``s018`` or ``appE``.

Here, for every exam gold document, the old g0017 chunks (which carry
native per-chunk section labels) are aligned into the g0019 document
text: each g0017 chunk's normalized text probe (first 240 normalized
chars) is located in the normalized g0019 doc text, the hits become
position spans labelled with the g0017 section, and a g0019 chunk
takes the sections of the spans it overlaps (the same overlap logic
shape grade_mcp.py uses for manual sections). Manual documents keep
grade_mcp.py's structured-section spans. The hit rule, the pin
handling, and the search variants are unchanged.

The default run grades the keyword-only variant (stageA flags: pins +
expansion + title sections, no dense arm) once and scores the same
search results under both labellers, so the two section scores are
directly comparable.

Coverage printed by this script: for each exam gold pair with a
section, whether at least one chunk of the mapped g0019 document
carries that gold section under the aligned labeller.
"""
import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import grade_mcp  # noqa: E402  (read-only reuse: hit rule, constants)
from grade_mcp import (  # noqa: E402
    CHAPTER_RE,
    EXAM,
    ROOT,
    SETS,
    SHORT_RE,
    _norm_text,
    is_hit,
    pin_entry,
)
from retrieval import Store  # noqa: E402

G0017_CHUNKS = (
    Path.home()
    / "workspace/sara-lite/eval/fixpass/g0017-build/chunks_g0017.jsonl"
)
ALIGNED_CACHE = Path(__file__).parent / "chunk_section_cache_aligned.json"
PROBE_CHARS = 240
MIN_PROBE_CHARS = 40

VARIANTS = {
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


def load_legacy_url_map() -> dict[int, str]:
    legacy_url = {}
    for line in (ROOT / "data/doc_id_map.jsonl").open():
        entry = json.loads(line)
        legacy_url[entry.get("doc_id")] = entry.get("url", "")
    return legacy_url


def load_db(db_path: Path):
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
    conn.close()
    return url_to_doc, doc_title, doc_text, sections_by_key, chunks_by_doc


def load_legacy_chunks(gold_ids: set[int]) -> dict[int, list[tuple[str, str]]]:
    """g0017 (section, text) chunks for the exam gold docs, in file order."""
    legacy: dict[int, list[tuple[str, str]]] = {}
    with G0017_CHUNKS.open() as handle:
        for line in handle:
            row = json.loads(line)
            doc_id = row.get("doc_id")
            section = row.get("section")
            if doc_id in gold_ids and section:
                legacy.setdefault(doc_id, []).append((section, row.get("text") or ""))
    return legacy


def manual_spans(ndoc: str, sections: list[tuple[str, str]]):
    spans = []
    for section, stext in sections:
        probe = _norm_text(stext)[:PROBE_CHARS]
        if len(probe) < MIN_PROBE_CHARS:
            continue
        pos = ndoc.find(probe)
        if pos >= 0:
            spans.append((pos, [section]))
    spans.sort(key=lambda item: item[0])
    return spans


def aligned_spans(ndoc: str, legacy_chunks: list[tuple[str, str]]):
    """Position spans from g0017 chunk probes; same-start labels merge."""
    by_pos: dict[int, list[str]] = {}
    found = 0
    for section, text in legacy_chunks:
        probe = _norm_text(text)[:PROBE_CHARS]
        if len(probe) < MIN_PROBE_CHARS:
            continue
        pos = ndoc.find(probe)
        if pos < 0:
            continue
        found += 1
        labels = by_pos.setdefault(pos, [])
        if section not in labels:
            labels.append(section)
    spans = sorted(by_pos.items())
    return spans, found


def assign_overlaps(chunks, ndoc: str, spans) -> dict[str, list[str] | None]:
    """grade_mcp.py's overlap logic: locate each chunk in the doc text
    in order, then take the sections of the spans its interval overlaps."""
    labelled: dict[str, list[str] | None] = {}
    running = 0
    for _seq, chunk_id, text in chunks:
        nfull = _norm_text(text)
        nchunk = nfull[:PROBE_CHARS]
        pos = ndoc.find(nchunk, running) if nchunk else -1
        if pos < 0:
            labelled[chunk_id] = None
            continue
        running = pos + 1
        end = pos + len(nfull)
        overlapped: list[str] = []
        for i, (spos, snames) in enumerate(spans):
            send = spans[i + 1][0] if i + 1 < len(spans) else len(ndoc)
            if spos < end and send > pos:
                for name in snames:
                    if name not in overlapped:
                        overlapped.append(name)
        labelled[chunk_id] = overlapped or None
    return labelled


def assign_short_scan(chunks) -> dict[str, list[str] | None]:
    """grade_mcp.py's fallback for docs without spans (kept only for
    documents no gold pair points at; their labels cannot score)."""
    labelled: dict[str, list[str] | None] = {}
    current_section: str | None = None
    for _seq, chunk_id, text in chunks:
        found = SHORT_RE.search(text)
        if found:
            current_section = found.group(1)
        labelled[chunk_id] = [current_section] if current_section else None
    return labelled


def manual_key(title: str):
    manual = None
    if title.startswith("IHCPPM"):
        manual = "ihcppm"
    elif title.startswith("DFR Policy Manual"):
        manual = "dfr"
    chapter = None
    if manual:
        match = CHAPTER_RE.search(title)
        if match:
            chapter = match.group(1) or match.group(2)
    return manual, chapter


def build_aligned_maps(db_path: Path, exam):
    meta = {
        "db_mtime_ns": db_path.stat().st_mtime_ns,
        "db_size": db_path.stat().st_size,
        "g0017_mtime_ns": G0017_CHUNKS.stat().st_mtime_ns,
        "g0017_size": G0017_CHUNKS.stat().st_size,
    }
    if ALIGNED_CACHE.exists():
        cached = json.loads(ALIGNED_CACHE.read_text())
        if cached.get("meta") == meta:
            gold_to_mine = {
                int(k) if str(k).isdigit() else k: v
                for k, v in cached["gold_to_mine"].items()
            }
            return (
                gold_to_mine,
                cached["doc_title"],
                cached["chunk_section"],
                cached["coverage"],
            )
    url_to_doc, doc_title, doc_text, sections_by_key, chunks_by_doc = load_db(
        db_path
    )
    legacy_url = load_legacy_url_map()
    gold_to_mine = {gid: url_to_doc.get(url) for gid, url in legacy_url.items()}
    gold_ids = {pair[0] for row in exam for pair in row["label_pairs"]}
    legacy = load_legacy_chunks(gold_ids)
    legacy_by_mine: dict[str, list[tuple[str, str]]] = {}
    for gid, chunks in legacy.items():
        mine = gold_to_mine.get(gid)
        if mine:
            legacy_by_mine.setdefault(mine, []).extend(chunks)
    chunk_section: dict[str, list[str] | None] = {}
    probes_found = 0
    probes_total = 0
    docs_with_spans = 0
    for doc_id, chunks in chunks_by_doc.items():
        title = doc_title.get(doc_id, "")
        manual, chapter = manual_key(title)
        is_target = doc_id in legacy_by_mine
        spans = []
        ndoc = ""
        if manual and chapter:
            ndoc = _norm_text(doc_text[doc_id])
            spans = manual_spans(
                ndoc, sections_by_key.get((manual, chapter), [])
            )
        elif is_target:
            ndoc = _norm_text(doc_text[doc_id])
            legacy_chunks = legacy_by_mine[doc_id]
            probes_total += len(legacy_chunks)
            spans, found = aligned_spans(ndoc, legacy_chunks)
            probes_found += found
        if spans:
            docs_with_spans += 1
            chunk_section.update(assign_overlaps(chunks, ndoc, spans))
        elif is_target:
            # A gold non-manual doc the alignment could not place: label
            # nothing rather than fall back to the garbage short-token
            # scan this labeller exists to replace.
            for _seq, chunk_id, _text in chunks:
                chunk_section[chunk_id] = None
        else:
            chunk_section.update(assign_short_scan(chunks))
    coverage = compute_coverage(
        exam, gold_to_mine, chunks_by_doc, chunk_section
    )
    coverage["legacy_probes_found"] = probes_found
    coverage["legacy_probes_total"] = probes_total
    coverage["gold_docs_with_legacy_chunks"] = len(legacy)
    coverage["target_docs_with_spans"] = docs_with_spans
    ALIGNED_CACHE.write_text(
        json.dumps(
            {
                "meta": meta,
                "gold_to_mine": {str(k): v for k, v in gold_to_mine.items()},
                "doc_title": doc_title,
                "chunk_section": chunk_section,
                "coverage": coverage,
            }
        )
    )
    return gold_to_mine, doc_title, chunk_section, coverage


def compute_coverage(exam, gold_to_mine, chunks_by_doc, chunk_section):
    labels_by_doc: dict[str, set[str]] = {}
    for doc_id, chunks in chunks_by_doc.items():
        labels: set[str] = set()
        for _seq, chunk_id, _text in chunks:
            for name in chunk_section.get(chunk_id) or []:
                labels.add(name)
        labels_by_doc[doc_id] = labels
    cov = {
        "total_pairs": 0,
        "mapped_pairs": 0,
        "section_pairs": 0,
        "doc_only_pairs": 0,
        "labeled_section_pairs": 0,
        "manual_section_pairs": 0,
        "labeled_manual_section_pairs": 0,
        "nonmanual_section_pairs": 0,
        "labeled_nonmanual_section_pairs": 0,
    }
    manual_re = grade_mcp.SECTION_RE
    for row in exam:
        for gold_doc, gold_section in row["label_pairs"]:
            cov["total_pairs"] += 1
            mine = gold_to_mine.get(gold_doc)
            if mine:
                cov["mapped_pairs"] += 1
            if gold_section is None:
                cov["doc_only_pairs"] += 1
                continue
            cov["section_pairs"] += 1
            labeled = bool(
                mine and gold_section in labels_by_doc.get(mine, set())
            )
            if labeled:
                cov["labeled_section_pairs"] += 1
            if manual_re.fullmatch(str(gold_section)):
                cov["manual_section_pairs"] += 1
                if labeled:
                    cov["labeled_manual_section_pairs"] += 1
            else:
                cov["nonmanual_section_pairs"] += 1
                if labeled:
                    cov["labeled_nonmanual_section_pairs"] += 1
    cov["labeled_of_all_pairs"] = (
        cov["labeled_section_pairs"] + cov["doc_only_pairs"]
    )
    return cov


def grade_both(store: Store, exam, gold_to_mine, doc_title, labellers):
    pin_fired = 0
    collected = []
    for row in exam:
        found = store.search(row["question"], 30)
        if found["pins"]:
            pin_fired += 1
        pins = [pin_entry(p, gold_to_mine, doc_title) for p in found["pins"]]
        hits = [
            (hit["doc_id"], hit["chunk_id"]) for hit in found["results"]
        ]
        collected.append((row, pins, hits))
    res = {
        name: {s: {5: 0, 15: 0, 30: 0, "doc15": 0} for s in SETS + ["total"]}
        for name in labellers
    }
    sizes = {s: 0 for s in SETS}
    for row, pins, hits in collected:
        sizes[row["set"]] += 1
        for name, chunk_section in labellers.items():
            entries = list(pins)
            for doc_id, chunk_id in hits:
                entries.append(
                    {"doc_id": doc_id, "section": chunk_section.get(chunk_id)}
                )
            for k in (5, 15, 30):
                if any(
                    is_hit(e, row["label_pairs"], gold_to_mine, doc_title)
                    for e in entries[:k]
                ):
                    res[name][row["set"]][k] += 1
                    res[name]["total"][k] += 1
            if any(
                is_hit(
                    e,
                    row["label_pairs"],
                    gold_to_mine,
                    doc_title,
                    doc_only=True,
                )
                for e in entries[:15]
            ):
                res[name][row["set"]]["doc15"] += 1
                res[name]["total"]["doc15"] += 1
    return res, sizes, pin_fired


def print_coverage(cov) -> None:
    print("aligned labeller coverage (exam gold pairs):")
    print(f"  total pairs:            {cov['total_pairs']}")
    print(f"  mapped to a g0019 doc:  {cov['mapped_pairs']}")
    print(f"  doc-only (no section):  {cov['doc_only_pairs']}")
    print(f"  with a section:         {cov['section_pairs']}")
    print(
        "  section pairs labelled: "
        f"{cov['labeled_section_pairs']}/{cov['section_pairs']}"
    )
    print(
        "    manual sections:      "
        f"{cov['labeled_manual_section_pairs']}/{cov['manual_section_pairs']}"
    )
    print(
        "    non-manual sections:  "
        f"{cov['labeled_nonmanual_section_pairs']}/"
        f"{cov['nonmanual_section_pairs']}"
    )
    print(
        "  labelled of all pairs (section-labelled + doc-only): "
        f"{cov['labeled_of_all_pairs']}/{cov['total_pairs']}"
    )
    print(
        "  g0017 probes found in g0019 text: "
        f"{cov['legacy_probes_found']}/{cov['legacy_probes_total']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=sorted(VARIANTS),
        default="stageA",
        help="search variant to grade (default: stageA, keyword-only)",
    )
    parser.add_argument(
        "--labeller",
        choices=["both", "original", "aligned"],
        default="both",
    )
    parser.add_argument(
        "--coverage-only",
        action="store_true",
        help="build the aligned maps, print coverage, and stop",
    )
    args = parser.parse_args()
    db_path = Path(os.environ.get("SARA_DB", ROOT / "data/sara.db"))
    exam = [json.loads(line) for line in EXAM.open()]
    started = time.time()
    gold_to_mine, doc_title, aligned_section, coverage = build_aligned_maps(
        db_path, exam
    )
    print_coverage(coverage)
    print(f"aligned maps ready in {time.time() - started:.0f}s")
    if args.coverage_only:
        return 0
    labellers = {}
    if args.labeller in ("both", "aligned"):
        labellers["aligned"] = aligned_section
    if args.labeller in ("both", "original"):
        _g2m, _titles, original_section = grade_mcp.build_maps(db_path)
        labellers["original"] = original_section
    store = Store(db_path, **VARIANTS[args.variant])
    res, sizes, pin_fired = grade_both(
        store, exam, gold_to_mine, doc_title, labellers
    )
    print(
        f"\n== variant {args.variant} (pins fired on {pin_fired}/{len(exam)}) =="
    )
    for name, result in res.items():
        print(f"-- labeller: {name} --")
        for s in SETS + ["total"]:
            n = sizes[s] if s != "total" else len(exam)
            print(
                f"  {s:11s} n={n:3d}  top5 {result[s][5]:3d}  "
                f"top15 {result[s][15]:3d}  top30 {result[s][30]:3d}  "
                f"doc15 {result[s]['doc15']:3d}"
            )
    print(f"graded in {time.time() - started:.0f}s total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
