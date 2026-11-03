"""Build the SARA MCP search index from the current corpus JSONL.

Chunks each document's text into paragraph-based chunks and stores
them in SQLite with an FTS5 index. Run from the project root:
    .venv/bin/python src/build_index.py
"""
import argparse
import json
import os
import logging
import re
import sqlite3
import sys
from datetime import date
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("build_index")

CHUNK_TARGET = 1000
CHUNK_OVERLAP = 150
MIN_CHUNK = 80


def chunk_text(text: str) -> list[str]:
    """Split text into ~1000-char chunks at paragraph boundaries."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paras:
        if len(current) + len(para) + 1 <= CHUNK_TARGET:
            current = f"{current}\n\n{para}" if current else para
            continue
        if current:
            chunks.append(current)
            overlap = current[-CHUNK_OVERLAP:]
            current = f"{overlap}\n\n{para}" if len(para) < CHUNK_TARGET else para
            if len(current) >= CHUNK_TARGET:
                chunks.append(current)
                current = ""
        else:
            chunks.append(para)
    if current:
        chunks.append(current)
    merged: list[str] = []
    for chunk in chunks:
        if len(chunk) < MIN_CHUNK and merged:
            merged[-1] = f"{merged[-1]}\n\n{chunk}"
        else:
            merged.append(chunk)
    return merged


def build_figures(conn: sqlite3.Connection, figures_path: Path) -> int:
    conn.execute(
        "CREATE TABLE figures (figure_id TEXT PRIMARY KEY, doc_id TEXT, "
        "title TEXT, section TEXT, figure TEXT, value REAL, unit TEXT, "
        "per TEXT, kind TEXT, program TEXT, effective_date TEXT, "
        "source_url TEXT, sentence TEXT)"
    )
    conn.execute(
        "CREATE VIRTUAL TABLE figure_fts USING fts5("
        "figure_id UNINDEXED, title, section, figure, unit, program)"
    )
    count = 0
    with figures_path.open() as handle:
        for line in handle:
            fig = json.loads(line)
            span = fig.get("source_span") or {}
            conn.execute(
                "INSERT OR REPLACE INTO figures VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    fig["figure_id"],
                    str(fig.get("doc_id", "")),
                    fig.get("title", ""),
                    fig.get("section", ""),
                    fig.get("figure", ""),
                    fig.get("value"),
                    fig.get("unit", ""),
                    fig.get("per"),
                    fig.get("kind", ""),
                    fig.get("program", ""),
                    fig.get("effective_date"),
                    fig.get("source_url", ""),
                    span.get("text", ""),
                ),
            )
            conn.execute(
                "INSERT INTO figure_fts VALUES (?,?,?,?,?,?)",
                (
                    fig["figure_id"],
                    fig.get("title", ""),
                    fig.get("section", ""),
                    fig.get("figure", ""),
                    fig.get("unit", ""),
                    fig.get("program", ""),
                ),
            )
            count += 1
    return count


def build_sections(conn: sqlite3.Connection, paths: list[Path]) -> int:
    conn.execute(
        "CREATE TABLE sections (manual_id TEXT, section TEXT, "
        "chapter TEXT, title TEXT, breadcrumb TEXT, source_url TEXT, "
        "program TEXT, text TEXT, PRIMARY KEY (manual_id, section))"
    )
    count = 0
    for path in paths:
        if not path.exists():
            continue
        with path.open() as handle:
            for line in handle:
                rec = json.loads(line)
                text = "\n\n".join(
                    p.get("text", "") for p in rec.get("passages", [])
                )
                conn.execute(
                    "INSERT OR REPLACE INTO sections VALUES (?,?,?,?,?,?,?,?)",
                    (
                        rec.get("manual_id", ""),
                        rec.get("section", ""),
                        rec.get("chapter", ""),
                        rec.get("title", ""),
                        rec.get("breadcrumb", ""),
                        rec.get("source_url", ""),
                        rec.get("program", ""),
                        text,
                    ),
                )
                count += 1
    return count


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def build_pins(
    conn: sqlite3.Connection,
    v2_path: Path,
    confirmed_path: Path,
    map_path: Path,
) -> tuple[int, int, int]:
    """Port the SARA Lite anchor set (pins) into the index.

    Serving targets come from the confirmed anchor file; matching
    wordings come from the v2 file (variants + triggers), joined
    on cluster_id. Legacy (g0017) doc ids resolve to this corpus
    by URL, with an evidence-quote fallback.
    """
    conn.execute("CREATE TABLE pin_norms (norm TEXT, cluster_id TEXT)")
    conn.execute(
        "CREATE TABLE pin_triggers (cluster_id TEXT, required TEXT, "
        "exclusions TEXT)"
    )
    conn.execute(
        "CREATE TABLE pin_targets (cluster_id TEXT, section TEXT, "
        "doc_id TEXT, manual TEXT, quote TEXT)"
    )
    if not (v2_path.exists() and confirmed_path.exists()):
        return 0, 0, 0
    url_to_doc = {
        r[0]: r[1] for r in conn.execute("SELECT url, doc_id FROM docs")
    }
    legacy_url: dict[int, str] = {}
    if map_path.exists():
        with map_path.open() as handle:
            for line in handle:
                entry = json.loads(line)
                legacy_url[entry.get("doc_id")] = entry.get("url", "")
    v2 = json.loads(v2_path.read_text())
    confirmed = json.loads(confirmed_path.read_text())
    variants: dict[str, list[str]] = {}
    for anchor in v2.get("anchors", []):
        norms = [v.get("norm", "") for v in anchor.get("variants", [])]
        triggers = anchor.get("triggers") or {}
        norms += triggers.get("exact_variants", []) or []
        variants[anchor["cluster_id"]] = [n for n in norms if n]
        conn.execute(
            "INSERT INTO pin_triggers VALUES (?,?,?)",
            (
                anchor["cluster_id"],
                json.dumps(triggers.get("required_terms", []) or []),
                json.dumps(triggers.get("exclusions", []) or []),
            ),
        )
    total = 0
    resolved = 0
    norm_count = 0
    for anchor in confirmed.get("anchors", []):
        cluster_id = anchor["cluster_id"]
        groups: list[tuple[list, str]] = []
        if anchor.get("targets"):
            groups.append((anchor["targets"], anchor.get("evidence_quote", "")))
        for sub in anchor.get("subclusters", []) or []:
            groups.append(
                (sub.get("targets", []), sub.get("evidence_quote", ""))
            )
        for targets, quote in groups:
            for target in targets:
                total += 1
                legacy_doc = target.get("doc_id")
                my_doc = url_to_doc.get(legacy_url.get(legacy_doc, ""))
                if my_doc is None and quote:
                    probe = re.sub(r"[^A-Za-z0-9 ]", "", quote[5:55]).strip()
                    if len(probe) >= 25:
                        row = conn.execute(
                            "SELECT doc_id FROM chunks WHERE text LIKE ? "
                            "LIMIT 1",
                            (f"%{probe}%",),
                        ).fetchone()
                        if row:
                            my_doc = row[0]
                manual = ""
                if my_doc:
                    resolved += 1
                    title_row = conn.execute(
                        "SELECT title FROM docs WHERE doc_id = ?",
                        (my_doc,),
                    ).fetchone()
                    title = title_row[0] if title_row else ""
                    if title.startswith("IHCPPM"):
                        manual = "ihcppm"
                    elif title.startswith("DFR"):
                        manual = "dfr"
                conn.execute(
                    "INSERT INTO pin_targets VALUES (?,?,?,?,?)",
                    (
                        cluster_id,
                        target.get("section") or "",
                        my_doc or "",
                        manual,
                        quote or "",
                    ),
                )
        norms = set(variants.get(cluster_id, []))
        top_question = anchor.get("top_question")
        if top_question:
            norms.add(_norm(top_question))
        for norm in norms:
            conn.execute(
                "INSERT INTO pin_norms VALUES (?,?)", (norm, cluster_id)
            )
            norm_count += 1
    return total, resolved, norm_count


SECTION_REF_RE = re.compile(r"\b(\d{4}\.\d{2}\.\d{2}(?:\.\d{2})?)\b")


def build_refs(conn: sqlite3.Connection) -> int:
    """Cross-reference table between manual sections.

    A reference counts when a section's text names another section
    number that exists in the sections table.
    """
    conn.execute(
        "CREATE TABLE refs (manual_id TEXT, section TEXT, "
        "ref_section TEXT, ref_manual TEXT)"
    )
    known: dict[str, set[str]] = {}
    texts: list[tuple[str, str, str]] = []
    for manual_id, section, text in conn.execute(
        "SELECT manual_id, section, text FROM sections"
    ):
        known.setdefault(section, set()).add(manual_id)
        texts.append((manual_id, section, text))
    count = 0
    seen: set[tuple] = set()
    for manual_id, section, text in texts:
        for ref in set(SECTION_REF_RE.findall(text or "")):
            if ref == section:
                continue
            for ref_manual in known.get(ref, set()):
                key = (manual_id, section, ref, ref_manual)
                if key in seen:
                    continue
                seen.add(key)
                conn.execute(
                    "INSERT INTO refs VALUES (?,?,?,?)", key
                )
                count += 1
    return count


def build_section_spans(
    g0017_path: Path,
    doc_map_path: Path,
    docs_by_id: dict[str, dict],
) -> dict[str, list[tuple[int, int, str]]]:
    """Align the previous generation's per-chunk section labels
    into this corpus: for each old chunk carrying a section, find
    its normalized text inside the matching new doc and record a
    (start, end, section_title) span. Returns spans per new doc,
    sorted and made non-overlapping. Same probe method the aligned
    grader uses, so build and grading see the same sections."""
    old_to_url = {}
    with doc_map_path.open() as handle:
        for line in handle:
            r = json.loads(line)
            old_to_url[str(r["doc_id"])] = r.get("url", "")
    url_to_new = {
        (d.get("url") or ""): did for did, d in docs_by_id.items()
    }
    norm_docs = {did: _norm(d.get("text", "")) for did, d in docs_by_id.items()}
    spans: dict[str, list[tuple[int, int, str]]] = {}
    with g0017_path.open() as handle:
        for line in handle:
            r = json.loads(line)
            title = r.get("section_title") or ""
            if not title or not r.get("section"):
                continue
            new_id = url_to_new.get(old_to_url.get(str(r["doc_id"]), ""))
            if new_id is None:
                continue
            ntext = _norm(r.get("text", ""))
            if len(ntext) < 40:
                continue
            pos = norm_docs[new_id].find(ntext[:240])
            if pos < 0:
                continue
            spans.setdefault(new_id, []).append(
                (pos, pos + len(ntext), title)
            )
    for did, lst in spans.items():
        lst.sort()
        fixed = []
        for i, (a, b, t) in enumerate(lst):
            if i + 1 < len(lst) and lst[i + 1][0] > a:
                b = min(b, lst[i + 1][0])
            if b > a:
                fixed.append((a, b, t))
        spans[did] = fixed
    return spans


def build(
    corpus: Path,
    db_path: Path,
    figures_path: Path | None,
    section_paths: list[Path],
    pins_paths: tuple[Path, Path, Path],
    registrations_path: Path,
    g0017_path: Path | None = None,
) -> int:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE docs (doc_id TEXT PRIMARY KEY, title TEXT, "
            "url TEXT, doc_type TEXT, jurisdiction TEXT, text TEXT)"
        )
        conn.execute(
            "CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, doc_id TEXT, "
            "seq INTEGER, text TEXT)"
        )
        fts_tok = os.environ.get("SARA_FTS_TOKENIZER", "unicode61")
        conn.execute(
            "CREATE VIRTUAL TABLE chunk_fts USING fts5("
            "chunk_id UNINDEXED, doc_id UNINDEXED, title, section_title, text, "
            f"tokenize='{fts_tok}')"
        )
        doc_count = 0
        chunk_count = 0
        with corpus.open() as handle:
            all_docs = [json.loads(line) for line in handle]
        # Structured section records (the manual chapters): docs
        # covered here get chunked BY SECTION below instead of by
        # fixed windows, so a chunk never straddles a section
        # boundary and its section title is exact.
        record_sections: dict[str, list[tuple[str, str]]] = {}
        if section_paths:
            old_to_url = {}
            with pins_paths[2].open() as handle:
                for line in handle:
                    r = json.loads(line)
                    old_to_url[str(r["doc_id"])] = r.get("url", "")
            url_to_new = {
                (d.get("url") or ""): str(d["doc_id"]) for d in all_docs
            }
            for spath in section_paths:
                if not spath.exists():
                    continue
                with spath.open() as handle:
                    for line in handle:
                        rec = json.loads(line)
                        new_id = url_to_new.get(
                            old_to_url.get(str(rec.get("doc_id", "")), "")
                        )
                        if new_id is None:
                            continue
                        text = "\n\n".join(
                            pg.get("text", "")
                            for pg in rec.get("passages", [])
                        )
                        if text.strip():
                            record_sections.setdefault(new_id, []).append(
                                (rec.get("title", ""), text)
                            )
            log.info(
                "record sections cover %s docs", len(record_sections)
            )
        spans_by_doc: dict[str, list[tuple[int, int, str]]] = {}
        if g0017_path is not None and g0017_path.exists():
            docs_by_id = {str(d["doc_id"]): d for d in all_docs}
            spans_by_doc = build_section_spans(
                g0017_path, pins_paths[2], docs_by_id
            )
            log.info(
                "section spans aligned for %s docs", len(spans_by_doc)
            )
        if True:
            for doc in all_docs:
                doc_id = str(doc["doc_id"])
                conn.execute(
                    "INSERT INTO docs VALUES (?,?,?,?,?,?)",
                    (
                        doc_id,
                        doc.get("title", ""),
                        doc.get("url", ""),
                        doc.get("doc_type", ""),
                        doc.get("jurisdiction", ""),
                        doc.get("text", ""),
                    ),
                )
                doc_spans = spans_by_doc.get(doc_id, [])
                norm_doc = _norm(doc.get("text", "")) if doc_spans else ""
                span_starts = [a for a, _, _ in doc_spans]
                recs = record_sections.get(doc_id, [])
                rec_text_len = sum(len(t) for _, t in recs)
                if recs and rec_text_len >= 0.5 * len(doc.get("text", "")):
                    chunk_iter = [
                        (chunk, title)
                        for title, text in recs
                        for chunk in chunk_text(text)
                    ]
                else:
                    chunk_iter = [
                        (chunk, None)
                        for chunk in chunk_text(doc.get("text", ""))
                    ]
                for seq, (chunk, rec_title) in enumerate(chunk_iter):
                    chunk_id = f"{doc_id}:{seq}"
                    conn.execute(
                        "INSERT INTO chunks VALUES (?,?,?,?)",
                        (chunk_id, doc_id, seq, chunk),
                    )
                    section_title = rec_title or ""
                    if not section_title and doc_spans:
                        probe = _norm(chunk)[:240]
                        pos = norm_doc.find(probe) if probe else -1
                        if pos >= 0:
                            import bisect

                            i = bisect.bisect_right(span_starts, pos) - 1
                            if i >= 0 and doc_spans[i][0] <= pos < doc_spans[i][1]:
                                section_title = doc_spans[i][2]
                    fts_text = re.sub(r"(?<=\d),(?=\d)", "", chunk)
                    conn.execute(
                        "INSERT INTO chunk_fts VALUES (?,?,?,?,?)",
                        (
                            chunk_id,
                            doc_id,
                            doc.get("title", ""),
                            section_title,
                            fts_text,
                        ),
                    )
                    chunk_count += 1
                doc_count += 1
        figure_count = 0
        if figures_path is not None and figures_path.exists():
            figure_count = build_figures(conn, figures_path)
            log.info("indexed %s figures", figure_count)
        section_count = build_sections(conn, section_paths)
        log.info("indexed %s sections", section_count)
        pin_total, pin_resolved, pin_norms = build_pins(
            conn, pins_paths[0], pins_paths[1], pins_paths[2]
        )
        log.info(
            "pins: %s targets, %s resolved to this corpus, %s wordings",
            pin_total,
            pin_resolved,
            pin_norms,
        )
        ref_count = build_refs(conn)
        log.info("cross-references: %s", ref_count)
        conn.execute("CREATE TABLE registrations (json TEXT)")
        if registrations_path.exists():
            conn.execute(
                "INSERT INTO registrations VALUES (?)",
                (registrations_path.read_text(),),
            )
        conn.execute(
            "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)"
        )
        meta = {
            "corpus_file": corpus.name,
            "corpus_file_date": "2026-10-28",
            "docs": str(doc_count),
            "chunks": str(chunk_count),
            "figures": str(figure_count),
            "sections": str(section_count),
            "pin_targets": str(pin_total),
            "pin_targets_resolved": str(pin_resolved),
            "refs": str(ref_count),
            "built": date.today().isoformat(),
            "coverage": "Indiana Medicaid, FSSA policy, SNAP/TANF, HCBS waiver",
        }
        conn.executemany(
            "INSERT INTO meta VALUES (?,?)", list(meta.items())
        )
        conn.commit()
        log.info("indexed %s docs, %s chunks", doc_count, chunk_count)
        return 0
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path.home() / "workspace/fssa-qa/g0019_docs.jsonl",
    )
    parser.add_argument(
        "--db", type=Path, default=Path("data/sara.db")
    )
    parser.add_argument(
        "--figures",
        type=Path,
        default=Path("data/figures_registry.jsonl"),
    )
    parser.add_argument(
        "--sections",
        type=Path,
        nargs="*",
        default=[Path("data/records_ihcppm.jsonl"), Path("data/records_dfr.jsonl")],
    )
    parser.add_argument(
        "--anchors-v2", type=Path, default=Path("data/anchors_v2.json")
    )
    parser.add_argument(
        "--anchors-confirmed",
        type=Path,
        default=Path("data/anchors_v2_confirmed.json"),
    )
    parser.add_argument(
        "--doc-map", type=Path, default=Path("data/doc_id_map.jsonl")
    )
    parser.add_argument(
        "--registrations",
        type=Path,
        default=Path("data/registrations_v2.json"),
    )
    parser.add_argument(
        "--g0017-chunks",
        type=Path,
        default=Path("data/chunks_g0017.jsonl"),
    )
    args = parser.parse_args()
    return build(
        args.corpus,
        args.db,
        args.figures,
        args.sections,
        (args.anchors_v2, args.anchors_confirmed, args.doc_map),
        args.registrations,
        args.g0017_chunks,
    )


if __name__ == "__main__":
    sys.exit(main())
