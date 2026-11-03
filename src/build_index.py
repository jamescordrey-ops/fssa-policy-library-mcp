"""Build the SARA MCP search index from the current corpus JSONL.

Chunks each document's text into paragraph-based chunks and stores
them in SQLite with an FTS5 index. Run from the project root:
    .venv/bin/python src/build_index.py
"""
import argparse
import json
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


def build(
    corpus: Path,
    db_path: Path,
    figures_path: Path | None,
    section_paths: list[Path],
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
        conn.execute(
            "CREATE VIRTUAL TABLE chunk_fts USING fts5("
            "chunk_id UNINDEXED, doc_id UNINDEXED, title, text)"
        )
        doc_count = 0
        chunk_count = 0
        with corpus.open() as handle:
            for line in handle:
                doc = json.loads(line)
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
                for seq, chunk in enumerate(chunk_text(doc.get("text", ""))):
                    chunk_id = f"{doc_id}:{seq}"
                    conn.execute(
                        "INSERT INTO chunks VALUES (?,?,?,?)",
                        (chunk_id, doc_id, seq, chunk),
                    )
                    fts_text = re.sub(r"(?<=\d),(?=\d)", "", chunk)
                    conn.execute(
                        "INSERT INTO chunk_fts VALUES (?,?,?,?)",
                        (chunk_id, doc_id, doc.get("title", ""), fts_text),
                    )
                    chunk_count += 1
                doc_count += 1
        figure_count = 0
        if figures_path is not None and figures_path.exists():
            figure_count = build_figures(conn, figures_path)
            log.info("indexed %s figures", figure_count)
        section_count = build_sections(conn, section_paths)
        log.info("indexed %s sections", section_count)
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
    args = parser.parse_args()
    return build(args.corpus, args.db, args.figures, args.sections)


if __name__ == "__main__":
    sys.exit(main())
