"""Retrieval layer for the SARA MCP server.

Reads the SQLite FTS5 index built by build_index.py. All SQL uses
bound parameters; user queries are sanitized before reaching MATCH.
"""
import re
import sqlite3
import threading
from pathlib import Path

SEARCH_SQL = """
SELECT c.chunk_id, c.doc_id, d.title, d.url, c.text,
       bm25(chunk_fts, 0.0, 0.0, 5.0, 1.0) AS score
FROM chunk_fts
JOIN chunks c ON c.chunk_id = chunk_fts.chunk_id
JOIN docs d ON d.doc_id = c.doc_id
WHERE chunk_fts MATCH ?
ORDER BY score LIMIT ?
"""


class Store:
    def __init__(self, db_path: Path):
        # check_same_thread=False: the MCP runtime calls tools from
        # worker threads. Reads only, serialized by the lock.
        self.conn = sqlite3.connect(
            f"file:{db_path}?mode=ro", uri=True, check_same_thread=False
        )
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()

    STOPWORDS = {
        "what", "is", "the", "for", "a", "an", "of", "in", "on", "to",
        "do", "does", "how", "can", "i", "my", "are", "and", "or",
    }

    @classmethod
    def terms_of(cls, query: str) -> list[str]:
        query = re.sub(r"(?<=\d),(?=\d)", "", query)
        tokens = re.findall(r"[A-Za-z0-9$.,]+", query)
        seen: list[str] = []
        for tok in tokens:
            term = tok.strip('"')
            if term and term.lower() not in cls.STOPWORDS and term not in seen:
                seen.append(term)
        return seen[:12]

    @staticmethod
    def quote(term: str) -> str:
        return f'"{term}"'

    def _execute(self, sql: str, params: tuple = ()):
        with self.lock:
            return self.conn.execute(sql, params).fetchall()

    def _doc_freq(self, term: str) -> int:
        rows = self._execute(
            "SELECT count(*) AS n FROM chunk_fts WHERE chunk_fts MATCH ?",
            (self.quote(term),),
        )
        return int(rows[0]["n"]) if rows else 0

    @staticmethod
    def _priority(hit: dict) -> int:
        """Source priority: Indiana manuals first, then state, then federal."""
        title = hit["title"]
        url = hit["url"]
        if "IHCPPM" in title or "DFR Policy Manual" in title:
            return 0
        if "in.gov" in url or "iga.in.gov" in url or "IAC" in title:
            return 1
        if ".gov" in url:
            return 2
        return 3

    def _run(self, expr: str, limit: int) -> list[dict]:
        rows = self._execute(SEARCH_SQL, (expr, limit))
        return [
            {
                "chunk_id": r["chunk_id"],
                "doc_id": r["doc_id"],
                "title": r["title"],
                "url": r["url"],
                "excerpt": r["text"][:600],
            }
            for r in rows
        ]

    def search(self, query: str, limit: int = 8) -> list[dict]:
        terms = self.terms_of(query)
        if not terms:
            return []
        merged: list[dict] = []
        seen: set[str] = set()
        if len(terms) >= 2:
            freq = sorted(
                ((self._doc_freq(t), t) for t in terms if len(t) >= 3),
                key=lambda pair: pair[0],
            )
            rare = [t for df, t in freq if df > 0][:3]
            if len(rare) >= 2:
                and_expr = " AND ".join(self.quote(t) for t in rare)
                block = self._run(and_expr, max(limit * 4, 12))
                block.sort(key=self._priority)
                for hit in block:
                    if hit["chunk_id"] not in seen:
                        seen.add(hit["chunk_id"])
                        merged.append(hit)
        if len(merged) < limit:
            or_expr = " OR ".join(self.quote(t) for t in terms)
            block = self._run(or_expr, max(limit * 4, 12))
            block.sort(key=self._priority)
            for hit in block:
                if hit["chunk_id"] not in seen:
                    seen.add(hit["chunk_id"])
                    merged.append(hit)
                if len(merged) >= limit:
                    break
        return merged[:limit]

    def get_chunk(self, chunk_id: str) -> dict | None:
        rows = self._execute(
            "SELECT c.chunk_id, c.doc_id, c.seq, c.text, d.title, d.url "
            "FROM chunks c JOIN docs d ON d.doc_id = c.doc_id "
            "WHERE c.chunk_id = ?",
            (chunk_id,),
        )
        if not rows:
            return None
        row = rows[0]
        neighbors = self._execute(
            "SELECT seq, text FROM chunks WHERE doc_id = ? "
            "AND seq BETWEEN ? AND ? ORDER BY seq",
            (row["doc_id"], max(0, row["seq"] - 1), row["seq"] + 1),
        )
        return {
            "chunk_id": row["chunk_id"],
            "doc_id": row["doc_id"],
            "title": row["title"],
            "url": row["url"],
            "text": "\n\n".join(n["text"] for n in neighbors),
        }

    def get_doc(self, doc_id: str) -> dict | None:
        rows = self._execute(
            "SELECT doc_id, title, url, text FROM docs WHERE doc_id = ?",
            (doc_id,),
        )
        if not rows:
            return None
        row = rows[0]
        return {
            "doc_id": row["doc_id"],
            "title": row["title"],
            "url": row["url"],
            "text": row["text"],
        }

    def figures(self, query: str, limit: int = 8) -> list[dict]:
        terms = self.terms_of(query)
        if not terms:
            return []
        expr = " OR ".join(self.quote(t) for t in terms)
        try:
            rows = self._execute(
                "SELECT f.figure_id, f.title, f.section, f.figure, "
                "f.value, f.unit, f.per, f.kind, f.program, "
                "f.effective_date, f.source_url, f.sentence "
                "FROM figure_fts JOIN figures f "
                "ON f.figure_id = figure_fts.figure_id "
                "WHERE figure_fts MATCH ? "
                "ORDER BY bm25(figure_fts, 0.0, 3.0, 1.0, 2.0, 1.0, 1.0) "
                "LIMIT ?",
                (expr, limit),
            )
        except Exception:
            return []
        deduped = []
        seen_keys: set[tuple] = set()
        for r in rows:
            key = (r["figure"], r["section"], r["value"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            deduped.append(r)
        return [
            {
                "figure_id": r["figure_id"],
                "figure": r["figure"],
                "value": r["value"],
                "unit": r["unit"],
                "per": r["per"],
                "kind": r["kind"],
                "program": r["program"],
                "title": r["title"],
                "section": r["section"],
                "effective_date": r["effective_date"],
                "source_url": r["source_url"],
                "sentence": (r["sentence"] or "")[:500],
            }
            for r in deduped
        ]

    def get_section(self, raw: str) -> dict:
        """Direct lookup by manual section number, e.g. 2615.10.05.

        Structured records first (IHCPPM and DFR manuals); falls back
        to a literal text search over chunks, labeled as such.
        """
        found = re.search(r"\d+(?:\.\d+)*", raw or "")
        if not found:
            return {"error": "no section number found in the request"}
        number = found.group(0)
        try:
            rows = self._execute(
                "SELECT manual_id, section, chapter, title, breadcrumb, "
                "source_url, program, text FROM sections "
                "WHERE section = ?",
                (number,),
            )
        except Exception:
            rows = []
        if rows:
            return {
                "match_type": "structured record",
                "results": [
                    {
                        "manual": r["manual_id"],
                        "section": r["section"],
                        "title": r["title"],
                        "breadcrumb": r["breadcrumb"],
                        "program": r["program"],
                        "source_url": r["source_url"],
                        "text": r["text"],
                    }
                    for r in rows
                ],
            }
        children = self._execute(
            "SELECT manual_id, section, title FROM sections "
            "WHERE section LIKE ? ORDER BY section LIMIT 25",
            (f"{number}.%",),
        )
        if children:
            return {
                "match_type": "chapter listing",
                "note": (
                    f"no exact section {number}; "
                    "sections under it in the structured records:"
                ),
                "results": [
                    {
                        "manual": r["manual_id"],
                        "section": r["section"],
                        "title": r["title"],
                    }
                    for r in children
                ],
            }
        hits = self._execute(
            "SELECT c.chunk_id, c.doc_id, c.text, d.title, d.url "
            "FROM chunks c JOIN docs d ON d.doc_id = c.doc_id "
            "WHERE c.text LIKE ? LIMIT 6",
            (f"%{number}%",),
        )
        return {
            "match_type": "text match",
            "note": (
                f"no structured record for {number}; "
                "passages that mention the number:"
            ),
            "results": [
                {
                    "chunk_id": r["chunk_id"],
                    "doc_id": r["doc_id"],
                    "title": r["title"],
                    "url": r["url"],
                    "excerpt": r["text"][:600],
                }
                for r in hits
            ],
        }

    def meta(self) -> dict:
        return {
            r["key"]: r["value"]
            for r in self._execute("SELECT key, value FROM meta")
        }
