"""Retrieval layer for the SARA MCP server.

Reads the SQLite FTS5 index built by build_index.py. All SQL uses
bound parameters; user queries are sanitized before reaching MATCH.
"""
import json
import re
import sqlite3
import threading
from pathlib import Path

try:
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    _DENSE_LIBS = True
except Exception:
    _DENSE_LIBS = False


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()

SEARCH_SQL = """
SELECT c.chunk_id, c.doc_id, d.title, d.url, c.text,
       bm25(chunk_fts, 0.0, 0.0, 1.0, 5.0, 1.0) AS score
FROM chunk_fts
JOIN chunks c ON c.chunk_id = chunk_fts.chunk_id
JOIN docs d ON d.doc_id = c.doc_id
WHERE chunk_fts MATCH ?
ORDER BY score LIMIT ?
"""


EXTRA_STOP = {
    "de", "la", "el", "los", "las", "un", "una", "unos", "unas", "en",
    "y", "o", "que", "para", "con", "por", "es", "son", "del", "al",
    "su", "sus", "como", "mas", "mi", "mis", "tu", "se", "lo", "le",
    "les", "este", "esta", "esto", "cuando", "cual", "cuales", "quien",
    "donde", "puedo", "tiene", "tienen", "am", "im",
}


class Store:
    def __init__(
        self,
        db_path: Path,
        use_pins: bool = True,
        use_expand: bool = True,
        use_title: bool = True,
        use_dense: bool = True,
    ):
        self.db_dir = Path(db_path).parent
        self.use_pins = use_pins
        self.use_expand = use_expand
        self.use_title = use_title
        self.use_dense = use_dense
        # check_same_thread=False: the MCP runtime calls tools from
        # worker threads. Reads only, serialized by the lock.
        self.conn = sqlite3.connect(
            f"file:{db_path}?mode=ro", uri=True, check_same_thread=False
        )
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        self.stopwords = set(self.STOPWORDS)
        self.registrations: dict = {}
        self.pin_norms: list[tuple[str, str, frozenset]] = []
        self.pin_targets: dict[str, list[dict]] = {}
        self.section_titles: list[tuple[str, str, str, frozenset]] = []
        try:
            for r in self._execute(
                "SELECT manual_id, section, title FROM sections"
            ):
                toks = frozenset(
                    t.rstrip("s") if len(t) > 3 else t
                    for t in re.findall(r"[a-z0-9]+", r["title"].lower())
                )
                self.section_titles.append(
                    (r["manual_id"], r["section"], r["title"], toks)
                )
        except Exception:
            pass
        try:
            rows = self._execute("SELECT json FROM registrations")
            if rows:
                self.registrations = json.loads(rows[0]["json"])
            self.stopwords |= set(self.registrations.get("server_stop", []))
            for r in self._execute(
                "SELECT norm, cluster_id FROM pin_norms ORDER BY rowid"
            ):
                self.pin_norms.append(
                    (r["norm"], r["cluster_id"], frozenset(r["norm"].split()))
                )
            for r in self._execute(
                "SELECT cluster_id, section, doc_id, manual, quote "
                "FROM pin_targets"
            ):
                self.pin_targets.setdefault(r["cluster_id"], []).append(
                    dict(r)
                )
            self.pin_triggers: dict[str, tuple[list, list]] = {}
            for r in self._execute(
                "SELECT cluster_id, required, exclusions FROM pin_triggers"
            ):
                self.pin_triggers[r["cluster_id"]] = (
                    json.loads(r["required"]),
                    json.loads(r["exclusions"]),
                )
        except Exception:
            # Older indexes without the ported tables still serve.
            pass
        self.chunk_emb = None
        self.pin_emb = None
        self.chunk_ids: list[str] = []
        self._ort = None
        self._tokenizer = None
        if self.use_dense:
            self._load_dense(db_path.parent)

    def _load_dense(self, data_dir: Path) -> None:
        """Load the dense arm if its files and libraries are present.

        embeddings.npy rows align with chunks ordered by chunk_id
        (the export order); pin_embeddings.npy rows align with
        pin_norms in rowid order. The encoder is the fine-tuned
        biencoder exported to ONNX for light CPU serving.
        """
        if not _DENSE_LIBS:
            return
        emb_path = data_dir / "embeddings.npy"
        model_path = data_dir / "encoder" / "model.onnx"
        tok_path = data_dir / "encoder" / "tokenizer.json"
        if not (emb_path.exists() and model_path.exists() and tok_path.exists()):
            return
        try:
            emb = np.load(emb_path)
            rows = self._execute(
                "SELECT chunk_id FROM chunks ORDER BY chunk_id"
            )
            ids = [r["chunk_id"] for r in rows]
            if len(ids) != emb.shape[0]:
                return
            self.chunk_emb = emb
            self.chunk_ids = ids
            pin_path = data_dir / "pin_embeddings.npy"
            if pin_path.exists():
                pin_emb = np.load(pin_path)
                if pin_emb.shape[0] == len(self.pin_norms):
                    self.pin_emb = pin_emb
            self._tokenizer = Tokenizer.from_file(str(tok_path))
            self._tokenizer.enable_padding()
            self._tokenizer.enable_truncation(max_length=512)
            self._ort = ort.InferenceSession(
                str(model_path), providers=["CPUExecutionProvider"]
            )
        except Exception:
            self.chunk_emb = None
            self.pin_emb = None
            self._ort = None
            self._tokenizer = None

    def _encode_query(self, text: str):
        if self._ort is None or self._tokenizer is None:
            return None
        enc = self._tokenizer.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        types = np.array([enc.type_ids], dtype=np.int64)
        hidden = self._ort.run(
            None,
            {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": types,
            },
        )[0]
        # The biencoder pools with the CLS token (its 1_Pooling
        # config), matching how the corpus embeddings were built.
        vec = hidden[0, 0]
        return vec / np.linalg.norm(vec)

    def _dense_ids(self, qvec, n: int = 100) -> list[str]:
        sims = self.chunk_emb @ qvec
        idx = np.argpartition(-sims, n)[:n]
        idx = idx[np.argsort(-sims[idx])]
        return [self.chunk_ids[i] for i in idx]

    def _hits_for_ids(self, chunk_ids: list[str]) -> dict[str, dict]:
        if not chunk_ids:
            return {}
        marks = ",".join("?" for _ in chunk_ids)
        rows = self._execute(
            "SELECT c.chunk_id, c.doc_id, d.title, d.url, c.text "
            "FROM chunks c JOIN docs d ON d.doc_id = c.doc_id "
            f"WHERE c.chunk_id IN ({marks})",
            tuple(chunk_ids),
        )
        return {
            r["chunk_id"]: {
                "chunk_id": r["chunk_id"],
                "doc_id": r["doc_id"],
                "title": r["title"],
                "url": r["url"],
                "excerpt": r["text"][:600],
            }
            for r in rows
        }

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

    def _terms(self, query: str) -> list[str]:
        query = re.sub(r"(?<=\d),(?=\d)", "", query)
        tokens = re.findall(r"[A-Za-z0-9$.,]+", query)
        seen: list[str] = []
        for tok in tokens:
            term = tok.strip('"')
            if term and term.lower() not in self.stopwords and term not in seen:
                seen.append(term)
        return seen[:20]

    def expand(self, query: str) -> str:
        """Apply the ported SARA registrations to a question.

        Semantics are the assets' own: concept alias groups and
        growth terms fire on substrings of the lowercased question;
        the synonym table fires on standalone tokens only.
        """
        reg = self.registrations
        if not reg:
            return query
        low = query.lower()
        extra: list[str] = []
        for group in reg.get("concept_alias_groups", []):
            terms = group.get("terms", [])
            if any(t in low for t in terms):
                extra.extend(terms)
        # growth_terms is the documented key->expansion layer. The
        # additions/asset layers in the file are bare term lists
        # with no matching semantics recorded, so they are not
        # applied (appending them to every query would dilute).
        for key, adds in (reg.get("growth_terms") or {}).items():
            if key in low:
                extra.extend(adds)
        tokens = set(re.findall(r"[a-z0-9]{2,}", low))
        stop = set(reg.get("server_stop", []))
        for key, adds in (reg.get("server_synonyms") or {}).items():
            if key in tokens and key not in stop:
                extra.extend(adds)
        if not extra:
            return query
        return query + " " + " ".join(extra)

    def _keyterm_fires(self, query: str) -> list[str]:
        """Champion keyterm route: a cluster fires when every required
        term is present in the stopword-stripped question (two-word
        terms must appear as a consecutive pair) and no exclusion is
        present. Mirrors run_stack_v2.anchor_fires."""
        triggers = getattr(self, "pin_triggers", {})
        if not triggers:
            return []
        stop = set(self.registrations.get("server_stop", [])) | EXTRA_STOP
        seq = [t for t in norm_text(query).split() if t not in stop]
        tok_set = set(seq)

        def present(term: str) -> bool:
            if " " not in term:
                return term in tok_set
            a, b = term.split(" ", 1)
            return any(x == a and y == b for x, y in zip(seq, seq[1:]))

        fired = []
        for cid, (required, exclusions) in triggers.items():
            if not required:
                continue
            if all(present(t) for t in required) and not any(
                present(x) for x in exclusions
            ):
                fired.append(cid)
        return fired

    def pins(self, query: str, cap: int = 8, qvec=None) -> list[dict]:
        """Match a question against the ported anchor set.

        Exact normalized-wording match first, then token overlap
        (Jaccard >= 0.6) against the saved wordings, then (with the
        dense arm) meaning match against the embedded wordings.
        Returns the anchors' target sections and documents,
        resolved against this corpus.
        """
        if not self.pin_norms:
            return []
        normed = norm_text(query)
        qtokens = frozenset(normed.split())
        fired: list[tuple[float, str]] = []
        exact = {cid for n, cid, _ in self.pin_norms if n == normed}
        for cid in exact:
            fired.append((1.0, cid))
        for cid in self._keyterm_fires(query):
            if cid not in exact:
                fired.append((0.9, cid))
        fired = fired[:3]
        if not fired:
            best: dict[str, float] = {}
            for _n, cid, toks in self.pin_norms:
                if not toks:
                    continue
                sim = len(qtokens & toks) / len(qtokens | toks)
                if sim >= 0.6 and sim > best.get(cid, 0.0):
                    best[cid] = sim
            fired = sorted(
                ((s, c) for c, s in best.items()), reverse=True
            )[:2]
        if not fired and qvec is not None and self.pin_emb is not None:
            sims = self.pin_emb @ qvec
            best_sem: dict[str, float] = {}
            for i, (_n, cid, _t) in enumerate(self.pin_norms):
                s = float(sims[i])
                if s > best_sem.get(cid, 0.0):
                    best_sem[cid] = s
            fired = sorted(
                ((s, c) for c, s in best_sem.items() if s >= 0.80),
                reverse=True,
            )[:2]
        out: list[dict] = []
        seen: set[tuple] = set()
        for _score, cid in fired:
            for target in self.pin_targets.get(cid, []):
                key = (target["section"], target["doc_id"])
                if key in seen:
                    continue
                seen.add(key)
                if target["section"]:
                    if target["manual"]:
                        rows = self._execute(
                            "SELECT manual_id, section, title, source_url, "
                            "text FROM sections WHERE section = ? "
                            "AND manual_id = ?",
                            (target["section"], target["manual"]),
                        )
                    else:
                        rows = self._execute(
                            "SELECT manual_id, section, title, source_url, "
                            "text FROM sections WHERE section = ?",
                            (target["section"],),
                        )
                    for r in rows:
                        out.append(
                            {
                                "pinned": True,
                                "kind": "section",
                                "why": "saved question pattern (SARA anchors)",
                                "section": r["section"],
                                "manual": r["manual_id"],
                                "title": r["title"],
                                "source_url": r["source_url"],
                                "text": r["text"][:1200],
                            }
                        )
                elif target["doc_id"]:
                    rows = self._execute(
                        "SELECT doc_id, title, url FROM docs "
                        "WHERE doc_id = ?",
                        (target["doc_id"],),
                    )
                    if rows:
                        r = rows[0]
                        out.append(
                            {
                                "pinned": True,
                                "kind": "document",
                                "doc_id": r["doc_id"],
                                "title": r["title"],
                                "url": r["url"],
                                "excerpt": (target["quote"] or "")[:600],
                            }
                        )
                if len(out) >= cap:
                    return out
        return out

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

    def title_sections(self, query: str, cap: int = 3) -> list[dict]:
        """Sections whose title matches the question's key terms.

        A question like "what is the resource limit" names the
        section ("RESOURCE LIMITS") even when no anchor covers it.
        """
        if not self.section_titles:
            return []
        qtoks = frozenset(
            t.rstrip("s") if len(t) > 3 else t
            for t in (x.lower().strip("$.,") for x in self._terms(query))
        )
        if len(qtoks) < 2:
            return []
        out: list[dict] = []
        for manual_id, section, title, toks in self.section_titles:
            if not toks:
                continue
            sim = len(qtoks & toks) / len(qtoks | toks)
            if toks <= qtoks or sim >= 0.75:
                rows = self._execute(
                    "SELECT source_url, text FROM sections "
                    "WHERE section = ? AND manual_id = ?",
                    (section, manual_id),
                )
                if rows:
                    out.append(
                        {
                            "pinned": True,
                            "kind": "section",
                            "why": "section title matches the question",
                            "section": section,
                            "manual": manual_id,
                            "title": title,
                            "source_url": rows[0]["source_url"],
                            "text": rows[0]["text"][:1200],
                        }
                    )
            if len(out) >= cap:
                break
        return out

    def search(self, query: str, limit: int = 8, pre_expand: bool = False) -> dict:
        expansion_info = None
        if pre_expand:
            from expansion import expand as _pexpand
            _eq, _added = _pexpand(query)
            if _added:
                expansion_info = {"added_terms": _added, "expanded_query": _eq}
                query = _eq
        qvec = self._encode_query(query) if self.chunk_emb is not None else None
        pinned = self.pins(query, qvec=qvec) if self.use_pins else []
        if self.use_title:
            have = {(p.get("section"), p.get("manual")) for p in pinned}
            for entry in self.title_sections(query):
                if (entry["section"], entry["manual"]) not in have:
                    pinned.append(entry)
        terms = self._terms(self.expand(query) if self.use_expand else query)
        if not terms:
            return {"pins": pinned, "results": []}
        # Keyword arm: one BM25-ranked list, depth 100 when the
        # dense arm will fuse with it. This is the champion arm-b
        # construction; an earlier build re-sorted this list by
        # source tier, which destroyed the BM25 ranking and cost
        # most of the fusion's power.
        or_expr = " OR ".join(self.quote(t) for t in terms)
        depth = 100
        merged = self._run(or_expr, depth)
        if qvec is None:
            # Per-doc diversity cap: at most 3 chunks from one doc
            # in the returned list, so a single long doc (the DDRS
            # Provider Module is the known case) cannot crowd out
            # every other doc in the top ranks.
            seen: dict[str, int] = {}
            capped = []
            for h in merged:
                d = h["doc_id"]
                if seen.get(d, 0) >= 3:
                    continue
                seen[d] = seen.get(d, 0) + 1
                capped.append(h)
                if len(capped) >= limit:
                    break
            out = {"pins": pinned, "results": capped}
            if expansion_info: out["expansion"] = expansion_info
            figs = self.figures_for_search(out)
            if figs: out["figures"] = figs
            return out
        # Dense arm: RRF-fuse the keyword list with the meaning
        # list, the pins+fusion shape from SARA Lite.
        dense_ids = self._dense_ids(qvec, 100)
        by_id = {h["chunk_id"]: h for h in merged}
        missing = [c for c in dense_ids if c not in by_id]
        by_id.update(self._hits_for_ids(missing))
        score: dict[str, float] = {}
        best_rank: dict[str, int] = {}
        for rank, hit in enumerate(merged[:100], 1):
            cid = hit["chunk_id"]
            score[cid] = score.get(cid, 0.0) + 1.0 / (60 + rank)
            best_rank[cid] = min(best_rank.get(cid, 10**9), rank)
        for rank, cid in enumerate(dense_ids, 1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (60 + rank)
            best_rank[cid] = min(best_rank.get(cid, 10**9), rank)
        ordered = sorted(
            score.keys(), key=lambda c: (-score[c], best_rank[c], c)
        )
        results = [by_id[c] for c in ordered[:limit] if c in by_id]
        out = {"pins": pinned, "results": results}
        if expansion_info: out["expansion"] = expansion_info
        figs = self.figures_for_search(out)
        if figs: out["figures"] = figs
        return out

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

    def chapters(self) -> list[dict]:
        rows = self._execute(
            "SELECT manual_id, chapter, COUNT(*) AS n FROM sections "
            "GROUP BY manual_id, chapter ORDER BY manual_id, chapter"
        )
        return [
            {"manual": r["manual_id"], "chapter": r["chapter"], "sections": r["n"]}
            for r in rows
        ]

    def sections_in_chapter(
        self, chapter: str, manual: str | None = None
    ) -> list[dict]:
        if manual:
            rows = self._execute(
                "SELECT manual_id, section, title FROM sections "
                "WHERE chapter = ? AND manual_id = ? ORDER BY section",
                (chapter, manual),
            )
        else:
            rows = self._execute(
                "SELECT manual_id, section, title FROM sections "
                "WHERE chapter = ? ORDER BY manual_id, section",
                (chapter,),
            )
        return [
            {"manual": r["manual_id"], "section": r["section"], "title": r["title"]}
            for r in rows
        ]

    LIMIT_TITLE_PATTERNS = (
        "RESOURCE LIMIT",
        "POST-ELIGIBILITY",
        "HOME EQUITY",
        "PENALTY PERIOD",
        "INCOME STANDARD",
        "SPOUSE",
        "SPOUSAL",
        "PERSONAL NEEDS",
        "BURIAL",
        "ABLE ACCOUNT",
    )

    def _doc_sections(self) -> dict:
        """doc_id -> set of section numbers, from the section records."""
        if getattr(self, "_doc_sec", None) is None:
            import json as _json
            mapping: dict[str, set] = {}
            data_dir = self.db_dir
            for f in sorted(data_dir.glob("records_*.jsonl")):
                for line in f.read_text().splitlines():
                    if not line.strip():
                        continue
                    r = _json.loads(line)
                    if r.get("doc_id") and r.get("section"):
                        mapping.setdefault(str(r["doc_id"]), set()).add(r["section"])
            self._doc_sec = mapping
        return self._doc_sec

    def figures_for_search(self, out: dict) -> list[dict]:
        """Registered figures tied to the sections in a search result."""
        # Relevance rule: only figures from the sections the pins
        # fired on, or the same chapter area (section prefix). Whole
        # chapter documents contain hundreds of sections, so taking
        # figures from every section of a result document drowns the
        # governing numbers in unrelated ones.
        secs: set[str] = set()
        prefixes: set[str] = set()
        for pin in out.get("pins", []):
            sec = pin.get("section")
            if sec:
                secs.add(sec)
                prefixes.add(sec.split(".")[0])
        if not secs:
            return []
        clauses, params = [], []
        if secs:
            clauses.append("section IN (%s)" % ",".join("?" for _ in secs))
            params += sorted(secs)
        for px in sorted(prefixes):
            clauses.append("section LIKE ?")
            params.append(px + ".%")
        rows = self._execute(
            "SELECT figure, title, section, program, effective_date "
            "FROM figures WHERE unit = 'USD' AND (" + " OR ".join(clauses) + ") "
            "ORDER BY effective_date DESC, value ASC",
            tuple(params),
        )
        seen, figs = set(), []
        for r in rows:
            key = (r["figure"], r["section"])
            if key in seen:
                continue
            seen.add(key)
            figs.append({
                "figure": r["figure"],
                "title": r["title"],
                "section": r["section"],
                "program": r["program"],
                "effective_date": r["effective_date"],
            })
            if len(figs) >= 8:
                break
        return figs

    def verify_figures(self, text: str) -> dict:
        """Check every dollar amount in a draft against the book's
        registered figures. Anything not found is flagged."""
        import re as _re
        found, missing, seen = [], [], set()
        if getattr(self, "_fig_by_value", None) is None:
            by_value: dict[float, list] = {}
            for r in self._execute(
                "SELECT figure, value, title, section, effective_date "
                "FROM figures WHERE unit = 'USD'"
            ):
                if isinstance(r["value"], (int, float)):
                    by_value.setdefault(float(r["value"]), []).append(
                        {"figure": r["figure"], "title": r["title"],
                         "section": r["section"],
                         "effective_date": r["effective_date"]})
            self._fig_by_value = by_value
        by_value = self._fig_by_value
        for raw in _re.findall(r"\$\s?[\d][\d,]*(?:\.\d{2})?", text or ""):
            val = float(raw.replace("$", "").replace(",", "").strip())
            if val in seen:
                continue
            seen.add(val)
            rows = by_value.get(val, [])
            if rows:
                found.append({"amount": raw.strip(), "value": val,
                              "matches": rows[:3],
                              "more_matches": max(0, len(rows) - 3)})
            else:
                missing.append({"amount": raw.strip(), "value": val})
        return {
            "checked": len(seen),
            "found_in_book": found,
            "not_found": missing,
            "note": ("Amounts under not_found appear nowhere in the "
                     "book's registered figures: do not state them as "
                     "program figures. A found amount is verified ONLY "
                     "if one of its matches is the right program and a "
                     "current effective date; the same number often "
                     "exists for other programs or older years."),
        }

    def limits(self, cap: int = 48, per_group: int = 8) -> list[dict]:
        """Headline dollar limits from the figures registry.

        Grouped by the limit-bearing section titles, newest
        effective date first and smallest value first inside a
        group, so the standard individual amounts surface ahead of
        the large spousal-protection maximums. Every value carries
        its section, effective date, source link, and the sentence
        it came from, which names who the amount applies to.
        """
        picked: list[dict] = []
        seen: set[tuple] = set()
        for pattern in self.LIMIT_TITLE_PATTERNS:
            rows = self._execute(
                "SELECT figure, value, unit, per, program, title, "
                "section, effective_date, source_url, sentence "
                "FROM figures WHERE title LIKE ? "
                "ORDER BY (program = 'medicaid') DESC, "
                "effective_date DESC, value ASC",
                (f"%{pattern}%",),
            )
            # One row per source sentence, keeping the amount the
            # sentence names first: registry sentences pack prior
            # years in parentheses after the current figure, and
            # each of those echoes got its own row.
            by_sentence: dict[tuple, sqlite3.Row] = {}
            for r in rows:
                skey = (r["title"], r["section"], r["sentence"])
                current = by_sentence.get(skey)
                if current is None:
                    by_sentence[skey] = r
                    continue
                pos_new = (r["sentence"] or "").find(r["figure"] or "")
                pos_cur = (current["sentence"] or "").find(
                    current["figure"] or ""
                )
                if pos_new != -1 and (pos_cur == -1 or pos_new < pos_cur):
                    by_sentence[skey] = r
            group = 0
            for r in by_sentence.values():
                key = (r["title"], r["section"], r["figure"], r["value"])
                if key in seen:
                    continue
                seen.add(key)
                picked.append(
                    {
                        "figure": r["figure"],
                        "value": r["value"],
                        "unit": r["unit"],
                        "per": r["per"],
                        "program": r["program"],
                        "title": r["title"],
                        "section": r["section"],
                        "effective_date": r["effective_date"],
                        "source_url": r["source_url"],
                        "sentence": (r["sentence"] or "")[:400],
                    }
                )
                group += 1
                if group >= per_group or len(picked) >= cap:
                    break
            if len(picked) >= cap:
                break
        return picked

    def related(self, section: str, cap: int = 40) -> dict:
        manuals = self._execute(
            "SELECT manual_id, title FROM sections WHERE section = ?",
            (section,),
        )
        if not manuals:
            return {"found": False, "section": section}
        out: dict = {"found": True, "section": section, "manuals": {}}
        for m in manuals:
            manual_id = m["manual_id"]
            outgoing = self._execute(
                "SELECT r.ref_section, r.ref_manual, s.title "
                "FROM refs r LEFT JOIN sections s "
                "ON s.section = r.ref_section AND s.manual_id = r.ref_manual "
                "WHERE r.section = ? AND r.manual_id = ? "
                "ORDER BY r.ref_section LIMIT ?",
                (section, manual_id, cap),
            )
            incoming = self._execute(
                "SELECT r.section AS from_section, r.manual_id AS from_manual, "
                "s.title FROM refs r LEFT JOIN sections s "
                "ON s.section = r.section AND s.manual_id = r.manual_id "
                "WHERE r.ref_section = ? AND r.ref_manual = ? "
                "ORDER BY r.section LIMIT ?",
                (section, manual_id, cap),
            )
            out["manuals"][manual_id] = {
                "title": m["title"],
                "references": [
                    {
                        "section": r["ref_section"],
                        "manual": r["ref_manual"],
                        "title": r["title"],
                    }
                    for r in outgoing
                ],
                "referenced_by": [
                    {
                        "section": r["from_section"],
                        "manual": r["from_manual"],
                        "title": r["title"],
                    }
                    for r in incoming
                ],
            }
        return out

    def _figure_rows(self, expr: str, limit: int):
        return self._execute(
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

    def figures(self, query: str, limit: int = 8) -> list[dict]:
        terms = self._terms(query)
        if not terms:
            return []
        # Prefix terms: the registry's titles use plurals ("RESOURCE
        # LIMITS") that exact FTS tokens would miss.
        pterms = [f"{self.quote(t)}*" for t in terms]
        try:
            rows = []
            if len(terms) >= 2:
                and_expr = " AND ".join(pterms)
                rows = self._figure_rows(and_expr, limit * 4)
            if len(rows) < limit:
                or_expr = " OR ".join(pterms)
                seen_ids = {r["figure_id"] for r in rows}
                for r in self._figure_rows(or_expr, limit * 4):
                    if r["figure_id"] not in seen_ids:
                        rows.append(r)
        except Exception:
            return []
        tier = {"medicaid": 0, "federal": 1, "snap_tanf": 2}
        qtokens = {t.lower().strip("$.,") for t in terms}

        def figure_key(item: tuple[int, sqlite3.Row]) -> tuple[int, int, int]:
            idx, r = item
            title_tokens = set(re.findall(r"[a-z0-9]+", r["title"].lower()))
            boost = 0 if qtokens & title_tokens and len(qtokens & title_tokens) >= min(2, len(qtokens)) else 1
            return (tier.get(r["program"], 3), boost, idx)

        rows = [r for _i, r in sorted(enumerate(rows), key=figure_key)]
        deduped = []
        seen_keys: set[tuple] = set()
        per_section: dict[str, int] = {}
        for r in rows:
            key = (r["figure"], r["section"], r["value"])
            if key in seen_keys:
                continue
            if per_section.get(r["section"], 0) >= 2:
                continue
            seen_keys.add(key)
            per_section[r["section"]] = per_section.get(r["section"], 0) + 1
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
            for r in deduped[:limit]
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
