"""Retrieval layer for the SARA MCP server.

Reads the SQLite FTS5 index built by build_index.py. All SQL uses
bound parameters; user queries are sanitized before reaching MATCH.
"""
import json
import re
import sqlite3
import threading
from datetime import date
from pathlib import Path

from phase3_rank import Phase3Mixin
from section_rank import content_stems, query_program
from doc_labels import (
    base_url,
    classify_doc,
    classify_section,
    dfr_dup_by_url,
    ihcppm_section_set,
)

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


class Store(Phase3Mixin):
    def __init__(
        self,
        db_path: Path,
        use_pins: bool = True,
        use_expand: bool = True,
        use_title: bool = True,
        use_dense: bool = True,
        use_sections: bool = True,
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
        # PHASE3 pin hygiene: per-cluster trigger policy (keep / constrain /
        # kill) written by phase3_build.py, and the saved-wording vocabulary
        # a constrained trigger must overlap.
        self.pin_policy: dict[str, tuple[str, int]] = {}
        self.cluster_vocab: dict[str, list[frozenset]] = {}
        try:
            for r in self._execute(
                "SELECT cluster_id, policy, min_overlap FROM pin_trigger_policy"
            ):
                self.pin_policy[r["cluster_id"]] = (r["policy"], int(r["min_overlap"] or 0))
        except Exception:
            pass
        for _n, _cid, _toks in self.pin_norms:
            self.cluster_vocab.setdefault(_cid, []).append(
                frozenset(content_stems(_n))
            )
        self._load_labels()
        self._p3_init(use_sections)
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
        qstems = frozenset(content_stems(query))
        for cid, (required, exclusions) in triggers.items():
            if not required:
                continue
            pol = self.pin_policy.get(cid)
            if pol:
                if pol[0] == "kill":
                    continue
                if pol[0] == "constrain" and not any(
                    len(qstems & v) >= pol[1]
                    for v in self.cluster_vocab.get(cid, [])
                ):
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
        # PHASE3: a one-word question (after stop words) may only fire a
        # trigger whose word is unambiguous (policy 'keep'); the fuzzy and
        # semantic routes need real wording to compare.
        n_content = len(set(content_stems(query)))
        fired: list[tuple[float, str]] = []
        exact = {cid for n, cid, _ in self.pin_norms if n == normed}
        for cid in exact:
            fired.append((1.0, cid))
        keyterm_cids: set[str] = set()
        for cid in self._keyterm_fires(query):
            if cid not in exact:
                if n_content < 2 and not (
                    self.pin_policy.get(cid, ("", 0))[0] == "keep"
                ):
                    continue
                fired.append((0.9, cid))
                keyterm_cids.add(cid)
        fired = fired[:3]
        if not fired and n_content >= 2:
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
        if not fired and qvec is not None and self.pin_emb is not None and n_content >= 2:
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
        # PHASE3 support gate: a section target reached only through a loose
        # keyterm trigger (two words or fewer) must also be a plausible answer
        # to this question by the section arm; exact and near-paraphrase
        # matches of a saved question are not gated.
        support = None
        out: list[dict] = []
        seen: set[tuple] = set()
        for _score, cid in fired:
            loose = cid in keyterm_cids and sum(
                len(x.split()) for x in self.pin_triggers.get(cid, ([], []))[0]
            ) <= 2
            for target in self.pin_targets.get(cid, []):
                key = (target["section"], target["doc_id"])
                if key in seen:
                    continue
                seen.add(key)
                resolved = False
                if target["section"]:
                    if loose and self.sec_rank is not None and target["manual"]:
                        if support is None:
                            support = self.section_support(query)
                        if (target["manual"], target["section"]) not in support:
                            continue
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
                        resolved = True
                        out.append(
                            {
                                "pinned": True,
                                "kind": "section",
                                "why": "saved question pattern (library anchors)",
                                "section": r["section"],
                                "manual": r["manual_id"],
                                "title": r["title"],
                                "source_url": r["source_url"],
                                "text": r["text"][:1200],
                            }
                        )
                if not resolved and target["doc_id"]:
                    # PHASE3: a target whose section id is not a manual
                    # section (DDRS module "6.9", "s043", "appB") used to
                    # vanish; it resolves to its document instead.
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
        # PHASE3: match on content stems (stop words dropped) and never on a
        # title that is a single content word ("INCOME", "CHANGES",
        # "RESOURCES"): such a title pins every question that merely
        # mentions the word.
        qtoks = frozenset(content_stems(" ".join(self._terms(query))))
        if len(qtoks) < 2:
            return []
        out: list[dict] = []
        for manual_id, section, title, _toks in self.section_titles:
            toks = frozenset(content_stems(title))
            if len(toks) < 2:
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

    # ---- PHASE1 source-authority labels -------------------------------

    def _load_labels(self) -> None:
        """Load per-doc and per-section labels into memory.

        Uses the docs.authority/source_type/status/archive_status columns
        when the DB has them (built by build_index.py or retrofit_schema.py);
        on an older DB without them the same mapping is computed from the
        docs rows, so labels are always available.
        """
        self.doc_labels: dict[str, dict] = {}
        self.section_program: dict[tuple[str, str], str] = {}
        self.ihcppm_sections: frozenset[str] = frozenset()
        section_rows = []
        try:
            for r in self._execute(
                "SELECT manual_id, section, title, source_url, program "
                "FROM sections"
            ):
                self.section_program[(r["manual_id"], r["section"])] = (
                    r["program"] or ""
                )
                section_rows.append(
                    (r["manual_id"], r["section"], r["title"], r["source_url"])
                )
        except Exception:
            pass
        # TASK C: the DFR frozen-duplicate rule needs IHCPPM's section numbers.
        self.ihcppm_sections = ihcppm_section_set(
            (m, s, t) for m, s, t, _ in section_rows
        )
        try:
            cols = {r["name"] for r in self._execute("PRAGMA table_info(docs)")}
            if {"authority", "source_type", "status", "archive_status"} <= cols:
                for r in self._execute(
                    "SELECT doc_id, authority, source_type, status, "
                    "archive_status FROM docs"
                ):
                    self.doc_labels[str(r["doc_id"])] = {
                        "authority": r["authority"],
                        "source_type": r["source_type"],
                        "status": r["status"],
                        "archive_status": r["archive_status"],
                    }
            else:
                dups = dfr_dup_by_url(section_rows)
                for r in self._execute(
                    "SELECT doc_id, title, url, doc_type, jurisdiction "
                    "FROM docs"
                ):
                    self.doc_labels[str(r["doc_id"])] = classify_doc(
                        r["title"], r["url"], r["doc_type"], r["jurisdiction"],
                        dfr_dup=dups.get(base_url(r["url"])),
                    )
        except Exception:
            pass

    def labels_for_doc(self, doc_id) -> dict | None:
        return self.doc_labels.get(str(doc_id))

    def labels_for_section(self, manual_id: str, section: str) -> dict:
        return classify_section(manual_id, section, self.ihcppm_sections)

    def _item_labels(self, item: dict) -> dict | None:
        """Labels for a search/pin/section result item, or None."""
        if item.get("manual") is not None and item.get("section") is not None:
            return self.labels_for_section(item["manual"], item["section"])
        if item.get("doc_id") is not None:
            return self.labels_for_doc(item["doc_id"])
        return None

    def add_labels(self, found: dict) -> dict:
        """Attach authority, source_type, status (and archive_status when
        it is not 'official') to every pin/result item, in place."""
        for key in ("pins", "results"):
            for item in found.get(key, []) or []:
                lab = self._item_labels(item)
                if not lab:
                    continue
                item["authority"] = lab["authority"]
                item["source_type"] = lab["source_type"]
                item["status"] = lab["status"]
                if lab["archive_status"] != "official":
                    item["archive_status"] = lab["archive_status"]
        return found

    # ---- PHASE1-SAFETY: two narrow post-ranking rules -------------------
    # Not a ranking rebalance. Applied to an already-ranked list as a
    # stable re-sort that only ever moves a record BELOW a record of the
    # same section/topic; everything else keeps its existing order.

    DRAFT_QUERY_TERMS = (
        "upcoming", "draft", "proposed", "next month", "future",
        "changes coming",
    )
    MEDICAID_QUERY_TOKENS = {"medicaid", "ihcp", "ihcppm", "ompp", "hip"}
    _SECTION_NO_RE = re.compile(r"\b(\d{4}(?:\.\d{2}){0,3})\b")

    @classmethod
    def is_draft_query(cls, query: str) -> bool:
        q = " " + norm_text(query) + " "
        return any(f" {t} " in q for t in cls.DRAFT_QUERY_TERMS)

    @classmethod
    def is_medicaid_query(cls, query: str) -> bool:
        return bool(cls.MEDICAID_QUERY_TOKENS & set(norm_text(query).split()))

    @classmethod
    def _topic_key(cls, item: dict) -> str:
        """Same-section/topic key: the section or chapter number named in
        the title (or the item's own section), else the normalized title."""
        if item.get("section"):
            return str(item["section"])
        title = item.get("title") or ""
        found = cls._SECTION_NO_RE.search(title)
        if found:
            return found.group(1)
        return norm_text(re.sub(r"\b(draft|final)\b", "", title, flags=re.I))

    def _phase1_safety(self, query: str, items: list[dict]) -> list[dict]:
        """PHASE1-SAFETY rules, applied after the existing ranking.

        Rule 1: a draft record never outranks a final record on the same
          section/topic, unless the query is about upcoming/draft policy.
        Rule 2: for a Medicaid query, an official_frozen record (DFR's
          frozen Medicaid text) never outranks an official_current record
          on the same section number (the manuals share numbers; current
          IHCPPM wins).
        Position is the score (earlier = higher). A demoted item gets a
        score just below the lowest-ranked item that must beat it.
        Returns a new list; input order is otherwise preserved.
        """
        draft_ok = self.is_draft_query(query)
        medicaid = self.is_medicaid_query(query)
        if draft_ok and not medicaid:
            return items
        labelled = [(i, it, self._item_labels(it) or {}) for i, it in enumerate(items)]
        if not any(
            lab.get("status") == "draft" or lab.get("authority") == "official_frozen"
            for _, _, lab in labelled
        ):
            return items
        score = {i: float(-i) for i, _, _ in labelled}
        # lowest position (worst score) of a "must-beat" item per topic
        finals: dict[str, float] = {}
        currents: dict[str, float] = {}
        for i, it, lab in labelled:
            key = self._topic_key(it)
            if lab.get("status") == "final":
                finals[key] = min(finals.get(key, 1.0), score[i])
            if lab.get("authority") == "official_current":
                currents[key] = min(currents.get(key, 1.0), score[i])
        for i, it, lab in labelled:
            key = self._topic_key(it)
            if not draft_ok and lab.get("status") == "draft" and key in finals:
                score[i] = min(score[i], finals[key] - 0.5)
            if (
                medicaid
                and lab.get("authority") == "official_frozen"
                and key in currents
                and self._SECTION_NO_RE.fullmatch(key)
            ):
                score[i] = min(score[i], currents[key] - 0.5)
        order = sorted(range(len(items)), key=lambda i: (-score[i], i))
        return [items[i] for i in order]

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
        # PHASE3: section numbers cited in the question (with the alias
        # table) lead the pins; IHCPPM copy ahead of its DFR twin.
        cited = self.cited_pins(query, query_program(query))
        if cited:
            ck = {(c["manual"], c["section"]) for c in cited}
            pinned = cited + [
                p for p in pinned if (p.get("manual"), p.get("section")) not in ck
            ]
        if self.use_title:
            have = {(p.get("section"), p.get("manual")) for p in pinned}
            tentries = [
                e for e in self.title_sections(query, cap=12)
                if (e["section"], e["manual"]) not in have
            ]
            if tentries and self.sec_rank is not None:
                # PHASE3: title pins ordered by how well the section answers
                # the question (section arm), not by manual order; a title
                # match the arm does not support at all is dropped.
                order = self.section_order(query)
                tentries = [e for e in tentries if (e["manual"], e["section"]) in order]
                tentries.sort(key=lambda e: order[(e["manual"], e["section"])])
            pinned.extend(tentries[:3])
        # PHASE1-SAFETY: frozen DFR Medicaid sections never lead the
        # same-numbered current IHCPPM section (reorder only).
        pinned = self._phase1_safety(query, pinned)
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
            ranked = self.fuse_and_rank(query, merged, limit)
            # PHASE1-SAFETY: draft / frozen demotion on the final ranking.
            ranked = self._phase1_safety(query, ranked)
            capped = self._diversity_cap(ranked, limit)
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
        fused = [by_id[c] for c in ordered if c in by_id]
        fused = self.fuse_and_rank(query, fused, limit)
        # PHASE1-SAFETY: draft / frozen demotion on the final fused ranking.
        results = self._phase1_safety(query, fused)[:limit]  # dense path: no per-doc cap (as before)
        out = {"pins": pinned, "results": results}
        if expansion_info: out["expansion"] = expansion_info
        figs = self.figures_for_search(out)
        if figs: out["figures"] = figs
        return out

    def _diversity_cap(self, ranked: list[dict], limit: int) -> list[dict]:
        """Per-doc diversity cap: at most 3 chunks from one doc in the
        returned list, so a single long doc (the DDRS Provider Module is
        the known case) cannot crowd out every other doc.  Section-arm picks
        from a structured manual chapter get a wider cap (SEC_DOC_CAP): a
        chapter is many sections, not one long passage."""
        seen: dict[str, int] = {}
        capped: list[dict] = []
        for h in ranked:
            d = h["doc_id"]
            cap = 6 if h.get("section_arm") else 3
            if seen.get(d, 0) >= cap:
                continue
            seen[d] = seen.get(d, 0) + 1
            capped.append(h)
            if len(capped) >= limit:
                break
        return capped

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
        """Sections of a chapter or sub-chapter prefix, in manual order
        (see Phase3Mixin.list_sections_prefix)."""
        return self.list_sections_prefix(chapter, manual)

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

    # ------------------------------------------------------------------
    # PHASE2 figures layer: provenance-aware status, verify, limits
    # ------------------------------------------------------------------
    PROGRAM_LABELS = {
        "medicaid": "Indiana Medicaid (IHCPPM)",
        "snap_tanf": "SNAP / TANF (DFR program manual)",
        "federal": "Federal (SSA POMS / CMS manuals)",
    }
    _PROGRAM_CUES = {
        "snap_tanf": re.compile(
            r"\b(snap|food\s+stamps?|food\s+assistance|allotments?|sua|"
            r"utility\s+allowances?|abawds?|ebt|tanf|cash\s+assistance|impact)\b",
            re.IGNORECASE,
        ),
        "medicaid": re.compile(
            r"\b(medicaid|ihcppm|ma\s+[abdlzq]\b|hip|medworks|nursing\s+"
            r"(?:home|facility)|long[-\s]term\s+care|waiver|spous\w*|csra|"
            r"mmmna|community\s+spouse|qmb|slmb|transfer\s+penalty|penalty"
            r"\s+period|home\s+equity|burial|personal\s+needs|resource\s+limit)\b",
            re.IGNORECASE,
        ),
        "federal": re.compile(
            r"\b(medicare|ssi|poms|social\s+security|part\s+[abd]|cms)\b",
            re.IGNORECASE,
        ),
    }
    _STATUS_RANK = {"current": 0, "upcoming": 1, "undated": 2,
                    "historical": 3, "unmarked": 4}

    def _figure_columns(self) -> set:
        if getattr(self, "_fig_cols", None) is None:
            self._fig_cols = {
                r["name"] for r in self._execute("PRAGMA table_info(figures)")
            }
        return self._fig_cols

    @staticmethod
    def figure_status(row: dict, today: str | None = None) -> str:
        """current | upcoming | undated | historical | unmarked.

        historical: the source shows the figure was replaced, or its
        stated period has ended. undated: checked, the source states
        no effective date (date_note undated-in-source).
        """
        today = today or date.today().isoformat()
        if row.get("superseded") or (
            row.get("period_end") and row["period_end"] < today
        ):
            return "historical"
        eff = row.get("effective_date")
        if eff:
            return "upcoming" if eff > today else "current"
        if row.get("date_note") == "undated-in-source":
            return "undated"
        return "unmarked"

    @staticmethod
    def effective_label(row: dict) -> str:
        if row.get("effective_date"):
            lab = row["effective_date"]
            if row.get("date_precision") in ("month", "year"):
                lab += f" ({row['date_precision']} stated in source)"
            if row.get("period_end"):
                lab += f" through {row['period_end']}"
            return lab
        if row.get("date_note") == "undated-in-source":
            if row.get("period_end"):
                return f"start not stated in source; ended {row['period_end']}"
            return "not stated in source (checked)"
        return "not yet checked"

    def _figure_select(self) -> str:
        cols = ["figure_id", "figure", "value", "unit", "per", "program",
                "title", "section", "effective_date", "source_url", "sentence"]
        extra = ["date_note", "date_precision", "period_end", "superseded",
                 "date_evidence", "program_detail", "cross_flag"]
        have = self._figure_columns()
        return ", ".join(cols + [c if c in have else f"NULL AS {c}" for c in extra])

    @staticmethod
    def _snippet(sentence: str, figure: str, width: int = 260) -> str:
        sentence = re.sub(r"\s+", " ", sentence or "").strip()
        # PHASE2: a stored sentence can carry a fused lead sentence that
        # lacks the figure (e.g. an example line before "$3000 for ...").
        # Start at the first sentence that holds the figure; still verbatim.
        fig = (figure or "").strip()
        if fig and fig in sentence:
            parts = re.split(r"(?<=[.!?])\s+(?=[$A-Z(\[])", sentence)
            for k, part in enumerate(parts):
                if fig in part:
                    if k:
                        sentence = sentence[sentence.find(part):]
                    break
        if len(sentence) <= width:
            return sentence
        i = sentence.find((figure or "").strip())
        if i < 0:
            return sentence[:width] + " ..."
        lo = max(0, i - width // 2)
        hi = min(len(sentence), lo + width)
        return ("... " if lo else "") + sentence[lo:hi] + (" ..." if hi < len(sentence) else "")

    def _figure_item(self, r: dict, today: str) -> dict:
        status = self.figure_status(r, today)
        item = {
            "figure": r["figure"],
            "value": r["value"],
            "program": r["program"],
            "program_label": self.PROGRAM_LABELS.get(r["program"], r["program"]),
            "program_detail": r.get("program_detail"),
            "status": status,
            "effective_date": r["effective_date"],
            "effective_date_label": self.effective_label(r),
            "date_note": r.get("date_note"),
            "section": r["section"],
            "title": r["title"],
            "figure_id": r["figure_id"],
            "source_url": r["source_url"],
        }
        if r.get("period_end"):
            item["period_end"] = r["period_end"]
        if r.get("cross_flag"):
            item["cross_flag"] = r["cross_flag"]
        return item

    def infer_program(self, text: str) -> str | None:
        """medicaid / snap_tanf / federal from cue words, or None."""
        hits = {p: len(rx.findall(text or "")) for p, rx in self._PROGRAM_CUES.items()}
        best = max(hits.values()) if hits else 0
        if best == 0:
            return None
        for p in ("medicaid", "snap_tanf", "federal"):
            if hits[p] == best:
                return p
        return None

    def _named_ids(self) -> set:
        if getattr(self, "_named_set", None) is None:
            try:
                from named_figures import NAMED
                self._named_set = {n["figure_id"] for n in NAMED}
            except Exception:
                self._named_set = set()
        return self._named_set

    _STOP_STEMS = {"that", "this", "with", "from", "have", "will", "they",
                   "their", "your", "more", "less", "than", "each", "only",
                   "under", "over", "keep", "month", "year"}

    @classmethod
    def _stems(cls, text: str) -> set:
        out = set()
        for w in re.findall(r"[a-z]{4,}", (text or "").lower()):
            w = re.sub(r"(?:ies)$", "y", w)
            w = re.sub(r"(?<=[a-z]{3})(?:es|s)$", "", w)
            if w not in cls._STOP_STEMS:
                out.add(w)
        return out

    def verify_figures(self, text: str, program: str | None = None) -> dict:
        """Check every dollar amount in a draft against the registered
        figures. Every match carries its program; same-program matches
        rank first, current-dated before undated/historical."""
        today = date.today().isoformat()
        if getattr(self, "_fig_by_value", None) is None:
            by_value: dict[float, list] = {}
            for r in self._execute(
                f"SELECT {self._figure_select()} FROM figures WHERE unit = 'USD'"
            ):
                if isinstance(r["value"], (int, float)):
                    by_value.setdefault(float(r["value"]), []).append(dict(r))
            self._fig_by_value = by_value
        by_value = self._fig_by_value
        draft_prog = program or self.infer_program(text) or "medicaid"
        named = self._named_ids()
        found, missing, seen = [], [], set()
        for m in re.finditer(r"\$\s?[\d][\d,]*(?:\.\d{2})?", text or ""):
            raw = m.group(0)
            val = float(raw.replace("$", "").replace(",", "").strip())
            if val in seen:
                continue
            seen.add(val)
            window = (text or "")[max(0, m.start() - 160):m.end() + 160]
            target = program or self.infer_program(window) or draft_prog
            ctx_words = self._stems(window)
            rows = by_value.get(val, [])
            if not rows:
                missing.append({"amount": raw.strip(), "value": val})
                continue
            order = ["medicaid", "snap_tanf", "federal"]
            prog_rank = {p: (0 if p == target else 1 + order.index(p))
                         for p in order}

            def key(r: dict) -> tuple:
                words = self._stems(f"{r['title']} {r['sentence'] or ''}")
                return (
                    prog_rank.get(r["program"], 9),
                    self._STATUS_RANK[self.figure_status(r, today)],
                    0 if r["figure_id"] in named else 1,
                    -len(ctx_words & words),
                    "" if not r["effective_date"] else
                    "".join(chr(255 - ord(c)) for c in r["effective_date"]),
                )

            ranked, dedup = [], set()
            for r in sorted(rows, key=key):
                k = (r["program"], r["section"], r["figure"], r["effective_date"])
                if k in dedup:
                    continue
                dedup.add(k)
                ranked.append(r)
            matches = [self._figure_item(r, today) for r in ranked[:5]]
            for item, r in zip(matches, ranked[:5]):
                item["sentence"] = self._snippet(r["sentence"], r["figure"], 200)
            same = [r for r in ranked if r["program"] == target]
            best_ctx = max(
                same, default=None,
                key=lambda r: (r["figure_id"] in named,
                               self.figure_status(r, today) != "historical",
                               len(ctx_words & self._stems(
                                   f"{r['title']} {r['sentence'] or ''}"))),
            )
            statuses = {self.figure_status(r, today) for r in same}
            if not same:
                verdict = "other_program_only"
            elif "current" in statuses or "upcoming" in statuses:
                verdict = "verified_current" if "current" in statuses else "verified_upcoming"
            elif "undated" in statuses:
                verdict = "found_undated"
            else:
                verdict = "historical_only"
            found.append({
                "amount": raw.strip(),
                "value": val,
                "context_program": target,
                "verdict": verdict,
                "matches": matches,
                "more_matches": max(0, len(ranked) - len(matches)),
            })
            if best_ctx is not None and best_ctx is not ranked[0]:
                bc = self._figure_item(best_ctx, today)
                bc["sentence"] = self._snippet(best_ctx["sentence"], best_ctx["figure"], 200)
                found[-1]["best_context_match"] = bc
        return {
            "checked": len(seen),
            "draft_program": draft_prog,
            "found_in_book": found,
            "not_found": missing,
            "note": (
                "Every match names its program. best_context_match (when "
                "present) is the same-program figure whose sentence best fits "
                "the draft's wording; read it before relying on the top "
                "match. verdict: verified_current = "
                "the book has this amount for the draft's program with a "
                "current effective date; found_undated = the book has it for "
                "this program but the source states no effective date; "
                "historical_only = only superseded values of this program "
                "match; other_program_only = the amount belongs to a "
                "different program (often Medicare/SSA), do not cite it for "
                "this one. Amounts under not_found appear nowhere in the "
                "registered figures: do not state them as program figures."
            ),
        }

    def _history_rows(self, figure_id: str, sel: str) -> list[dict]:
        """Rows that may hold superseded values of a named figure."""
        from named_figures import HISTORY, NO_DEFAULT_HISTORY

        selectors = list(HISTORY.get(figure_id, []))
        if figure_id not in NO_DEFAULT_HISTORY:
            selectors.append("passage:" + figure_id.rsplit("~", 1)[0])
        out: list[dict] = []
        for sel_ in selectors:
            if sel_.startswith("passage:"):
                rows = self._execute(
                    f"SELECT {sel} FROM figures WHERE substr(figure_id, 1, ?) = ? "
                    "AND unit = 'USD'",
                    (len(sel_) - len("passage:") + 1, sel_[len("passage:"):] + "~"),
                )
            elif sel_.startswith("section:"):
                manual, section = sel_[len("section:"):].split(":", 1)
                rows = self._execute(
                    f"SELECT {sel} FROM figures WHERE section = ? AND "
                    "substr(figure_id, 1, ?) = ? AND unit = 'USD'",
                    (section, len(manual) + 1, manual + ":"),
                )
            else:
                rows = self._execute(
                    f"SELECT {sel} FROM figures WHERE figure_id = ?", (sel_,)
                )
            out.extend(dict(x) for x in rows)
        return [h for h in out if h["figure_id"] != figure_id]

    def limits(self, history_per_item: int = 3) -> dict:
        """Current headline standards first, history behind them.

        Serves the named current-standard list (named_figures.NAMED):
        Medicaid resource standards lead, then spousal impoverishment,
        penalty divisor and post-eligibility, both burial contexts,
        income standards, then SNAP. Every value carries its program,
        effective date (or an explicit 'not stated in source'), section
        and source link. Superseded values come after, in "historical".
        """
        from named_figures import NAMED

        today = date.today().isoformat()
        sel = self._figure_select()
        current, historical, seen_hist = [], [], set()
        seen_passage: dict[str, str] = {}
        for n in NAMED:
            rows = self._execute(
                f"SELECT {sel} FROM figures WHERE figure_id = ?", (n["figure_id"],)
            )
            if not rows:
                continue
            r = dict(rows[0])
            full = self._figure_item(r, today)
            item = {
                "label": n["label"], "group": n["group"],
                "figure": full["figure"], "program": full["program"],
                "status": full["status"],
                "effective_date": full["effective_date"],
                "effective_date_label": full["effective_date_label"],
                "section": full["section"], "title": full["title"],
                "figure_id": full["figure_id"], "source_url": full["source_url"],
            }
            if full.get("cross_flag"):
                item["cross_flag"] = full["cross_flag"]
            passage = r["figure_id"].rsplit("~", 1)[0]
            if passage in seen_passage:
                item["source_sentence"] = f"same table as {seen_passage[passage]}"
            else:
                seen_passage[passage] = r["figure_id"]
                item["source_sentence"] = self._snippet(r["sentence"], r["figure"])
            current.append(item)
            hist = [
                h for h in self._history_rows(r["figure_id"], sel)
                if self.figure_status(h, today) == "historical"
            ]
            hist.sort(key=lambda h: h["effective_date"] or h["period_end"] or "",
                      reverse=True)
            kept = 0
            for h in hist:
                if h["figure_id"] in seen_hist or kept >= history_per_item:
                    continue
                seen_hist.add(h["figure_id"])
                kept += 1
                historical.append({
                    "history_of": n["label"],
                    "figure": h["figure"],
                    "program": h["program"],
                    "effective_date_label": self.effective_label(h),
                    "section": h["section"],
                    "figure_id": h["figure_id"],
                })
        current.sort(key=lambda c: self._STATUS_RANK.get(c["status"], 9) > 2)
        return {
            "as_of": today,
            "programs": self.PROGRAM_LABELS,
            "current": current,
            "historical": historical,
            "notes": [
                "current = the standards in force today, Medicaid resource "
                "standards first. effective_date_label 'not stated in source "
                "(checked)' means the manual gives no effective date for that "
                "figure; it was checked, not skipped.",
                "historical = superseded values, kept for older cases and "
                "look-back periods; never use them for a current answer.",
                "Burial funds legitimately differ by context: $2,000 in the "
                "resource assessment (2635.10.10.05) vs $1,500 for "
                "institutionalized-spouse eligibility (2635.10.10.10). Both "
                "are correct; see cross_flag.",
            ],
        }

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
                **self._provenance(r["figure_id"]),
            }
            for r in deduped[:limit]
        ]

    def _provenance(self, figure_id: str) -> dict:
        """PHASE2 date provenance for one figure (empty on old DBs)."""
        if "date_note" not in self._figure_columns():
            return {}
        rows = self._execute(
            "SELECT figure_id, effective_date, date_note, date_precision, "
            "period_end, superseded, program_detail, cross_flag "
            "FROM figures WHERE figure_id = ?", (figure_id,),
        )
        if not rows:
            return {}
        r = dict(rows[0])
        out = {
            "date_note": r["date_note"],
            "status": self.figure_status(r),
            "effective_date_label": self.effective_label(r),
            "program_detail": r["program_detail"],
        }
        if r["cross_flag"]:
            out["cross_flag"] = r["cross_flag"]
        return out

    def get_section(self, raw: str) -> dict:
        """Direct lookup by manual section number, e.g. 2615.10.05.

        Structured records first (IHCPPM and DFR manuals); falls back
        to a literal text search over chunks, labeled as such.
        """
        found = re.search(r"\d+(?:\.\d+)*", raw or "")
        if not found:
            return {"error": "no section number found in the request"}
        number = found.group(0)
        alias = self.resolve_alias(number)
        try:
            rows = self._execute(
                "SELECT manual_id, section, chapter, title, breadcrumb, "
                "source_url, program, text FROM sections "
                "WHERE section = ? ORDER BY CASE manual_id WHEN 'ihcppm' THEN 0 "
                "WHEN 'ihcppm_draft' THEN 1 ELSE 2 END",
                (number,),
            )
            if alias:
                canon = self._execute(
                    "SELECT manual_id, section, chapter, title, breadcrumb, "
                    "source_url, program, text FROM sections "
                    "WHERE section = ? AND manual_id = ?",
                    (alias["canonical"], alias["manual"]),
                )
                rows = list(canon) + [r for r in rows if r not in canon]
        except Exception:
            rows = []
        if rows:
            return {
                **({"alias_note": f"{number} resolves to {alias['canonical']} "
                    f"({alias['manual'].upper()}): {alias['reason']}"} if alias else {}),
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
