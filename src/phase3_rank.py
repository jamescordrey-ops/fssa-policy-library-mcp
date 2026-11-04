"""Phase 3 ranking layer: section arm, authority-aware ranking, same-number
routing and section aliases.  Mixed into retrieval.Store.

Everything here is a general rule keyed on labels and section structure; no
rule names a section number except the alias table (data, loaded from the
`section_aliases` table of the database).

Order of operations inside Store.search (see retrieval.py):

  base ranking (BM25 / dense fusion, unchanged)
    -> annotate each chunk with the manual section(s) it holds
    -> fuse with the section arm (section_rank.SectionRanker), RRF
    -> authority-aware rule: manual-section records outrank handbook /
       explainer / agency-page documents for policy questions
    -> same-number routing: IHCPPM twin ahead of its DFR twin for a
       Medicaid question (DFR first for a SNAP/TANF question)
    -> Phase 1 safety rules (draft below final, frozen below current)
"""
from __future__ import annotations

import os
import re

from section_rank import SectionRanker, content_stems, query_program, synonym_terms

RRF_K = 60
def _envf(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


SEC_WEIGHT = _envf("SARA_SEC_WEIGHT", 2.2)   # section arm weight in the fusion
SEC_POWER = 2.0
SEC_DEPTH = int(_envf("SARA_SEC_INJECT", 20))  # section hits considered
SEC_MIN_NORM = _envf("SARA_SEC_MIN", 0.7)  # min score / sum(idf of query stems) to count as a hit
MANUAL_BOOST = _envf("SARA_MANUAL_BOOST", 1.35)  # authority multiplier for manual sections
SEC_DOC_CAP = 6           # chunks per chapter doc from the section arm

# Questions that ask for a plan, a form, a person or a source by name are not
# policy questions; the authority rule stays out of their way.
NON_POLICY_CUES = re.compile(
    r"\b(handbook|member guide|member handbook|health plan|my plan|"
    r"anthem|caresource|mdwise|humana|united ?healthcare|molina|"
    r"phone number|call center|address of|office hours|"
    r"login|log in|portal|password|form \w+|download|"
    r"bulletin|banner page|provider (?:manual|module|bulletin)|"
    r"press release|news)\b",
    re.I,
)
FKEY_RE = re.compile(r"\?.*")
SECNUM_RE = re.compile(r"\b(\d{4}(?:\.\d{2}){1,3})\b")
BAD_ABOVE_TYPES = {"handbook", "explainer", "agency_page", "other"}


def fkey(url: str) -> str:
    return FKEY_RE.sub("", (url or "").split("#", 1)[0]).rsplit("/", 1)[-1]


class Phase3Mixin:
    # ---- setup ---------------------------------------------------------

    def _p3_init(self, use_sections: bool = True) -> None:
        self.sec_rank = None
        self.sec_rows: list = []
        self.sec_index: dict = {}
        self.aliases: dict[str, dict] = {}
        self._doc_text_cache: dict = {}
        self._doc_info_cache: dict = {}
        self._chunk_off_cache: dict = {}
        self.manual_docs: dict[str, list] = {}
        env = os.environ.get("SARA_SECTION_ARM", "")
        if env == "0":
            use_sections = False
        self.use_sections = use_sections
        try:
            rows = self._execute(
                "SELECT manual_id, section, title, source_url, text FROM sections"
            )
        except Exception:
            rows = []
        self.sec_rows = [
            (r["manual_id"], r["section"], r["title"], r["source_url"], r["text"])
            for r in rows
        ]
        self.sec_index = {(m, s): i for i, (m, s, *_r) in enumerate(self.sec_rows)}
        self.sec_by_number: dict[str, list[str]] = {}
        for m, s, *_r in self.sec_rows:
            self.sec_by_number.setdefault(s, []).append(m)
        if self.sec_rows and self.use_sections:
            self.sec_rank = SectionRanker(
                (m, s, t, x) for m, s, t, _u, x in self.sec_rows
            )
        try:
            for r in self._execute(
                "SELECT doc_id, title, url FROM docs WHERE title LIKE 'IHCPPM%' "
                "OR title LIKE 'DFR Policy Manual%' "
                "OR title LIKE 'Medicaid Policy Manual%'"
            ):
                self.manual_docs.setdefault(fkey(r["url"]), []).append(
                    (str(r["doc_id"]), r["title"], r["url"])
                )
        except Exception:
            pass
        try:
            for r in self._execute(
                "SELECT alias, canonical, manual, reason FROM section_aliases"
            ):
                self.aliases[r["alias"]] = dict(r)
        except Exception:
            pass

    # ---- doc / chunk <-> section mapping -----------------------------

    def _doc_text(self, doc_id: str) -> str:
        t = self._doc_text_cache.get(doc_id)
        if t is None:
            rows = self._execute("SELECT text FROM docs WHERE doc_id = ?", (doc_id,))
            t = rows[0]["text"] if rows else ""
            if len(self._doc_text_cache) > 40:
                self._doc_text_cache.clear()
            self._doc_text_cache[doc_id] = t or ""
        return self._doc_text_cache[doc_id]

    def _doc_info(self, doc_id: str):
        """('single', manual, section) | ('spans', [(a,b,section,manual)]) | None"""
        doc_id = str(doc_id)
        if doc_id in self._doc_info_cache:
            return self._doc_info_cache[doc_id]
        info = None
        rows = self._execute(
            "SELECT title, url FROM docs WHERE doc_id = ?", (doc_id,)
        )
        if rows and (
            rows[0]["title"].startswith(("IHCPPM", "DFR Policy Manual",
                                         "Medicaid Policy Manual"))
        ):
            title, url = rows[0]["title"], rows[0]["url"]
            key = fkey(url)
            frag = url.split("#", 1)[1] if "#" in url else ""
            cands = [
                (m, s, x) for (m, s, _t, u, x) in self.sec_rows if fkey(u) == key
            ]
            if frag and any(s == frag for _m, s, _x in cands):
                info = ("single", [m for m, s, _x in cands if s == frag][0], frag)
            elif len(cands) == 1:
                info = ("single", cands[0][0], cands[0][1])
            elif cands:
                text = self._doc_text(doc_id)
                spans = []
                for m, s, x in cands:
                    i = text.find(x[:60]) if x else -1
                    if i < 0 and x:
                        i = text.find(x[:25])
                    if i >= 0:
                        spans.append((i, i + len(x), s, m))
                spans.sort()
                if spans:
                    info = ("spans", spans)
            else:
                mt = re.match(r"IHCPPM (\d{4}(?:\.\d{2}){1,3})\b", title)
                if mt and ("ihcppm", mt.group(1)) in self.sec_index:
                    info = ("single", "ihcppm", mt.group(1))
        self._doc_info_cache[doc_id] = info
        return info

    def _chunk_offsets(self, doc_id: str):
        """[(start, end, chunk_id)] for a doc (chunk text located in doc text)."""
        if doc_id in self._chunk_off_cache:
            return self._chunk_off_cache[doc_id]
        text = self._doc_text(doc_id)
        out, pos = [], 0
        for r in self._execute(
            "SELECT chunk_id, text FROM chunks WHERE doc_id = ? ORDER BY seq",
            (doc_id,),
        ):
            t = r["text"]
            i = text.find(t, max(0, pos - 400))
            if i < 0:
                i = text.find(t)
            if i >= 0:
                out.append((i, i + len(t), r["chunk_id"]))
                pos = i
        self._chunk_off_cache[doc_id] = out
        return out

    def chunk_sections(self, chunk_id: str, doc_id: str, text: str | None = None):
        """-> (primary_manual, primary_section, [(section, manual), ...]) or None"""
        info = self._doc_info(doc_id)
        if not info:
            return None
        if info[0] == "single":
            return info[1], info[2], [(info[2], info[1])]
        offs = {c: (a, b) for a, b, c in self._chunk_offsets(str(doc_id))}
        ab = offs.get(chunk_id)
        if ab is None:
            return None
        i, j = ab
        hits = []
        for a, b, s, m in info[1]:
            ov = min(b, j) - max(a, i)
            if ov > 0:
                hits.append((ov, s, m))
        if not hits:
            return None
        hits.sort(key=lambda h: -h[0])
        return hits[0][2], hits[0][1], [(s, m) for _o, s, m in hits]

    def annotate_items(self, items: list[dict]) -> None:
        """Add manual / section / sections to chunk results that lie in a
        structured manual document (in place)."""
        for it in items:
            if it.get("section") is not None or not it.get("chunk_id"):
                continue
            got = self.chunk_sections(it["chunk_id"], str(it["doc_id"]))
            if not got:
                continue
            man, sec, allsec = got
            it["manual"] = man
            it["section"] = sec
            if len(allsec) > 1:
                it["sections"] = [s for s, _m in allsec]

    def section_chunk_item(self, manual: str, section: str) -> dict | None:
        """Chunk-shaped result for a structured section (the chunk that holds
        the start of the section in its chapter document)."""
        i = self.sec_index.get((manual, section))
        if i is None:
            return None
        _m, _s, title, src_url, text = self.sec_rows[i]
        key = fkey(src_url)
        best = None
        for doc_id, dtitle, durl in self.manual_docs.get(key, []):
            info = self._doc_info(doc_id)
            if not info:
                continue
            if info[0] == "single":
                # single-section doc holds this section only if it is the one
                if info[2] == section and info[1] == manual:
                    cand = (1, doc_id)
                    best = best or cand
                continue
            cand = (2, doc_id)
            if best is None or cand[0] > best[0]:
                best = cand
        if best is None:
            return None
        doc_id = best[1]
        info = self._doc_info(doc_id)
        offs = self._chunk_offsets(doc_id)
        if info[0] == "single":
            if not offs:
                return None
            cid = offs[0][2]
        else:
            span = [sp for sp in info[1] if sp[2] == section and sp[3] == manual]
            if not span:
                return None
            a, b = span[0][0], span[0][1]
            cid, bestov = None, 0
            for ca, cb, c in offs:
                ov = min(b, cb) - max(a, ca)
                if ov > bestov:
                    cid, bestov = c, ov
            if cid is None:
                return None
        rows = self._execute(
            "SELECT c.chunk_id, c.doc_id, d.title, d.url, c.text "
            "FROM chunks c JOIN docs d ON d.doc_id = c.doc_id "
            "WHERE c.chunk_id = ?", (cid,),
        )
        if not rows:
            return None
        r = rows[0]
        return {
            "chunk_id": r["chunk_id"],
            "doc_id": r["doc_id"],
            "title": r["title"],
            "url": r["url"],
            "excerpt": r["text"][:600],
            "manual": manual,
            "section": section,
            "section_title": title,
        }

    # ---- section arm ---------------------------------------------------

    def _extra_terms(self, query: str) -> str:
        try:
            from expansion import expand as _pexpand
            _eq, added = _pexpand(query)
        except Exception:
            added = []
        return " ".join(added) + " " + synonym_terms(query)

    def section_hits(self, query: str) -> list[dict]:
        if self.sec_rank is None:
            return []
        ranked = self.sec_rank.rank(query, self._extra_terms(query), top=SEC_DEPTH * 3)
        if not ranked:
            return []
        qmass = sum(self.sec_rank.idf(t) for t in set(content_stems(query))) or 1.0
        out, seen = [], set()
        for score, i in ranked:
            if score / qmass < SEC_MIN_NORM:
                continue
            m, s, *_r = self.sec_rank.rows[i]
            if (m, s) in seen:
                continue
            seen.add((m, s))
            item = self.section_chunk_item(m, s)
            if item is None:
                continue
            item["sec_score"] = round(score / qmass, 3)
            out.append(item)
            if len(out) >= SEC_DEPTH:
                break
        return out

    # ---- aliases / citations -----------------------------------------

    def resolve_alias(self, number: str) -> dict | None:
        return self.aliases.get(number)

    def cited_sections(self, query: str) -> list[str]:
        return list(dict.fromkeys(SECNUM_RE.findall(query)))

    # ---- authority tier --------------------------------------------------

    def _tier(self, it: dict) -> str:
        """manual | other_official | handbook_like | other"""
        lab = self._item_labels(it) or {}
        st = lab.get("source_type")
        if st == "manual" and lab.get("authority") in ("official_current", "official_frozen"):
            return "manual"
        if st in ("handbook", "explainer", "agency_page", "other", "verified_answer"):
            return "handbook_like"
        return "other_official"

    def is_policy_query(self, query: str) -> bool:
        return not NON_POLICY_CUES.search(query)

    # ---- fusion + rules --------------------------------------------------

    def fuse_and_rank(self, query: str, base: list[dict], limit: int) -> list[dict]:
        """base: BM25/dense ranked chunk items (best first).  Returns the
        final ordered list (not yet capped/diversified)."""
        program = query_program(query)
        self.annotate_items(base[:60])
        sec_items = self.section_hits(query) if self.use_sections else []
        score: dict[str, float] = {}
        order0: dict[str, int] = {}
        by_id: dict[str, dict] = {}
        for r, it in enumerate(base, 1):
            cid = it["chunk_id"]
            score[cid] = score.get(cid, 0.0) + 1.0 / (RRF_K + r)
            order0.setdefault(cid, r)
            by_id.setdefault(cid, it)
        top_sec = max((it["sec_score"] for it in sec_items), default=1.0) or 1.0
        for r, it in enumerate(sec_items, 1):
            cid = it["chunk_id"]
            # score-weighted RRF: a section that trails the best section by a
            # wide margin contributes little, however it ranks
            ratio = (it["sec_score"] / top_sec) ** SEC_POWER
            score[cid] = score.get(cid, 0.0) + SEC_WEIGHT * ratio / (RRF_K + r)
            order0.setdefault(cid, 1000 + r)
            if cid in by_id:
                # keep BM25's item but carry the section arm's pick
                by_id[cid].setdefault("section_arm", True)
                by_id[cid]["section"] = it["section"]
                by_id[cid]["manual"] = it["manual"]
            else:
                it["section_arm"] = True
                by_id[cid] = it
        items = list(by_id.values())
        # A policy question is one that matches the manual's own sections
        # confidently (the section arm found hits) and does not ask for a
        # plan, form, person or source by name.  The authority rule applies to
        # those; everything else keeps its ranking untouched.
        policy = bool(sec_items) and self.is_policy_query(query)
        if policy:
            for it in items:
                if self._tier(it) == "manual":
                    score[it["chunk_id"]] *= MANUAL_BOOST
        items.sort(key=lambda it: (-score[it["chunk_id"]], order0[it["chunk_id"]]))
        if policy or program is not None:
            items = self.route_twins(items, program, by_id)
        if policy:
            items = self._manual_before_handbooks(items)
        return items

    def _manual_before_handbooks(self, items: list[dict], window: int = 10):
        """Authority rule, hard floor: within the top `window`, the first
        manual-section record is never preceded by a handbook, explainer,
        agency page or other secondary document."""
        first_manual = None
        for i, it in enumerate(items[:window]):
            if self._tier(it) == "manual":
                first_manual = i
                break
        if first_manual is None:
            return items
        head = items[:first_manual]
        bad = [it for it in head if self._tier(it) == "handbook_like"]
        if not bad:
            return items
        good = [it for it in head if self._tier(it) != "handbook_like"]
        return good + [items[first_manual]] + bad + items[first_manual + 1:]

    def route_twins(self, items: list[dict], program: str | None, by_id) -> list[dict]:
        """Same section number in IHCPPM and DFR: IHCPPM copy first unless the
        question is a SNAP/TANF question.  If only one twin is present the
        other is inserted right behind it so both stay reachable."""
        want_first = "dfr" if program == "snap_tanf" else "ihcppm"
        other = "ihcppm" if want_first == "dfr" else "dfr"
        out: list[dict] = []
        have = {(it.get("manual"), it.get("section")) for it in items if it.get("section")}
        placed: set = set()
        for it in items:
            sec, man = it.get("section"), it.get("manual")
            if not sec or man not in ("ihcppm", "dfr") or (man, sec) in placed:
                out.append(it)
                continue
            twin_exists = (other if man == want_first else want_first)
            has_twin = (sec in self.sec_by_number and
                        twin_exists in self.sec_by_number[sec])
            if man == other and has_twin:
                # preferred twin must come first: insert it ahead of this one
                pref = next((x for x in items if x.get("section") == sec
                             and x.get("manual") == want_first), None)
                if pref is None:
                    pref = self.section_chunk_item(want_first, sec)
                    if pref is not None:
                        pref["section_arm"] = True
                if pref is not None and (want_first, sec) not in placed:
                    out.append(pref)
                    placed.add((want_first, sec))
                out.append(it)
                placed.add((man, sec))
                continue
            out.append(it)
            placed.add((man, sec))
        # drop later duplicates of already placed chunk ids
        seen, final = set(), []
        for it in out:
            if it["chunk_id"] in seen:
                continue
            seen.add(it["chunk_id"])
            final.append(it)
        return final

    def section_support(self, query: str, depth: int = 30) -> set:
        """{(manual, section)} the section arm ranks in its top `depth`."""
        if self.sec_rank is None:
            return set()
        out = set()
        for _score, i in self.sec_rank.rank(query, self._extra_terms(query), top=depth):
            m, s, *_r = self.sec_rank.rows[i]
            out.add((m, s))
        return out

    # ---- list_sections: chapter or sub-chapter prefix ----------------------

    @staticmethod
    def _norm_prefix(raw: str) -> str:
        s = (raw or "").strip().rstrip(".*% ")
        m = re.search(r"\d{3,4}(?:\.\d{1,2}){0,3}", s)
        return m.group(0) if m else s

    def list_sections_prefix(self, prefix: str, manual: str | None = None) -> list[dict]:
        """Sections of a chapter ("2600"), a sub-chapter ("2615", "2615.10") or
        one section and its children ("2615.10.05"), in the manuals' own order
        (the order the sections occur in the source chapter), IHCPPM first."""
        p = self._norm_prefix(prefix)
        if not p:
            return []
        args: list = []
        where = "(chapter = ? OR section = ? OR section LIKE ?)"
        args += [p, p, p + ".%"]
        if re.fullmatch(r"\d{4}", p):
            # chapter number, or a sub-chapter such as 2615 inside chapter 2600
            where = "(chapter = ? OR section LIKE ?)"
            args = [p, p + ".%"]
        if manual:
            where += " AND manual_id = ?"
            args.append(manual)
        rows = self._execute(
            "SELECT rowid AS rid, manual_id, section, title FROM sections "
            f"WHERE {where} ORDER BY "
            "CASE manual_id WHEN 'ihcppm' THEN 0 WHEN 'ihcppm_draft' THEN 1 ELSE 2 END, rid",
            tuple(args),
        )
        out = []
        for r in rows:
            lab = self.labels_for_section(r["manual_id"], r["section"])
            item = {"manual": r["manual_id"], "section": r["section"],
                    "title": r["title"], "authority": lab["authority"],
                    "status": lab["status"]}
            out.append(item)
        return out

    # ---- cited section numbers -------------------------------------------

    def cited_pins(self, query: str, program: str | None) -> list[dict]:
        """Section numbers named in the question: pin the record(s), IHCPPM
        copy first for a Medicaid question (DFR copy first for SNAP/TANF).  A
        number with an alias resolves to its canonical section first."""
        out: list[dict] = []
        for num in self.cited_sections(query):
            order: list[tuple[str, str, str | None]] = []
            al = self.aliases.get(num)
            if al:
                order.append((al["manual"], al["canonical"],
                              f"{num} is cited; the manual's current number is "
                              f"{al['canonical']} ({al['manual'].upper()})"))
            manuals = self.sec_by_number.get(num, [])
            pref = ["dfr", "ihcppm", "ihcppm_draft"] if program == "snap_tanf" \
                else ["ihcppm", "ihcppm_draft", "dfr"]
            for m in pref:
                if m in manuals:
                    order.append((m, num, "section number cited in the question"))
            seen = set()
            for m, s, why in order:
                if (m, s) in seen:
                    continue
                seen.add((m, s))
                rows = self._execute(
                    "SELECT title, source_url, text FROM sections "
                    "WHERE manual_id = ? AND section = ?", (m, s))
                if not rows:
                    continue
                out.append({"pinned": True, "kind": "section", "why": why,
                            "section": s, "manual": m, "title": rows[0]["title"],
                            "source_url": rows[0]["source_url"],
                            "text": rows[0]["text"][:1200]})
        return out

    def section_order(self, query: str, depth: int = 40) -> dict:
        """{(manual, section): rank} of the section arm's top `depth`."""
        if self.sec_rank is None:
            return {}
        out = {}
        for k, (_score, i) in enumerate(
            self.sec_rank.rank(query, self._extra_terms(query), top=depth)
        ):
            m, s, *_r = self.sec_rank.rows[i]
            out[(m, s)] = k
        return out
