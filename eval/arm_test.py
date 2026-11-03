"""Isolate the two retrieval arms and sweep fusion configs.

For each exam question, builds the keyword list (FTS BM25, expanded
query) and the dense list once, then grades: each arm solo, and RRF
fusions across k / weight / depth settings. No pins: this measures the
fusion engine that the champion's arm b numbers came from.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src"))
import grade_mcp as G  # noqa: E402
from retrieval import Store  # noqa: E402


def fuse(kw, dn, k, w_kw=1.0, w_dn=1.0):
    score, best = {}, {}
    for rank, cid in enumerate(kw, 1):
        score[cid] = score.get(cid, 0.0) + w_kw / (k + rank)
        best[cid] = min(best.get(cid, 10**9), rank)
    for rank, cid in enumerate(dn, 1):
        score[cid] = score.get(cid, 0.0) + w_dn / (k + rank)
        best[cid] = min(best.get(cid, 10**9), rank)
    return sorted(score.keys(), key=lambda c: (-score[c], best[c], c))


def main() -> int:
    db_path = ROOT / "data/sara.db"
    exam = [json.loads(l) for l in G.EXAM.open()]
    gold_to_mine, doc_title, chunk_section = G.build_maps(db_path)
    store = Store(db_path, use_pins=False, use_expand=True,
                  use_title=False, use_dense=True)
    doc_of = {}
    import sqlite3
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    for cid, did in conn.execute("SELECT chunk_id, doc_id FROM chunks"):
        doc_of[cid] = did
    conn.close()

    def entries(id_list):
        return [
            {"doc_id": doc_of.get(cid), "section": chunk_section.get(cid)}
            for cid in id_list
        ]

    def score_lists(lists):
        tot = {5: 0, 15: 0, 30: 0}
        for row, ids in zip(exam, lists):
            ent = entries(ids)
            for k in (5, 15, 30):
                if any(
                    G.is_hit(e, row["label_pairs"], gold_to_mine, doc_title)
                    for e in ent[:k]
                ):
                    tot[k] += 1
        return tot

    kw_lists, dn_lists = [], []
    for row in exam:
        q = row["question"]
        terms = store._terms(store.expand(q))
        expr = " OR ".join(store.quote(t) for t in terms)
        kw = [h["chunk_id"] for h in store._run(expr, 100)] if terms else []
        qv = store._encode_query(q)
        dn = store._dense_ids(qv, 100) if qv is not None else []
        kw_lists.append(kw)
        dn_lists.append(dn)

    configs = {
        "kw solo": [list(x) for x in kw_lists],
        "dense solo": [list(x) for x in dn_lists],
        "rrf k60 w1": [fuse(a, b, 60) for a, b in zip(kw_lists, dn_lists)],
        "rrf k30": [fuse(a, b, 30) for a, b in zip(kw_lists, dn_lists)],
        "rrf k20": [fuse(a, b, 20) for a, b in zip(kw_lists, dn_lists)],
        "rrf k60 dn2": [fuse(a, b, 60, 1.0, 2.0) for a, b in zip(kw_lists, dn_lists)],
        "rrf k60 dn0.5": [fuse(a, b, 60, 1.0, 0.5) for a, b in zip(kw_lists, dn_lists)],
        "rrf k60 kw2": [fuse(a, b, 60, 2.0, 1.0) for a, b in zip(kw_lists, dn_lists)],
        "rrf k60 d50": [fuse(a[:50], b[:50], 60) for a, b in zip(kw_lists, dn_lists)],
    }
    for name, lists in configs.items():
        s = score_lists(lists)
        print(f"{name:16s} top5 {s[5]:3d}  top15 {s[15]:3d}  top30 {s[30]:3d}")
    print("reference: champion arm b top5 180 top15 230 top30 255")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
