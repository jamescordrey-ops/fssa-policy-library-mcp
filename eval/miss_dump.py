"""Dump top-15 misses for analysis: question, gold, what came back.

Usage: miss_dump.py [stageA|full] [outfile]
Reuses grade_mcp's maps and hit rule so misses match the grader exactly.
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "src"))
import grade_mcp as G  # noqa: E402
from retrieval import Store  # noqa: E402


def main() -> int:
    variant = sys.argv[1] if len(sys.argv) > 1 else "stageA"
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "eval/misses.jsonl"
    db_path = Path(os.environ.get("SARA_DB", ROOT / "data/sara.db"))
    exam = [json.loads(l) for l in G.EXAM.open()]
    gold_to_mine, doc_title, chunk_section = G.build_maps(db_path)
    flags = {
        "baseline": dict(use_pins=False, use_expand=False, use_title=False, use_dense=False),
        "stageA": dict(use_pins=True, use_expand=True, use_title=True, use_dense=False),
        "full": dict(use_pins=True, use_expand=True, use_title=True, use_dense=True),
    }[variant]
    store = Store(db_path, **flags)
    counts = {"doc_miss": 0, "section_miss": 0, "hit": 0}
    with out_path.open("w") as out:
        for row in exam:
            found = store.search(row["question"], 30)
            entries = [G.pin_entry(p, gold_to_mine, doc_title) for p in found["pins"]]
            for hit in found["results"]:
                entries.append(
                    {"doc_id": hit["doc_id"], "section": chunk_section.get(hit["chunk_id"])}
                )
            top15 = entries[:15]
            hit15 = any(G.is_hit(e, row["label_pairs"], gold_to_mine, doc_title) for e in top15)
            if hit15:
                counts["hit"] += 1
                continue
            doc15 = any(
                G.is_hit(e, row["label_pairs"], gold_to_mine, doc_title, doc_only=True)
                for e in top15
            )
            kind = "section_miss" if doc15 else "doc_miss"
            counts[kind] += 1
            gold = [
                {
                    "doc": doc_title.get(gold_to_mine.get(g) or "", "?"),
                    "section": s,
                }
                for g, s in row["label_pairs"]
            ]
            top5 = []
            for e in entries[:5]:
                if "pin_section" in e:
                    top5.append({"pin": e["pin_section"], "manual": e.get("pin_manual")})
                else:
                    top5.append(
                        {
                            "doc": doc_title.get(e.get("doc_id") or "", "?")[:70],
                            "sections": e.get("section"),
                        }
                    )
            out.write(
                json.dumps(
                    {
                        "set": row["set"],
                        "kind": kind,
                        "question": row["question"],
                        "gold": gold,
                        "pins_fired": len(found["pins"]),
                        "top5": top5,
                    }
                )
                + "\n"
            )
    print(f"{variant}: {counts} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
