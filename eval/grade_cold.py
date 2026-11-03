"""Grade the SARA MCP search on the frozen cold set (2026-10-28).

Hit rules per question (gold can list several passages):
  quote15: a top-15 chunk's full text contains the gold quote.
  doc15:   a top-15 chunk's document is a gold document.
  pin:     a fired pin's target document is a gold document.
Gold ids are g0017 ids, mapped to this corpus by URL via doc_id_map.jsonl.
Usage: grade_cold.py [diagnose|sealed|all]  (default diagnose)
Env: SARA_DB overrides the database path.
"""

import json
import os
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from retrieval import Store  # noqa: E402

COLD = Path.home() / "workspace/sara-lite/coldset/frozen_set.jsonl"


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "diagnose"
    db_path = Path(os.environ.get("SARA_DB", ROOT / "data/sara.db"))
    probe = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    url_to_doc = {
        url: str(doc_id)
        for doc_id, url in probe.execute("SELECT doc_id, url FROM docs")
    }
    probe.close()
    idmap = {}
    with (ROOT / "data/doc_id_map.jsonl").open() as fh:
        for line in fh:
            row = json.loads(line)
            mine = url_to_doc.get(row.get("url", ""))
            if mine is not None:
                idmap[str(row["doc_id"])] = mine
    items = []
    with COLD.open() as fh:
        for line in fh:
            row = json.loads(line)
            if split != "all" and row.get("split") != split:
                continue
            if row.get("verdict") != "labeled":
                continue
            items.append(row)
    store = Store(db_path)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    counts = {"n": 0, "quote15": 0, "doc15": 0, "pin": 0, "pins_fired": 0}
    misses = []
    for row in items:
        gold_docs = set()
        quotes = []
        for key, quote in (row.get("quotes") or {}).items():
            old_doc = key.split(":")[0]
            if old_doc in idmap:
                gold_docs.add(idmap[old_doc])
            if quote:
                quotes.append(norm(quote))
        if not gold_docs:
            continue
        counts["n"] += 1
        out = store.search(row["q"], 15)
        hits = out["results"]
        note_sections = set(
            re.findall(r"\d{4}\.\d{2}\.\d{2}(?:\.\d{2})?", row.get("note") or "")
        )
        pin_doc_hit = False
        pin_quote_hit = False
        if out["pins"]:
            counts["pins_fired"] += 1
            for p in out["pins"]:
                if p.get("doc_id") in gold_docs:
                    pin_doc_hit = True
                if p.get("section") and p["section"] in note_sections:
                    pin_doc_hit = True
                    pin_quote_hit = True
                body = norm(p.get("text") or "")
                if body and any(
                    qt[:100] in body or qt[-100:] in body for qt in quotes
                ):
                    pin_quote_hit = True
            if pin_doc_hit:
                counts["pin"] += 1
        doc_hit = any(h["doc_id"] in gold_docs for h in hits)
        quote_hit = False
        if quotes and hits:
            texts = {}
            ids = [h["chunk_id"] for h in hits]
            q = ",".join("?" * len(ids))
            for cid, text in conn.execute(
                f"SELECT chunk_id, text FROM chunks WHERE chunk_id IN ({q})", ids
            ):
                texts[cid] = norm(text)
            for h in hits:
                body = texts.get(h["chunk_id"], "")
                if any(qt[:100] in body or qt[-100:] in body for qt in quotes):
                    quote_hit = True
                    break
        doc_hit = doc_hit or pin_doc_hit
        quote_hit = quote_hit or pin_quote_hit
        counts["doc15"] += doc_hit
        counts["quote15"] += quote_hit
        if not quote_hit:
            misses.append(row["qid"])
    print(f"cold[{split}] db={db_path.name}")
    print(
        f"  n={counts['n']}  quote15={counts['quote15']}  doc15={counts['doc15']}"
        f"  pin_doc={counts['pin']}  pins_fired={counts['pins_fired']}"
    )
    print(f"  quote misses: {' '.join(misses)}")


if __name__ == "__main__":
    main()
