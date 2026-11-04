"""Server-side question expansion: plain words -> the book's vocabulary.

Deterministic and table-driven (no inference). Distilled from
term_sheet.py and the proven trial rewrites. Appends manual vocabulary
for any plain-language trigger found in the question, so clients that
never rewrite still search in the book's words.
"""
from __future__ import annotations

import re

# (trigger phrase, manual terms to append). Longer triggers win.
TRIGGERS: list[tuple[str, str]] = [
    ("food stamps", "SNAP categorical eligibility assistance group"),
    ("life insurance", "cash surrender value face value"),
    ("nursing home", "institutionalized long term care post-eligibility"),
    ("bank account", "savings checking account funds owned available"),
    ("child support", "unearned income MAGI"),
    ("help at home", "HCBS waiver home community based services attendant care"),
    ("burial", "burial funds exclusion funeral trust plots"),
    ("funeral", "burial funds exclusion funeral trust"),
    ("farmland", "real property rental income essential self-support"),
    ("land", "real property equity value"),
    ("property", "real property equity value resource"),
    ("house", "homestead residence equity value"),
    ("car", "automobile vehicle exclusion equity"),
    ("vehicle", "automobile exclusion equity"),
    ("inherit", "inheritance lump sum income month received"),
    ("casino", "gambling winnings lump sum income month received"),
    ("lottery", "winnings lump sum income month received"),
    ("won", "winnings lump sum income"),
    ("gift", "contributions unearned income"),
    ("sends me", "contribution unearned income regular"),
    ("gives me money", "contribution unearned income"),
    ("pension", "unearned income retirement benefits"),
    ("rent", "rental income unearned"),
    ("sold", "sale conversion proceeds resource"),
    ("sell", "sale conversion proceeds resource"),
    ("college", "student higher education eligibility"),
    ("student", "student higher education eligibility"),
    ("renewal", "redetermination renewal reinstatement"),
    ("renew", "redetermination reinstatement"),
    ("redetermination", "renewal reinstatement"),
    ("interview", "appointment redetermination"),
    ("appeal", "fair hearing adverse action"),
    ("denied", "adverse action notice appeal"),
    ("wife", "spouse"),
    ("husband", "spouse"),
    ("married", "spouse deeming"),
    ("trust", "trust availability resource"),
    ("savings", "countable resources account"),
    ("check", "income payment"),
    ("job", "earned income wages employment"),
    ("work", "earned income employment"),
    ("doordash", "self-employment net earnings"),
    ("uber", "self-employment net earnings"),
    ("gig", "self-employment net earnings"),
    ("cash", "income"),
    ("veteran", "veterans benefits unearned income"),
]

MAX_ADDED_TOKENS = 14


def expand(query: str) -> tuple[str, list[str]]:
    """Return (expanded_query, added_terms)."""
    low = " " + query.lower() + " "
    have = set(re.findall(r"[a-z0-9]+", query.lower()))
    added: list[str] = []
    added_set: set[str] = set()
    for trig, terms in sorted(TRIGGERS, key=lambda t: -len(t[0])):
        if f" {trig} " not in low and not low.strip().startswith(trig) \
                and trig not in query.lower():
            continue
        for tok in terms.split():
            if tok.lower() not in have and tok.lower() not in added_set \
                    and len(added) < MAX_ADDED_TOKENS:
                added.append(tok)
                added_set.add(tok.lower())
    if not added:
        return query, []
    return query + " " + " ".join(added), added
