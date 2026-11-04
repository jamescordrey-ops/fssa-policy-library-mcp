"""The named current-standard figures (Phase 2, Task 1).

The figures a member-facing answer depends on, each pinned to its
registry row with the program, value, effective date and date
provenance a reader of the IHCPPM v2 / DFR section text should find.
get_limits serves exactly this list (current first), and
phase2_figures.py checks every entry against the DB source text.

expect_date None means the source states no effective date for that
figure (date_note undated-in-source): the honest answer, not a gap.
"""
from __future__ import annotations

import re
import sqlite3

M, S = "medicaid", "snap_tanf"


def _n(fid, group, label, program, value, date, note):
    return {
        "figure_id": fid, "group": group, "label": label,
        "program": program, "value": value, "expect_date": date,
        "expect_note": note,
    }


IS, PR, UN = "in-source", "period-row", "undated-in-source"

NAMED = [
    # --- Medicaid resource standards (IHCPPM 3005) -------------------
    _n("ihcppm:3005.10.00#s3~f1", "Medicaid resource standards",
       "Resource limit, aged/blind/disabled (MA A, MA B, MA D): applicant/member who is single or whose spouse is a community spouse",
       M, 2000.0, None, UN),
    _n("ihcppm:3005.10.00#s8~f2", "Medicaid resource standards",
       "Resource limit, aged/blind/disabled (MA A, MA B, MA D): applicant/member and spouse living together (spousal impoverishment rules not applying)",
       M, 3000.0, None, UN),
    _n("ihcppm:3005.10.00#s27~f1", "Medicaid resource standards",
       "Resource limit, MEDWorks (MADW, MADI): single applicant/member", M, 2000.0, None, UN),
    _n("ihcppm:3005.10.00#s28~f1", "Medicaid resource standards",
       "Resource limit, MEDWorks (MADW, MADI): applicant/member and spouse", M, 3000.0, None, UN),
    _n("ihcppm:3005.10.00#s23~f1", "Medicaid resource standards",
       "Parental resource limit for an applicant under 18: one parent (unmarried or separated)",
       M, 2000.0, "2014-06-01", IS),
    _n("ihcppm:3005.10.00#s24~f1", "Medicaid resource standards",
       "Parental resource limit for an applicant under 18: parents living together",
       M, 3000.0, "2014-06-01", IS),
    _n("ihcppm:3005.15.00#s2~f1", "Medicaid resource standards",
       "Resource limit, MA Q (Refugee Medical Assistance)", M, 1000.0, None, UN),
    _n("ihcppm:3005.25.00#s2~f1", "Medicaid resource standards",
       "Resource limit, Medicare Savings Programs (QMB, SLMB, QDW, QI): single",
       M, 9950.0, "2026-01-01", IS),
    _n("ihcppm:3005.25.00#s2~f2", "Medicaid resource standards",
       "Resource limit, Medicare Savings Programs (QMB, SLMB, QDW, QI): couple living together",
       M, 14910.0, "2026-01-01", IS),
    # --- Spousal impoverishment ---------------------------------------
    _n("ihcppm:3005.10.00#s31~f1", "Spousal impoverishment",
       "Community spouse resource allowance (CSRA) minimum: the state standard",
       M, 32532.0, "2026-01-01", IS),
    _n("ihcppm:3005.10.00#s32~f1", "Spousal impoverishment",
       "Community spouse resource allowance (CSRA) maximum: spousal share cap",
       M, 162660.0, "2026-01-01", IS),
    _n("ihcppm:3010.20.10#s13~f1", "Spousal impoverishment",
       "Minimum monthly maintenance needs allowance (MMMNA): Spousal Income Standard",
       M, 2705.0, "2026-07-01", IS),
    _n("ihcppm:3010.20.10#s14~f1", "Spousal impoverishment",
       "Shelter Standard (excess shelter allowance base)", M, 812.0, "2026-07-01", IS),
    _n("ihcppm:3010.20.10#s15~f1", "Spousal impoverishment",
       "Maximum Maintenance Standard (MMMNA cap)", M, 4067.0, "2026-01-01", IS),
    _n("ihcppm:3010.20.10#s17~f1", "Spousal impoverishment",
       "Family allocation standard (1/3 of the difference from this amount)",
       M, 2705.0, "2026-07-01", IS),
    _n("ihcppm:3005.10.05#s1~f1", "Spousal impoverishment",
       "Home equity limit for long-term care services", M, 752000.0, "2026-01-01", IS),
    # --- Transfer penalty, post-eligibility, waiver --------------------
    _n("ihcppm:3006.00.00#s1~f1", "Transfer penalty and post-eligibility",
       "Penalty-period divisor: average monthly private pay nursing facility rate (applications filed on and after the date)",
       M, 8027.0, "2026-07-01", IS),
    _n("ihcppm:3010.20.10#s6~f1", "Transfer penalty and post-eligibility",
       "Personal needs allowance (LTC facility residents)", M, 52.0, "2002-07-01", IS),
    _n("ihcppm:3010.20.15#s2~f1", "Transfer penalty and post-eligibility",
       "Special Income Level (SIL), HCBS waiver income standard", M, 2982.0, "2026-01-01", IS),
    # --- Burial (both contexts; cross-flagged) -------------------------
    _n("ihcppm:2635.10.10.05#s5~f1", "Burial funds (two contexts, both correct)",
       "Burial funds excluded in the resource assessment / spousal share (2635.10.10.05)",
       M, 2000.0, "2014-06-01", IS),
    _n("ihcppm:2635.10.10.10#s13~f1", "Burial funds (two contexts, both correct)",
       "Burial funds disregarded for institutionalized-spouse resource eligibility (2635.10.10.10)",
       M, 1500.0, None, UN),
    # --- Medicaid income standards -------------------------------------
    _n("ihcppm:3010.20.20#s12~f1", "Medicaid income standards",
       "MEDWorks income standard", M, 4655.0, "2026-03-01", IS),
    _n("ihcppm:3010.20.15#s3~f1", "Medicaid income standards",
       "Behavioral and Primary Healthcare Coordination (BPHC) income standard (300% FPL)",
       M, 3990.0, "2026-03-01", IS),
    _n("ihcppm:3046.00.00#s2~f1", "Medicaid income standards",
       "Substantial Gainful Activity (SGA) amount", M, 1690.0, "2026-01-01", IS),
    _n("ihcppm:3041.00.00#s1~f1", "Medicaid income standards",
       "Medicare Part D benchmark premium", M, 38.44, "2026-01-01", IS),
    _n("ihcppm:3010.35.05#s3~f1", "Medicaid income standards",
       "QMB (MA L) net income standard, AG size 1", M, 1995.0, "2026-03-01", IS),
    _n("ihcppm:3010.35.05#s3~f3", "Medicaid income standards",
       "QMB (MA L) net income standard, AG size 2", M, 2705.0, "2026-03-01", IS),
    _n("ihcppm:3010.35.10#s3~f1", "Medicaid income standards",
       "SLMB net income standard, AG size 1", M, 2261.0, "2026-03-01", IS),
    _n("ihcppm:3010.35.10#s3~f3", "Medicaid income standards",
       "SLMB net income standard, AG size 2", M, 3066.0, "2026-03-01", IS),
    _n("ihcppm:3010.35.20#s3~f1", "Medicaid income standards",
       "QI (MA I) net income standard, AG size 1", M, 2461.0, "2026-03-01", IS),
    _n("ihcppm:3010.35.20#s3~f3", "Medicaid income standards",
       "QI (MA I) net income standard, AG size 2", M, 3337.0, "2026-03-01", IS),
    # --- SNAP (DFR) ----------------------------------------------------
    _n("dfr:3005.05.00#s1~f1", "SNAP resource limits",
       "SNAP resource limit, AG without an elderly or disabled member", S, 3000.0, "2024-10-01", IS),
    _n("dfr:3005.05.00#s2~f1", "SNAP resource limits",
       "SNAP resource limit, AG with a member 65+ or blind/disabled", S, 4750.0, "2026-10-01", IS),
    _n("dfr:2015.20.05#s4~f1", "SNAP resource limits",
       "SNAP substantial lottery/gambling winnings reporting threshold", S, 4750.0, "2026-10-01", IS),
]

# Where each named figure's superseded values live, when not in its own
# sentence. "passage:" = a registry sentence id, "section:" = all
# historical rows of that section, otherwise an exact figure id.
HISTORY = {
    "ihcppm:3005.10.05#s1~f1": ["section:ihcppm:3005.10.05"],
    "ihcppm:3006.00.00#s1~f1": ["passage:ihcppm:3006.00.00#s4",
                                "passage:ihcppm:3006.00.00#s6"],
    "ihcppm:2635.10.10.05#s5~f1": ["passage:ihcppm:2635.10.10.05#s7"],
    "dfr:3020.00.00#s7~f2": ["dfr:3020.00.00#s7~f1"],
    "dfr:3020.00.00#s7~f4": ["dfr:3020.00.00#s7~f3"],
    "dfr:3020.00.00#s7~f6": ["dfr:3020.00.00#s7~f5"],
    "dfr:3020.00.00#s7~f8": ["dfr:3020.00.00#s7~f7"],
}
# Column tables: the default same-sentence rule would mix columns.
NO_DEFAULT_HISTORY = {k for k in HISTORY if k.startswith("dfr:3020.00.00")}

_ALLOT = [("f1", 1, 306.0), ("f3", 2, 562.0), ("f5", 3, 808.0), ("f7", 4, 1023.0),
          ("f9", 5, 1217.0), ("f2", 6, 1463.0), ("f4", 7, 1616.0), ("f6", 8, 1841.0),
          ("f8", 9, 2066.0), ("f10", 10, 2291.0)]
for f, size, v in _ALLOT:
    NAMED.append(_n(f"dfr:3050.05.00#s1~{f}", "SNAP maximum allotments",
                    f"SNAP maximum monthly benefit, AG size {size}", S, v, "2026-10-01", IS))
NAMED.append(_n("dfr:3050.05.00#s1~f11", "SNAP maximum allotments",
                "SNAP maximum benefit, each additional member (members 11-17)", S, 225.0, "2026-10-01", IS))
NAMED.append(_n("dfr:3050.05.00#s1~f12", "SNAP maximum allotments",
                "SNAP maximum benefit, members 18 and over (MAX)", S, 3887.0, "2026-10-01", IS))
NAMED.append(_n("dfr:3445.40.00#s5~f1", "SNAP maximum allotments",
                "SNAP minimum benefit, eligible one- or two-person AGs (ongoing months)", S, 25.0, "2026-10-01", IS))

_INC = [(1, "f1", 1729.0, "f2", 1330.0), (2, "f5", 2345.0, "f6", 1804.0),
        (3, "f9", 2960.0, "f10", 2277.0), (4, "f13", 3575.0, "f14", 2750.0),
        (5, "f17", 4191.0, "f18", 3224.0), (6, "f3", 4806.0, "f4", 3697.0),
        (7, "f7", 5421.0, "f8", 4170.0), (8, "f11", 6037.0, "f12", 4644.0),
        (9, "f15", 6653.0, "f16", 5118.0), (10, "f19", 7269.0, "f20", 5592.0)]
for size, gf, gv, nf, nv in _INC:
    NAMED.append(_n(f"dfr:3010.05.00#s6~{gf}", "SNAP income standards",
                    f"SNAP maximum gross monthly income (130% FPG), AG size {size}", S, gv, "2026-10-01", IS))
    NAMED.append(_n(f"dfr:3010.05.00#s6~{nf}", "SNAP income standards",
                    f"SNAP maximum net monthly income (100% FPG), AG size {size}", S, nv, "2026-10-01", IS))
NAMED.append(_n("dfr:3010.05.00#s6~f21", "SNAP income standards",
                "SNAP gross income standard, each additional member", S, 616.0, "2026-10-01", IS))
NAMED.append(_n("dfr:3010.05.00#s6~f22", "SNAP income standards",
                "SNAP net income standard, each additional member", S, 474.0, "2026-10-01", IS))

for f, lab, v in [("f1", "1 member", 217.0), ("f2", "2 members", 217.0),
                  ("f3", "3 members", 217.0), ("f4", "4 members", 229.0),
                  ("f5", "5 members", 268.0), ("f6", "6 members or more", 308.0)]:
    NAMED.append(_n(f"dfr:3025.10.00#s4~{f}", "SNAP deductions and utility standards",
                    f"SNAP standard deduction, {lab}", S, v, "2026-10-01", IS))
NAMED.append(_n("dfr:3025.15.00#s1~f1", "SNAP deductions and utility standards",
                "SNAP maximum excess shelter deduction (AG without elderly/disabled member)", S, 769.0, "2026-10-01", IS))
for f, lab, v in [("f2", "Heating and cooling (SUA 1)", 504.0),
                  ("f4", "Non-heating and cooling (SUA 2)", 293.0),
                  ("f6", "Single utility (SUA 3)", 65.0),
                  ("f8", "Telephone (SUA 4)", 38.0)]:
    NAMED.append(_n(f"dfr:3020.00.00#s7~{f}", "SNAP deductions and utility standards",
                    f"SNAP standard utility allowance: {lab}", S, v, "2026-10-01", IS))


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def _digits(fig: str) -> str:
    return re.sub(r"[^\d.]", "", fig or "").rstrip(".")


def check_named(conn: sqlite3.Connection, results: dict[str, dict]) -> list[dict]:
    """Check every named figure against its DB row and v2 source text.

    results: figure_dates.apply_dating() output (holds the verbatim v2
    source sentence each row was dated from).
    """
    cols = ("figure_id", "figure", "value", "program", "section", "title",
            "effective_date", "date_note", "date_precision", "period_end",
            "superseded", "date_evidence", "source_url", "sentence", "cross_flag")
    out = []
    for n in NAMED:
        row = conn.execute(
            f"SELECT {', '.join(cols)} FROM figures WHERE figure_id = ?",
            (n["figure_id"],),
        ).fetchone()
        rec = dict(n)
        if row is None:
            rec.update(ok=False, problems=["row missing"])
            out.append(rec)
            continue
        r = dict(zip(cols, row))
        manual = n["figure_id"].split(":", 1)[0]
        sec = conn.execute(
            "SELECT text FROM sections WHERE manual_id = ? AND section = ?",
            (manual, r["section"]),
        ).fetchone()
        sec_norm = _norm(sec[0]) if sec else ""
        res = results.get(n["figure_id"], {})
        problems = []
        if r["program"] != n["program"]:
            problems.append(f"program {r['program']} != {n['program']}")
        if r["value"] is None or abs(float(r["value"]) - n["value"]) > 0.005:
            problems.append(f"value {r['value']} != {n['value']}")
        if r["effective_date"] != n["expect_date"]:
            problems.append(f"effective_date {r['effective_date']} != {n['expect_date']}")
        if r["date_note"] != n["expect_note"]:
            problems.append(f"date_note {r['date_note']} != {n['expect_note']}")
        sent = _norm(res.get("source_sentence") or "")
        if not sent or sent not in sec_norm:
            problems.append("source sentence is not verbatim v2 section text")
        if _digits(r["figure"]) and _digits(r["figure"]) not in re.sub(r"[,\s]", "", sent).replace("$", ""):
            # PNA: the v2 text reads '$525' (footnote 5 fused); accept it.
            if not (n["figure_id"] == "ihcppm:3010.20.10#s6~f1" and "$525" in sent):
                problems.append("figure not in its source sentence")
        dating = _dating_sentence(sec_norm, r, sent)
        if r["date_note"] == "in-source" and dating is None:
            problems.append("dating sentence not found verbatim in v2 text")
        rec.update(
            ok=not problems, problems=problems, figure=r["figure"],
            section=r["section"], title=r["title"],
            effective_date=r["effective_date"], date_note=r["date_note"],
            period_end=r["period_end"], superseded=r["superseded"],
            date_evidence=r["date_evidence"], source_url=r["source_url"],
            source_sentence=sent, dating_sentence=dating,
            cross_flag=r["cross_flag"], basis=res.get("basis"),
        )
        out.append(rec)
    return out


def _dating_sentence(sec_norm: str, r: dict, source_sentence: str = "") -> str | None:
    """The verbatim v2 sentence that states the date (in-source rows)."""
    if r["date_note"] != "in-source":
        return None
    ev = r["date_evidence"] or ""
    quotes = re.findall(r"'(.{8,}?)'(?=\s|$|\)|;)", ev) or [ev]
    for q in quotes:
        probe = _norm(q)
        for cut in (probe, probe.strip(" .;"), probe[:80], probe[-60:]):
            cut = cut.strip()
            if len(cut) >= 8 and cut in sec_norm:
                i = sec_norm.find(cut)
                k = sec_norm.rfind(". ", 0, i)
                lo = k + 2 if k >= 0 else 0
                hi = sec_norm.find(". ", i + len(cut))
                return sec_norm[lo:(hi + 1 if hi > 0 else len(sec_norm))]
    # Re-flowed table header: the date tokens are in the v2 block itself.
    toks = re.findall(r"\d{1,2}/\d{1,2}/\d{2,4}|[A-Z][a-z]+ \d{1,2}, \d{4}", ev)
    if toks and source_sentence and all(t in source_sentence for t in toks):
        return source_sentence
    return None
