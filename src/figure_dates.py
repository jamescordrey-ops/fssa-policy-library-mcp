"""Effective-date provenance for the figures table (Phase 2).

Every figure row is dated from its own source text, never by a
blanket rule:

* ``in-source``          the sentence (or its table caption, or an
                         immediately following "This amount is in
                         effect ..." sentence) states the date the
                         figure took effect.
* ``period-row``         the figure is a row/entry of a historical
                         table or list and carries that row's own
                         period (start, and end when the source gives
                         one).
* ``undated-in-source``  we checked the source text and it states no
                         effective date for this figure. NULL
                         effective_date plus this mark means "checked,
                         the source gives no date", as opposed to a NULL
                         date_note, which means "not yet repaired".

The same engine runs from ``phase2_figures.py`` (repairing a copy of
the Phase 1 DB) and from ``build_index.py`` (future builds), so the
marks survive rebuilds.

Extra columns written next to effective_date:
  date_note       one of the three values above
  date_precision  day | month | year (how precise the source date is)
  period_end      last day of the period, when the source states one
  superseded      1 when the source itself shows the figure was replaced
                  (history list entry, ended period, "prior to" value)
  date_evidence   the exact source phrase that dates the figure, or the
                  reason it is undated
  program_detail  the registry's sub-program list (ssa-poms, medicare,
                  cms-manual, medicaid, snap, tanf_cash, ...)
  cross_flag      human note linking figures that legitimately differ
                  by context (e.g. the two burial amounts)
"""
from __future__ import annotations

import calendar
import re
import sqlite3
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace
from datetime import date

IN_SOURCE = "in-source"
PERIOD_ROW = "period-row"
UNDATED = "undated-in-source"

NEW_COLUMNS = (
    ("date_note", "TEXT"),
    ("date_precision", "TEXT"),
    ("period_end", "TEXT"),
    ("superseded", "INTEGER DEFAULT 0"),
    ("date_evidence", "TEXT"),
    ("program_detail", "TEXT"),
    ("cross_flag", "TEXT"),
)

# --------------------------------------------------------------------
# Date mentions
# --------------------------------------------------------------------
_MONTHS = {
    m.lower(): i
    for i, m in enumerate(calendar.month_name)
    if m
}
_MONTHS.update(
    {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}
)
_MONTHS["sept"] = 9
_MON_RE = (
    r"(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|"
    r"Oct|Nov|Dec)\.?"
)
_NUM_DATE = re.compile(
    r"(?<![\d/.\-])(\d{1,2})\s?[/\-]\s?(\d{1,2})\s?[/\-]\s?(\d{4}|\d{2})(?![\d/])"
)
_TEXT_DATE = re.compile(
    r"\b(" + _MON_RE + r")\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b",
    re.IGNORECASE,
)
_MONTH_YEAR = re.compile(
    r"\b(" + _MON_RE + r")\s+(?:of\s+)?(\d{4})\b", re.IGNORECASE
)
_NUM_MONTH_YEAR = re.compile(r"(?<![\d/.\-])(\d{1,2})/((?:19|20)\d{2})(?![\d/])")
# "CY 2018", "calendar year 2026", "CY 2009 and 2010", "CY 2009 through
# 2011", and (Phase 2 fix, class 2b) the list "CY 2009, 2010, and 2011":
# group 2 holds every later year of the list or span.
_CY_YEAR = re.compile(
    r"\b(?:CY|calendar\s+years?)\s+((?:19|20)\d{2})"
    r"((?:\s*,\s*(?:and\s+)?(?:19|20)\d{2}(?![\d,.]\d)"
    r"|\s*,?\s*(?:and|through|-|–)\s*(?:19|20)\d{2}(?![\d,.]\d))*)",
    re.IGNORECASE,
)
_YEAR_TOKEN = re.compile(r"(?:19|20)\d{2}")
_EACH_YEAR_UNTIL = re.compile(
    r"\s*\(\s*and\s+each\s+(?:calendar\s+)?year\s+(until|through)\s+((?:19|20)\d{2})",
    re.IGNORECASE,
)
_ADOPTED_IN = re.compile(
    r"\b(?:finalized|adopted|established|promulgated|implemented)\s+(?:in|for)\s*$",
    re.IGNORECASE,
)
_BARE_YEAR = re.compile(r"(?<![\d$.,/\-])((?:19[5-9]|20[0-4])\d)(?![\d,.]\d|%|/)")

# Statute / regulation citations that look like dates ("405 IAC 2-3-17").
_CITATION_LEFT = re.compile(
    r"(?:IAC|IC|CFR|C\.F\.R\.|U\.S\.C\.|USC|§|Section|Sec\.|P\.L\.|Pub\. L\.|"
    r"Dockets?|Form|No\.)\s*$",
    re.IGNORECASE,
)

# Left-context cues that make a date the figure's effective date.
_EFF_CUE = re.compile(
    r"(?:\beffective(?:\s+date(?:\s+of)?)?|\beffectives|\beff\.?|"
    r"\bin\s+effect(?:\s+(?:for|on|as\s+of|beginning|from))?"
    r"(?:\s+applications\s+filed)?(?:\s+on\s+(?:and|or)\s+after)?|"
    r"\bas\s+of|\bbeginning(?:\s+(?:with|on|in))?|"
    r"\bstarting(?:\s+(?:with|on|in))?|\bupon|"
    r"\bapplications\s+filed(?:\s+on\s+(?:and|or)\s+after)?|"
    r"\bfiled\s+on\s+(?:and|or)\s+after)"
    r"\s*[,:]?\s*(?:the\s+)?$",
    re.IGNORECASE,
)
_PRIOR_CUE = re.compile(
    r"(?:\bprior\s+to|\bbefore|\bearlier\s+than|\beffective\s+before)\s*$",
    re.IGNORECASE,
)
_UNTIL_CUE = re.compile(
    r"(?:\buntil|\bthrough|\bthru|\bending|\bended|\bexpires?)\s*$",
    re.IGNORECASE,
)
_FROM_CUE = re.compile(r"\bfrom\s*$", re.IGNORECASE)
# "2000 and earlier $ 400": the row's period ends with that year.
_OPEN_START_AFTER = re.compile(r"\s*(?:and|or)\s+(?:earlier|before|prior)\b", re.IGNORECASE)
# Phase 2 fix, class 1b: "effective April 19, 2022, or later through
# October 19, 2023" is still one stated period; the open-start qualifier
# ("or later", "and after") does not break the range.
_RANGE_JOIN = re.compile(
    r"^\s*,?\s*(?:(?:or|and)\s+(?:later|after|thereafter)\s*,?\s*)?"
    r"(?:through|thru|to|until|-|–)\s*",
    re.IGNORECASE,
)

# Masked spans: revision/issue headers and page chrome, which carry
# document revision dates, not figure effective dates.
_MASKS = (
    re.compile(r"\(\s*Rev\.?[^)]{0,160}\)", re.IGNORECASE),
    re.compile(r"\bRev\.\s*\d+[^)]{0,120}?(?:Implementation(?:\s+Date)?:?\s*\S+)", re.IGNORECASE),
    re.compile(r"Effective\s+Dates?:\s*[\d/\-]+\s*-\s*(?:Present|[\d/\-]+)", re.IGNORECASE),
    re.compile(r"\b(?:Issued|Implementation(?:\s+Date)?|Effective\s+Date)\s*:\s*[\d/\-\s]{6,12}", re.IGNORECASE),
    re.compile(r"-\s*\d{2}/\d{2}/\d{4}\s+Skip to content", re.IGNORECASE),
    re.compile(r"\bTN\s+\d+\s*\(\d{2}-\d{2}\)"),
)


@dataclass
class Mention:
    start: int
    end: int
    iso: str
    precision: str
    role: str = "other"  # eff | range | prior | until | bare | other
    end_iso: str | None = None
    cue: str = ""
    year_only: bool = False
    calendar: bool = False  # a calendar-year period ("CY 2018")

    def evidence(self, text: str) -> str:
        lo = max(0, self.start - len(self.cue) - 2)
        return _clean(text[lo:self.end])


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _year(y: str) -> int:
    v = int(y)
    if len(y) == 2:
        return 2000 + v if v <= 50 else 1900 + v
    return v


def _valid(y: int, m: int, d: int) -> bool:
    if not (1950 <= y <= 2049 and 1 <= m <= 12):
        return False
    return 1 <= d <= calendar.monthrange(y, m)[1]


def _last_day(iso: str, precision: str) -> str:
    y, m, _d = (int(x) for x in iso.split("-"))
    if precision == "year":
        return f"{y:04d}-12-31"
    if precision == "month":
        return f"{y:04d}-{m:02d}-{calendar.monthrange(y, m)[1]:02d}"
    return iso


def mask_text(text: str) -> str:
    """Blank out revision headers and page chrome, keeping offsets."""
    out = text
    for pat in _MASKS:
        out = pat.sub(lambda m: " " * (m.end() - m.start()), out)
    return out


def find_dates(text: str, allow_bare_years: bool = False) -> list[Mention]:
    """All calendar dates in text, with precision; roles assigned later."""
    found: list[Mention] = []
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= x or a >= y for x, y in taken)

    for m in _TEXT_DATE.finditer(text):
        mon = _MONTHS.get(m.group(1).lower().rstrip("."))
        y, d = int(m.group(3)), int(m.group(2))
        if mon and _valid(y, mon, d):
            found.append(Mention(m.start(), m.end(), f"{y:04d}-{mon:02d}-{d:02d}", "day"))
            taken.append((m.start(), m.end()))
    for m in _NUM_DATE.finditer(text):
        if not free(m.start(), m.end()):
            continue
        if _CITATION_LEFT.search(text[max(0, m.start() - 14):m.start()]):
            continue
        mo, d, y = int(m.group(1)), int(m.group(2)), _year(m.group(3))
        if _valid(y, mo, d):
            found.append(Mention(m.start(), m.end(), f"{y:04d}-{mo:02d}-{d:02d}", "day"))
            taken.append((m.start(), m.end()))
    for m in _MONTH_YEAR.finditer(text):
        if not free(m.start(), m.end()):
            continue
        mon = _MONTHS.get(m.group(1).lower().rstrip("."))
        y = int(m.group(2))
        # "May" alone is too often a verb ("may 2026"? rare) - require
        # a capital M for May.
        if m.group(1).startswith("may"):
            continue
        if mon and _valid(y, mon, 1):
            found.append(Mention(m.start(), m.end(), f"{y:04d}-{mon:02d}-01", "month"))
            taken.append((m.start(), m.end()))
    for m in _NUM_MONTH_YEAR.finditer(text):
        if not free(m.start(), m.end()):
            continue
        mo, y = int(m.group(1)), int(m.group(2))
        if _valid(y, mo, 1):
            found.append(Mention(m.start(), m.end(), f"{y:04d}-{mo:02d}-01", "month"))
            taken.append((m.start(), m.end()))
    for m in _CY_YEAR.finditer(text):
        if not free(m.start(), m.end()):
            continue
        y = int(m.group(1))
        left = text[max(0, m.start() - 30):m.start()]
        right = text[m.end():m.end() + 40]
        cued = re.search(r"\b(?:for|in|during|effective|beginning)\s*$", left, re.IGNORECASE)
        rule_ref = re.match(r"\s*(?:[A-Z]{2,6}\s+){0,3}(?:final|proposed|interim)\b", right, re.IGNORECASE)
        mt = Mention(m.start(), m.end(), f"{y:04d}-01-01", "year", year_only=True)
        later = [int(t) for t in _YEAR_TOKEN.findall(m.group(2) or "")]
        seq = [y] + later
        # A span or list runs to its last year when the years ascend;
        # otherwise only the first year is read (never a guessed span).
        end_y = seq[-1] if all(a < b for a, b in zip(seq, seq[1:])) else y
        # "For CY 2021 (and each calendar year until 2028 ...)": the
        # stated span continues to the year before 2028.
        more = _EACH_YEAR_UNTIL.match(text, m.end())
        if more and int(more.group(2)) > end_y:
            end_y = int(more.group(2)) - (1 if more.group(1).lower() == "until" else 0)
        mt.end_iso = f"{end_y:04d}-12-31"
        mt.cue = _clean(m.group(0).split()[0]) if not cued else _clean(cued.group(0)) + " CY"
        mt.role = "cy" if (cued and not rule_ref) else "other"
        mt.calendar = True
        if mt.role == "cy" and _ADOPTED_IN.search(left):
            # "the 5 percent cap ... finalized in CY 2023": the year a
            # policy was adopted is when it starts, not a one-year period.
            mt.role, mt.end_iso = "eff", None
            mt.cue = _clean(_ADOPTED_IN.search(left).group(0))
        found.append(mt)
        taken.append((m.start(), m.end()))
    if allow_bare_years:
        for m in _BARE_YEAR.finditer(text):
            if not free(m.start(), m.end()):
                continue
            y = int(m.group(1))
            found.append(
                Mention(m.start(), m.end(), f"{y:04d}-01-01", "year", role="bare", year_only=True)
            )
            taken.append((m.start(), m.end()))
    found.sort(key=lambda x: x.start)
    return _assign_roles(text, found)


def _assign_roles(text: str, found: list[Mention]) -> list[Mention]:
    out: list[Mention] = []
    i = 0
    while i < len(found):
        cur = found[i]
        if cur.role in ("range", "cy") or cur.calendar:
            if cur.role == "cy":
                cur.role = "range"
            out.append(cur)
            i += 1
            continue
        left = text[max(0, cur.start - 70):cur.start]
        # Range: D1 through D2 (both explicit).
        if i + 1 < len(found):
            nxt = found[i + 1]
            gap = text[cur.end:nxt.start]
            if _RANGE_JOIN.fullmatch(gap + " ") or _RANGE_JOIN.fullmatch(gap):
                if nxt.iso >= cur.iso and not nxt.year_only == (not cur.year_only):
                    cur.role = "range"
                    cur.end_iso = _last_day(nxt.iso, nxt.precision)
                    cur.end = nxt.end
                    m = _EFF_CUE.search(left) or _FROM_CUE.search(left)
                    cur.cue = _clean(m.group(0)) if m else ""
                    out.append(cur)
                    i += 2
                    continue
        if cur.role == "bare":
            out.append(cur)
            i += 1
            continue
        m = _PRIOR_CUE.search(left)
        if m:
            cur.role, cur.cue = "prior", _clean(m.group(0))
        elif (m := _EFF_CUE.search(left)) is not None:
            cur.role, cur.cue = "eff", _clean(m.group(0))
        elif (m := _UNTIL_CUE.search(left)) is not None:
            cur.role, cur.cue = "until", _clean(m.group(0))
        else:
            cur.role = "other"
        out.append(cur)
        i += 1
    return out


# --------------------------------------------------------------------
# Sentence structure
# --------------------------------------------------------------------
_ABBREV = re.compile(
    r"(?:\b(?:U\.S|P\.L|Sec|No|e\.g|i\.e|Mr|Mrs|Ms|Dr|St|vs|etc|Inc|Co|Pub|"
    r"Vol|Ch|Rev|Soc|Stat|seq|al|approx|Dept|Pt|pp|Jan|Feb|Mar|Apr|Jun|Jul|"
    r"Aug|Sep|Sept|Oct|Nov|Dec|[A-Z])|(?<![$\d,.])\b\d{1,2})\.$"
)
_LIST_MARK = re.compile(r"(?<=\S)\s+(?=(?:\d{1,2}|[a-hA-H])\.\s+[A-Z][a-z])")
_SPLIT = re.compile(r"(?<=[a-z0-9)\]\"”%’'])([.!?])(\d{1,3})?(\s+)(?=[A-Z(\[“\"])")


def sentence_bounds(text: str) -> list[tuple[int, int]]:
    """Split text into sentences; trailing footnote numbers stay left.

    Numbered/lettered list markers ("1. Earned income", "B. Policy")
    also start a new unit, so a heading never dates the next item.
    """
    out: list[tuple[int, int]] = []
    for a, b in _sentence_bounds(text):
        cuts = [m.end() for m in _LIST_MARK.finditer(text, a, b)]
        prev = a
        for c in cuts:
            if c > prev:
                out.append((prev, c))
            prev = c
        out.append((prev, b))
    return [(a, b) for a, b in out if b > a]


def _sentence_bounds(text: str) -> list[tuple[int, int]]:
    bounds, start = [], 0
    for m in _SPLIT.finditer(text):
        head = text[max(0, m.start() - 12):m.start() + 1]
        if _ABBREV.search(head):
            continue
        if m.group(2) and m.start() > 0 and text[m.start() - 1].isdigit():
            continue  # a decimal ("$38.44 (") is not a footnoted sentence end
        cut = m.end(2) if m.group(2) else m.end(1)
        bounds.append((start, cut))
        start = m.end()
    bounds.append((start, len(text)))
    return [(a, b) for a, b in bounds if b > a]


def paren_groups(text: str) -> list[int]:
    """Group id per character: 0 for the main clause, n>0 per paren."""
    gid = [0] * len(text)
    stack: list[int] = []
    counter = 0
    for i, ch in enumerate(text):
        if ch in "([":
            counter += 1
            stack.append(counter)
        gid[i] = stack[-1] if stack else 0
        if ch in ")]" and stack:
            stack.pop()
    return gid


_AMOUNT_RE = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?")


@dataclass
class Fig:
    figure_id: str
    start: int
    end: int
    kind: str
    figure: str
    value: float | None
    result: dict = field(default_factory=dict)


@dataclass
class Context:
    """Text around one registry sentence, as found in the DB source."""

    text: str                 # analysis text (registry rendering)
    source_sentence: str      # verbatim DB source text for the log
    prev_texts: list[str]     # preceding blocks/sentences (nearest last)
    next_texts: list[str]     # following blocks/sentences (nearest first)
    in_example: bool
    manual: str               # ihcppm | dfr | federal
    reading: str              # 'exact' | 'registry-rendering' | 'v2-block'
    example_spans: list = field(default_factory=list)  # (a, b) in text


# --------------------------------------------------------------------
# Dating rules
# --------------------------------------------------------------------
def _set(fig: Fig, note: str, iso: str | None, precision: str | None,
         evidence: str, basis: str, period_end: str | None = None,
         superseded: int = 0) -> None:
    if fig.result:
        return
    fig.result = {
        "date_note": note,
        "effective_date": iso,
        # Granularity of the governing date as written: the start, or,
        # for an end-only row (start not stated), its stated end.
        "date_precision": precision if (iso or period_end) else None,
        "period_end": period_end,
        "superseded": superseded,
        "date_evidence": evidence[:300],
        "basis": basis,
    }


def _usable(m: Mention) -> bool:
    return m.role in ("eff", "range")


def _between_has_figure(a: int, b: int, spans: list[tuple[int, int]],
                        own: tuple[int, int]) -> bool:
    lo, hi = min(a, b), max(a, b)
    for s, e in spans:
        if (s, e) == own:
            continue
        if s >= lo and e <= hi:
            return True
    return False


def _row_tables(text: str, figs: list[Fig], spans: list[tuple[int, int]],
                dates: list[Mention]) -> None:
    """Rows led by their own period: '1/2026 $2,073 $3,067 1/2025 ...'.

    A date token immediately followed (only amounts, N/A or column
    separators in between) by figures, repeated for at least two rows.
    Each figure takes the period of the row that leads it.
    """
    filler = re.compile(r"^[\s|:,*]*$")
    lead: list[Mention] = []
    # Phase 2 fix, class 2a: a row led by "before 1976" / "1/2000 and
    # earlier" states only the END of its period. Such a lead is kept
    # (so its amounts are not swallowed by the newer row above it) with
    # the end it states; its start is not stated.
    open_end: dict[int, tuple[str, int]] = {}  # lead start -> (end, evidence start)
    for d in dates:
        if d.role in ("until", "baseline"):
            continue
        left = text[max(0, d.start - 30):d.start]
        later = _OPEN_START_AFTER.match(text, d.end)
        after_at = later.end() if later else d.end
        if not re.match(r"[\s|:]*\$", text[after_at:after_at + 4]):
            continue
        prior = _PRIOR_CUE.search(left)
        if d.role == "prior" or prior:
            stop = date.fromordinal(date.fromisoformat(d.iso).toordinal() - 1).isoformat()
            ev_at = d.start - (len(left) - prior.start()) if prior else d.start
            open_end[d.start] = (stop, ev_at)
        elif later:
            open_end[d.start] = (d.end_iso or _last_day(d.iso, d.precision), d.start)
        lead.append(d)
    if len(lead) < 2:
        return
    head = text[:lead[0].start]
    has_header = re.search(
        r"\b(year|years|period|periods|effective|cy|calendar|beginning|"
        r"month\(s\)|for applications)\b", head, re.IGNORECASE
    )
    if not has_header and not all(d.role == "range" for d in lead):
        return
    # Phase 2 fix, class 1a: in a chart whose rows are calendar years
    # (header "Calendar Year", "for calendar year", or rows written
    # "calendar year 1977"), a row led by a bare year states that whole
    # calendar year: the period ends YYYY-12-31.
    calendar_rows = (any(d.calendar for d in lead)
                     or re.search(r"\b(?:calendar\s+years?|CY)\b", head, re.IGNORECASE))
    latest = max((d.iso for d in lead if d.start not in open_end), default="")
    for f in figs:
        if f.result or not f.figure.lstrip().startswith("$"):
            continue
        prev = [d for d in lead if d.end <= f.start]
        if not prev:
            continue
        d = prev[-1]
        between = text[d.end:f.start]
        if d.start in open_end:
            between = _OPEN_START_AFTER.sub("", between, count=1)
        between = _AMOUNT_RE.sub("", between).replace("N/A", "")
        if not filler.match(between):
            continue
        if d.start in open_end:
            stop, ev_at = open_end[d.start]
            _set(f, UNDATED, None, d.precision,
                 f"table row states only the end of its period (start not "
                 f"stated): '{_clean(text[ev_at:f.end])}'",
                 "table-row-open-start", period_end=stop, superseded=1)
            continue
        end = d.end_iso
        if end is None and calendar_rows and d.year_only and d.precision == "year":
            end = _last_day(d.iso, "year")
        sup = 1 if (_ended(end) or d.iso < latest) else 0
        _set(f, PERIOD_ROW, d.iso, d.precision, _clean(text[d.start:f.end]),
             "table-row", period_end=end, superseded=sup)


def _column_tables(text: str, figs: list[Fig], dates: list[Mention]) -> None:
    """Header dates name the columns; each row repeats one amount per column.

    e.g. 'FROM 5/1/2025 THROUGH 9/30/2026 AS OF 10/1/2026
          HEATING AND COOLING (SUA 1) $486 $504 ...'
    """
    money = [f for f in figs if f.figure.lstrip().startswith("$")]
    if len(money) < 4:
        return
    first_amt = min(f.start for f in money)
    header = [d for d in dates if d.end <= first_amt and _usable(d)]
    if len(header) < 2:
        return
    keys = [(d.iso, d.end_iso) for d in header]
    # Collapse a repeated header (two side-by-side copies of a table).
    period = len(keys)
    for p in range(1, len(keys)):
        if len(keys) % p == 0 and keys == keys[:p] * (len(keys) // p):
            period = p
            break
    cols = header[:period]
    if period < 2 or len({(c.iso, c.end_iso) for c in cols}) < 2:
        return
    # Rows: runs of consecutive amounts separated by row labels.
    runs: list[list[Fig]] = []
    cur: list[Fig] = []
    for f in sorted(money, key=lambda x: x.start):
        if cur:
            gap = text[cur[-1].end:f.start]
            if not re.fullmatch(r"[\s|]*", gap):
                runs.append(cur)
                cur = []
        cur.append(f)
    if cur:
        runs.append(cur)
    body = [r for r in runs if r[0].start > first_amt - 1]
    if not body or any(len(r) % period for r in body):
        return
    latest = max(c.iso for c in cols)
    for r in body:
        for i, f in enumerate(r):
            c = cols[i % period]
            ev = f"column header '{c.evidence(text)}'"
            if c.role == "range" or c.iso < latest:
                _set(f, PERIOD_ROW, c.iso, c.precision, ev, "column-header",
                     period_end=c.end_iso,
                     superseded=1 if (c.iso < latest or _ended(c.end_iso)) else 0)
            else:
                _set(f, IN_SOURCE, c.iso, c.precision, ev, "column-header")


_ADJ_AFTER = re.compile(r"^\s*,?\s*(?:effective|effectives|eff\.?)\s*$", re.IGNORECASE)
_ADJ_BEFORE = re.compile(
    r"^\s*(?:,\s*(?:(?:the\s+)?[A-Za-z]{2,12}\s+(?:is|was)\s+)?|"
    r"(?:the\s+[A-Za-z]{2,12}\s+)?(?:is|was)\s+)$",
    re.IGNORECASE,
)
_ADJ_RANGE = re.compile(r"^[\s|:]*$")


def _group_binding(text: str, figs: list[Fig], spans: list[tuple[int, int]],
                   dates: list[Mention], groups: list[int]) -> None:
    """Several dated values in one sentence: bind each figure to its date.

    1. Local adjacency wins: '$X effective D' or 'effective D, the SIL
       is $X' / 'D1 through D2 $X'. If both read, the clause direction
       decides.
    2. Otherwise the nearest date on the clause's side (amount-first or
       date-first clause) with no other figure in between.
    3. A fallback to the other side may not take a date that another
       figure already claimed (garbled entries stay undated).
    Parenthesised history lists ('($3,948 effective 1-1-25; ...)') are
    period rows of a superseded series.
    """
    main_has_eff = any(_usable(d) and groups[d.start] == 0 for d in dates)
    if (_tablelike(text, figs) and any(d.role in ("prior", "until") for d in dates)
            and not any(g for g in groups)):
        return

    def history_paren(g: int) -> bool:
        """A parenthesis that lists earlier values: it has its own
        effective-cued dates, or reads '(DATE was $X' / '(DATE, $X'."""
        if g == 0 or not main_has_eff:
            return False
        if any(_usable(d) and groups[d.start] == g for d in dates):
            return True
        first = next((d for d in dates if groups[d.start] == g), None)
        if first is None:
            return False
        open_at = text.rfind("(", 0, first.start)
        return (open_at >= 0 and not text[open_at + 1:first.start].strip()
                and re.match(r"\s*(?:,|was|were|is)?\s*\$", text[first.end:first.end + 12]) is not None)

    def cands(g: int) -> list[Mention]:
        out = []
        hp = history_paren(g)
        for d in dates:
            if groups[d.start] != g:
                continue
            if _usable(d) or (
                d.role in ("bare", "other") and hp and not d.year_only
            ):
                out.append(d)
        return out

    def direction(g: int, cs: list[Mention]) -> str:
        toks = sorted([("d", d.start) for d in cs]
                      + [("f", s) for s, _e in spans
                         if groups[min(s, len(groups) - 1)] == g],
                      key=lambda t: t[1])
        return "before" if toks and toks[0][0] == "d" else "after"

    plan: dict[int, tuple[Fig, Mention, str]] = {}
    claimed: set[int] = set()
    pending: list[tuple[Fig, list[Mention], str]] = []
    for f in figs:
        if f.result:
            continue
        g = groups[f.start] if f.start < len(groups) else 0
        cs = [d for d in cands(g) if not _crosses_rows(text, d.start, f.start)]
        if not cs:
            continue
        dirn = direction(g, cs)
        own = (f.start, f.end)
        nxt = [d for d in cs if d.start >= f.end]
        prv = [d for d in cs if d.end <= f.start]
        adj_a = nxt[0] if nxt and _strip_cue(text[f.end:nxt[0].start], nxt[0]) else None
        adj_b = None
        if prv:
            gap = text[prv[-1].end:f.start]
            if _ADJ_BEFORE.match(gap) or (prv[-1].role == "range" and _ADJ_RANGE.match(gap)):
                adj_b = prv[-1]
        if adj_a is not None and _between_has_figure(f.end, adj_a.start, spans, own):
            adj_a = None
        pick = None
        if adj_a is not None and adj_b is not None:
            pick = adj_b if dirn == "before" else adj_a
        else:
            pick = adj_a or adj_b
        if pick is not None:
            plan[id(f)] = (f, pick, "adjacent")
            claimed.add(pick.start)
            continue
        before = [d for d in prv if not _between_has_figure(d.end, f.start, spans, own)]
        after = [d for d in nxt if not _between_has_figure(f.end, d.start, spans, own)]
        primary = (before[-1:] if dirn == "before" else after[:1])
        if primary:
            plan[id(f)] = (f, primary[0], "nearest")
            claimed.add(primary[0].start)
        else:
            pending.append((f, (after[:1] if dirn == "before" else before[-1:]), dirn))
    for f, fb, _dirn in pending:
        if fb and fb[0].start not in claimed:
            plan[id(f)] = (f, fb[0], "fallback")
    for f, pick, how in plan.values():
        g = groups[f.start] if f.start < len(groups) else 0
        in_hist = g != 0 and main_has_eff
        lo = min(f.start, pick.start - (len(pick.cue) + 1 if pick.start < f.start else 0))
        ev = _clean(text[max(0, lo):max(f.end, pick.end)])
        if pick.role == "range":
            _set(f, PERIOD_ROW, pick.iso, pick.precision, ev, "period-range",
                 period_end=pick.end_iso, superseded=max(_ended(pick.end_iso), int(in_hist)))
        elif in_hist:
            _set(f, PERIOD_ROW, pick.iso, pick.precision, ev, "history-list",
                 superseded=1)
        else:
            _set(f, IN_SOURCE, pick.iso, pick.precision, ev, "sentence")


def _strip_cue(gap: str, d: Mention) -> bool:
    """True when the gap between a figure and date d is only a cue."""
    return bool(_ADJ_AFTER.match(gap))


_VALUE_NOUN = r"(?:limit|value|amount|standard|rate|age\s+limit|maximum)"
_OLD_AFTER = re.compile(
    r"^,?\s+(?:the\s+)?(?:[\w ]{0,30}?)" + _VALUE_NOUN + r"\s+(?:is|was|were)\b",
    re.IGNORECASE,
)
_OLD_AFTER_SHORT = re.compile(r"^,?\s+(?:is|was|were)\b", re.IGNORECASE)
_NOUN_BEFORE = re.compile(_VALUE_NOUN + r"\s+prior\s+to\s*$", re.IGNORECASE)


def _old_value(text: str, figs: list[Fig], dates: list[Mention]) -> tuple[Mention, list[Fig]] | None:
    """'[prior to June 1, 2014, the limit is $1,500]' -> (date, old figs)."""
    for d in dates:
        if d.role != "prior" or not d.cue.lower().startswith("prior"):
            continue
        tail = text[d.end:d.end + 60]
        m = _OLD_AFTER.match(tail)
        if not m:
            head = text[max(0, d.start - 40):d.start]
            if _NOUN_BEFORE.search(head):
                m = _OLD_AFTER_SHORT.match(tail)
        if not m:
            continue
        stop = d.end + m.end()
        olds = [f for f in figs if f.end > d.end and f.start - stop < 25]
        if olds:
            return d, olds
    return None


def _prior_to_change(ctx: Context, figs: list[Fig], dates: list[Mention],
                     prev_figs_by_sentence: list[tuple[str, list[Fig]]]) -> None:
    hit = _old_value(ctx.text, figs, dates)
    if hit is None:
        return
    d, olds = hit
    end = (date.fromisoformat(d.iso).toordinal() - 1)
    end_iso = date.fromordinal(end).isoformat()
    ev = _clean(ctx.text[max(0, d.start - 40):min(len(ctx.text), d.end + 40)])
    for f in olds:
        _set(f, UNDATED, None, d.precision,
             f"superseded value; source gives only its end: '{ev}' "
             f"(start date not stated)", "prior-to-old", period_end=end_iso,
             superseded=1)
    kinds = {f.kind for f in olds}
    old_vals = {f.value for f in olds}
    # Same sentence: the current value named before the '[prior to' note.
    for f in figs:
        if f.result or f.kind not in kinds or f.value in old_vals:
            continue
        if f.end <= d.start and d.start - f.end <= 300:
            _set(f, IN_SOURCE, d.iso, d.precision,
                 f"current value since the change date; source: '{ev}'",
                 "prior-to-change")


def _anaphora(ctx: Context, figs: list[Fig]) -> None:
    """'... is $8,027.' + 'This amount is in effect for applications
    filed on and after July 1, 2026.'"""
    if not ctx.next_texts:
        return
    nxt = ctx.next_texts[0]
    if not re.match(
        r"\s*(?:This|These|That|The\s+above)\s+(?:amount|amounts|figure|figures|"
        r"rate|rates|standard|standards|limit|limits)\b[^.]{0,60}?\b(?:is|are)\s+"
        r"(?:in\s+effect|effective)\b",
        nxt, re.IGNORECASE,
    ):
        return
    if _AMOUNT_RE.search(nxt):
        return
    ds = [d for d in find_dates(mask_text(nxt)) if _usable(d)]
    if len(ds) != 1:
        return
    d = ds[0]
    for f in figs:
        if f.result:
            continue
        _set(f, IN_SOURCE, d.iso, d.precision, f"next sentence: '{_clean(nxt)[:200]}'",
             "next-sentence")


_CAPTION_WORDS = re.compile(
    r"\b(chart|table|following|below|standards?|amounts?|figures?|rates?|"
    r"limits?|values?|allowances?)\b", re.IGNORECASE
)


def _tablelike(text: str, figs: list[Fig]) -> bool:
    """Many dollar amounts and few words: a flattened table."""
    money = len(_AMOUNT_RE.findall(text))
    if money < 3:
        return False
    words = re.findall(r"[A-Za-z]{3,}", _AMOUNT_RE.sub(" ", text))
    return len(words) <= 6 * money + 12


def _caption(ctx: Context, figs: list[Fig]) -> None:
    """A table block dated by the caption block right above it."""
    if ctx.manual == "federal" or not _tablelike(ctx.text, figs):
        return
    if find_dates(mask_text(ctx.text)):
        return
    for back, prev in enumerate(reversed(ctx.prev_texts[-5:])):
        if _AMOUNT_RE.search(prev):
            return  # another table/amount sits between: stop
        ds = [d for d in find_dates(mask_text(prev)) if d.role != "other"]
        if not ds:
            continue
        usable = [d for d in ds if _usable(d)]
        if len(usable) != 1 or len(ds) != 1 or not _CAPTION_WORDS.search(prev):
            return
        d = usable[0]
        ev = f"caption: '{_clean(prev)[:200]}'"
        for f in figs:
            if f.result:
                continue
            if d.role == "range":
                _set(f, PERIOD_ROW, d.iso, d.precision, ev, "caption",
                     period_end=d.end_iso, superseded=_ended(d.end_iso))
            else:
                _set(f, IN_SOURCE, d.iso, d.precision, ev, "caption")
        return


def _pure_row(ctx: Context, figs: list[Fig]) -> None:
    """A sentence that is only 'DATE $AMOUNT' next to another such row."""
    pat = re.compile(r"^\s*(\S{6,10})\s+\$\s?[\d,]+(?:\.\d\d)?\s*$")
    m = pat.match(ctx.text)
    if not m:
        return
    neigh = (ctx.prev_texts[-1:] + ctx.next_texts[:1])
    if not any(pat.match(n) for n in neigh):
        return
    ds = find_dates(ctx.text)
    if len(ds) != 1:
        return
    d = ds[0]
    later = [n for n in ctx.next_texts[:12] if pat.match(n)]
    sup = 1 if later else 0
    for f in figs:
        _set(f, PERIOD_ROW, d.iso, d.precision, f"table row '{_clean(ctx.text)}'",
             "table-row", superseded=sup)


_WEAK_CUES = {"as", "beginning", "starting", "upon", "applications", "filed"}
_WEAK_GAP = re.compile(
    r"^[\s,(]*(?:amount\s+)?(?:or\s+(?:more|less)|per\s+(?:month|year|week)|a\s+month|monthly)?[\s,(]*(?:amount\s+)?(?:effective\s+)?$",
    re.IGNORECASE,
)
_ENDED = re.compile(
    r"\b(?:does|do|did|shall|will|would)\s+not\s+apply\b|\bno\s+longer\b|"
    r"\beliminated\b|\brepealed\b|\bwas\s+removed\b|\bdiscontinued\b",
    re.IGNORECASE,
)


def _single_date(ctx: Context, figs: list[Fig], dates: list[Mention],
                 groups: list[int]) -> None:
    """Returns True when the sentence has exactly one usable date and so
    belongs to this rule (no fallback binding afterwards)."""
    usable = [d for d in dates if _usable(d)]
    blocking = [d for d in dates if not _usable(d) and d.role not in ("bare", "baseline")]
    if not usable and len(blocking) == 1 and blocking[0].cue.lower() == "until":
        u = blocking[0]
        ev = u.evidence(ctx.text)
        for f in figs:
            if f.end <= u.start:
                _set(f, UNDATED, None, u.precision,
                     f"start date not stated; source says it applied '{ev}'",
                     "until", period_end=u.iso, superseded=1)
        return True
    # The same header date repeated over side-by-side table copies
    # counts once.
    distinct = {(d.iso, d.end_iso, d.role) for d in usable}
    if len(distinct) != 1 or blocking:
        return False
    d = usable[0]
    text = ctx.text
    first_fig = min((f.start for f in figs), default=0)
    if _tablelike(text, figs) and d.start > first_fig:
        return True  # a stray date inside a table is not its caption
    # A date in a parenthesis right after a figure ("$4750 or more
    # (amount effective as of 10/01/2026)") dates that figure only.
    g = groups[d.start]
    targets = figs
    if d.start > first_fig:
        # Not a sentence-initial date: only its own clause.
        lo = max(text.rfind(";", 0, d.start), text.rfind("•", 0, d.start))
        hi_c = [i for i in (text.find(";", d.end), text.find("•", d.end)) if i >= 0]
        hi = min(hi_c) if hi_c else len(text)
        targets = [f for f in figs if lo < f.start < hi]
        if re.search(r"\b(?:or|and)\s*,?\s*(?:effective|eff\.?|beginning|starting|as\s+of)\s*$",
                     text[max(0, d.start - 40):d.start], re.IGNORECASE):
            targets = [f for f in targets if f.start > d.end]
        if d.cue.lower().split()[0:1] and d.cue.lower().split()[0] in _WEAK_CUES:
            targets = [f for f in targets
                       if f.start > d.end or _WEAK_GAP.match(
                           text[f.end:d.start - len(d.cue)] if d.cue else "")]
    ended = _ENDED.search(text[max(0, min([d.start] + [f.start for f in targets]) - 80):
                               min(len(text), d.end + 80)])
    if g != 0:
        open_at = text.rfind("(", 0, d.start)
        inner = [f for f in figs if groups[min(f.start, len(groups) - 1)] == g]
        prior = [f for f in figs if f.end <= open_at and open_at - f.end <= 25]
        if not inner and prior:
            targets = [prior[-1]]
    if d.calendar:
        # A calendar-year label dates amounts and rates, not durations
        # or ages mentioned in the same sentence.
        targets = [f for f in targets if f.kind in ("dollar", "percent")]
    if re.match(r"\s*only\b", text[d.end:d.end + 10], re.IGNORECASE):
        # Phase 2 fix, class 2: "7.65% or 5.65% for calendar years 2011
        # and 2012 only" - a period restricted by "only" qualifies the
        # alternative next to it, not the other side of the "or".
        before_d = [f for f in targets if f.end <= d.start]
        if len(before_d) >= 2:
            near = before_d[-1]
            drop = {id(f) for f in before_d[:-1]
                    if re.search(r"\bor\b", text[f.end:near.start])}
            targets = [f for f in targets if id(f) not in drop]
    targets = [f for f in targets if not _crosses_rows(text, d.start, f.start)]
    ev = d.evidence(text)
    if ended and d.role != "range":
        stop = date.fromordinal(date.fromisoformat(d.iso).toordinal() - 1).isoformat()
        for f in targets:
            _set(f, UNDATED, None, d.precision,
                 f"source dates the END of this figure, not its start: "
                 f"'{_clean(ended.group(0))} ... {ev}'", "ended",
                 period_end=stop, superseded=1)
        return True
    for f in targets:
        if d.role == "range":
            _set(f, PERIOD_ROW, d.iso, d.precision, ev, "period-range",
                 period_end=d.end_iso, superseded=_ended(d.end_iso))
        else:
            _set(f, IN_SOURCE, d.iso, d.precision, ev, "sentence")
    return True


# --------------------------------------------------------------------
# Phase 2 fix, class 2: what a date phrase governs
# --------------------------------------------------------------------
# 2d. A comparison baseline: "a 5 percent cap on any decrease in ...
# wage index from the ESRD facility's final wage index in CY 2020".
# The date names the base the change is measured from, not the period
# of the figure.
_BASELINE_LEFT = re.compile(
    r"\b(?:decrease|increase|reduction|change|growth|drop|rise|decline|"
    r"difference)s?\b[^.;$%\d]{0,120}?\bfrom\s+(?:the|an?|its|their|each|that)\b"
    r"(?P<obj>[^.;$%\d]{0,80}?)\b(?:in|for|of)\s+$",
    re.IGNORECASE,
)
_START_WORDS = re.compile(r"\b(?:effective|beginning|starting|as\s+of|on\s+or\s+after)\b",
                          re.IGNORECASE)


def _mark_baselines(text: str, dates: list[Mention],
                    sents: list[tuple[int, int]]) -> None:
    for d in dates:
        if not _usable(d):
            continue
        a = max((s for s, _e in sents if s <= d.start), default=0)
        m = _BASELINE_LEFT.search(text[a:d.start])
        if m and not _START_WORDS.search(m.group("obj")):
            d.role = "baseline"


# 2e. A contrast clause: "..., rather than the original $6,500 being
# annually adjusted ...". The sentence's effective date governs the new
# rule, not the replaced amount it is contrasted with.
_CONTRAST_LEFT = re.compile(
    r"\b(?:rather\s+than|instead\s+of|in\s+place\s+of)"
    r"(?:\s+(?:the|an?|its|their))?"
    r"(?:\s+(?:original|previous|prior|old|former|existing))?\s*$",
    re.IGNORECASE,
)


# A date does not reach across table rows / contents entries. In the
# flattened POMS tables and subchapter contents pages each row ends with
# its own section reference ("SI 01130.150", "SI DEN01130.150"); two or
# more such references between a date and a figure mean they sit in
# different rows ("... village corporations effective January 1, 1992
# ... SI 01130.610 X Funds up to and including $100,000 in an ABLE
# account").
_ROW_REF = re.compile(r"\b(?:SI|DI|GN|RS|HI|SM|PR|NL|DL|VB)\s+(?:[A-Z]{2,4})?\d{5}\.\d{3}\b")


def _crosses_rows(text: str, a: int, b: int) -> bool:
    lo, hi = min(a, b), max(a, b)
    return len(_ROW_REF.findall(text, lo, hi)) >= 2


# "... and 1/3rd of the rural adjustment for 2026, a 1.0027 percent
# payment adjustment": the year named right before an appositive figure
# is that figure's own period, whatever date opens the sentence.
_APPOSITIVE_YEAR = re.compile(r"\b(?:for|in)\s+((?:19|20)\d{2}),\s+(?:a|an|the)\s+$", re.IGNORECASE)


def _appositive_year(text: str, figs: list[Fig]) -> None:
    for f in figs:
        if f.result or f.kind not in ("dollar", "percent"):
            continue
        m = _APPOSITIVE_YEAR.search(text[max(0, f.start - 40):f.start])
        if not m:
            continue
        y = int(m.group(1))
        end = f"{y:04d}-12-31"
        _set(f, PERIOD_ROW, f"{y:04d}-01-01", "year",
             _clean(m.group(0) + f.figure), "appositive-year",
             period_end=end, superseded=_ended(end))


# "the drug add-on adjustment ... for CY 2008 increased from 14.9 percent
# to 15.5 percent": the 'from' figure is the comparison baseline (the
# value before the change); the sentence's date belongs to the new value.
_CHANGE_FROM = re.compile(
    r"\b(?:increase|decrease|rise|rose|drop|change|reduce|raise|grow|grew|"
    r"fall|fell|decline|go|went)(?:s|d|ed|n)?\s+from\s+$",
    re.IGNORECASE,
)


def _change_from(text: str, figs: list[Fig], dates: list[Mention]) -> None:
    if not any(_usable(d) for d in dates):
        return
    by_start = sorted(figs, key=lambda f: f.start)
    for i, f in enumerate(by_start):
        if f.result or not _CHANGE_FROM.search(text[max(0, f.start - 30):f.start]):
            continue
        nxt = by_start[i + 1] if i + 1 < len(by_start) else None
        if nxt is None or not re.fullmatch(r"\s+to\s+", text[f.end:nxt.start]):
            continue
        _set(f, UNDATED, None, None,
             f"value before the change (comparison baseline): "
             f"'{_clean(text[max(0, f.start - 30):nxt.end])}'; its own dates are not stated",
             "change-from", superseded=1)


def _contrast(text: str, figs: list[Fig], dates: list[Mention]) -> None:
    if not any(_usable(d) for d in dates):
        return
    for f in figs:
        if f.result:
            continue
        m = _CONTRAST_LEFT.search(text[max(0, f.start - 50):f.start])
        if not m:
            continue
        # "$X effective D" right after the figure still dates it.
        own = [d for d in dates if _usable(d) and d.start >= f.end
               and _ADJ_AFTER.match(text[f.end:d.start])]
        if own:
            continue
        _set(f, UNDATED, None, None,
             f"contrasted (replaced) value: the sentence's date governs the new "
             f"rule, not this figure: '{_clean(m.group(0))} {f.figure}'",
             "contrast")


# 2c. Parallel lists: one list of periods and one list of amounts, paired
# in order. "Benefits paid from January 2000 through July 2001 were based
# on ... rates of $512.00 and $530.00 respectively" (a range split by its
# calendar years) and "monthly payments for 2000 and 2001 were ... based
# on the higher $513.00 and $531.00 amounts" (an explicit year list).
_YEAR_LIST = re.compile(
    r"\b(?:for|in|during)\s+((?:19|20)\d{2}(?:\s*,\s*(?:19|20)\d{2})*"
    r"\s*,?\s*and\s+(?:19|20)\d{2})(?![\d,.]\d)",
    re.IGNORECASE,
)
_LIST_GAP = re.compile(r"\s*(?:,\s*and|,|and)\s*")


def _amount_runs(text: str, figs: list[Fig]) -> list[list[Fig]]:
    """Coordinated lists of 2+ amounts/rates: '$A and $B', '$A, $B, and $C'."""
    money = sorted((f for f in figs if f.kind in ("dollar", "percent")),
                   key=lambda f: f.start)
    runs, cur = [], []
    for f in money:
        if cur and _LIST_GAP.fullmatch(text[cur[-1].end:f.start]):
            cur.append(f)
            continue
        if len(cur) >= 2:
            runs.append(cur)
        cur = [f]
    if len(cur) >= 2:
        runs.append(cur)
    return runs


def _paired_lists(text: str, figs: list[Fig], dates: list[Mention]) -> None:
    runs = [r for r in _amount_runs(text, figs) if not any(f.result for f in r)]
    if not runs:
        return
    plans: list[tuple[list[Fig], list[tuple[str, str, str]], str]] = []
    for m in _YEAR_LIST.finditer(text):
        years = [int(t) for t in _YEAR_TOKEN.findall(m.group(1))]
        if not all(a < b for a, b in zip(years, years[1:])):
            continue
        fit = [r for r in runs if len(r) == len(years)
               and ";" not in text[min(m.start(), r[0].start):max(m.end(), r[-1].end)]]
        if len(fit) != 1:
            continue
        periods = [(f"{y:04d}-01-01", f"{y:04d}-12-31", "year") for y in years]
        plans.append((fit[0], periods, _clean(m.group(0))))
    if re.search(r"\brespectively\b", text, re.IGNORECASE):
        ranges = [d for d in dates if d.role == "range" and d.end_iso]
        if len(ranges) == 1:
            d = ranges[0]
            y0, y1 = int(d.iso[:4]), int(d.end_iso[:4])
            fit = [r for r in runs if len(r) == y1 - y0 + 1]
            if y1 > y0 and len(fit) == 1:
                periods = []
                for i, y in enumerate(range(y0, y1 + 1)):
                    start = d.iso if i == 0 else f"{y:04d}-01-01"
                    end = d.end_iso if y == y1 else f"{y:04d}-12-31"
                    periods.append((start, end, d.precision))
                plans.append((fit[0], periods,
                              f"{d.evidence(text)} ... respectively"))
    for run, periods, ev in plans:
        if any(f.result for f in run):
            continue  # one pairing per amount list
        amounts = " and ".join(f.figure for f in run)
        for f, (start, end, prec) in zip(run, periods):
            _set(f, PERIOD_ROW, start, prec,
                 f"paired lists: '{ev}' <-> '{amounts}' (in order)",
                 "paired-list", period_end=end, superseded=_ended(end))


def _restated_next(next_text: str, f: Fig, manual: str) -> dict | None:
    """The date the next sentence gives the same figure ('... capped at
    5 percent in CY 2021'). Only its start is taken: a period end is
    never carried over from another sentence."""
    fig = f.figure.strip()
    if not fig or not next_text:
        return None
    occ = [m.start() for m in re.finditer(re.escape(fig) + r"(?![\d,.]\d)", next_text)]
    if len(occ) != 1:
        return None
    g = Fig(f.figure_id, occ[0], occ[0] + len(fig), f.kind, f.figure, f.value)
    date_sentence(Context(next_text, next_text, [], [], False, manual, "exact"), [g])
    r = g.result
    if r.get("date_note") in (IN_SOURCE, PERIOD_ROW) and r.get("effective_date"):
        return r
    return None


BUILD_DATE = date.today().isoformat()


def _ended(end_iso: str | None) -> int:
    return 1 if end_iso and end_iso < BUILD_DATE else 0


def date_sentence(ctx: Context, figs: list[Fig]) -> None:
    """Assign date provenance to every figure of one registry sentence."""
    text = mask_text(ctx.text)
    spans = [(f.start, f.end) for f in figs]
    for m in _AMOUNT_RE.finditer(text):
        if not any(s <= m.start() < e for s, e in spans):
            spans.append((m.start(), m.end()))
    dates_all = find_dates(text, allow_bare_years=True)
    sents = sentence_bounds(text)
    _mark_baselines(text, dates_all, sents)
    has = any(d.role != "bare" for d in dates_all)
    for f in figs:
        if ctx.in_example or any(a <= f.start < b for a, b in ctx.example_spans):
            _set(f, UNDATED, None, None,
                 "worked example: dates in examples are not effective dates"
                 if has else "no date in source sentence", "example")
    if all(f.result for f in figs):
        return
    _row_tables(text, figs, spans, dates_all)
    whole = Context(text, ctx.source_sentence, ctx.prev_texts, ctx.next_texts,
                    ctx.in_example, ctx.manual, ctx.reading)
    _prior_to_change(whole, figs, [d for d in dates_all if d.role != "bare"], [])
    dates = [d for d in dates_all if d.role != "bare"]
    _column_tables(text, figs, dates)
    # Work sentence by sentence inside the registry text.
    groups = paren_groups(text)
    for a, b in sents:
        sf = [f for f in figs if a <= f.start < b and not f.result]
        if not sf:
            continue
        sd = [d for d in dates if a <= d.start < b]
        sda = [d for d in dates_all if a <= d.start < b]
        ssp = [s for s in spans if a <= s[0] < b]
        sub = Context(text[a:b], ctx.source_sentence, ctx.prev_texts,
                      ctx.next_texts, ctx.in_example, ctx.manual, ctx.reading)
        # Shift to sentence-local coordinates for the helpers.
        local = [Fig(f.figure_id, f.start - a, f.end - a, f.kind, f.figure, f.value)
                 for f in sf]
        ld = [dc_replace(d, start=d.start - a, end=d.end - a) for d in sd]
        lsp = [(s - a, e - a) for s, e in ssp]
        lg = groups[a:b]
        lda = [dc_replace(d, start=d.start - a, end=d.end - a) for d in sda]
        _paired_lists(sub.text, local, lda)
        _appositive_year(sub.text, local)
        _change_from(sub.text, local, ld)
        _contrast(sub.text, local, ld)
        _prior_to_change(sub, local, ld, [])
        if not _single_date(sub, local, ld, lg):
            _group_binding(sub.text, local, lsp, ld, lg)
        for f, lf in zip(sf, local):
            if lf.result and not f.result:
                f.result = lf.result
    # 2d: a figure whose sentence dated only its comparison baseline takes
    # the start date of the next sentence that restates it, if any.
    for i, (a, b) in enumerate(sents):
        if not any(d.role == "baseline" and a <= d.start < b for d in dates_all):
            continue
        nxt = (text[sents[i + 1][0]:sents[i + 1][1]] if i + 1 < len(sents)
               else (ctx.next_texts[0] if ctx.next_texts else ""))
        for f in figs:
            if f.result or not (a <= f.start < b):
                continue
            r = _restated_next(nxt, f, ctx.manual)
            if r is None:
                continue
            base = next(d for d in dates_all if d.role == "baseline" and a <= d.start < b)
            _set(f, IN_SOURCE, r["effective_date"], r["date_precision"],
                 f"own sentence dates only the comparison baseline "
                 f"('{base.evidence(text)}'); next sentence restates the figure: "
                 f"'{r['date_evidence']}'",
                 "restated-next", superseded=int(r.get("superseded") or 0))
    # Cross-sentence rules work on the whole registry sentence.
    _pure_row(ctx, figs)
    last_sent = sents[-1] if sents else (0, len(text))
    tail = [f for f in figs if f.start >= last_sent[0] and not f.result]
    if tail and not any(d for d in dates if d.start >= last_sent[0]):
        _anaphora(ctx, tail)
    _caption(ctx, figs)
    main_eff = any(_usable(d) and groups[d.start] == 0 for d in dates)
    for f in figs:
        if not f.result and main_eff and groups[min(f.start, len(groups) - 1)] != 0:
            g = groups[f.start]
            if any(_usable(d) and groups[d.start] == g for d in dates):
                near = _clean(text[f.start:f.end + 25])
                _set(f, UNDATED, None, None,
                     f"entry of a superseded history list; its own date is not "
                     f"readable in the source: '{near}'", "history-garbled",
                     superseded=1)
    for f in figs:
        if not f.result:
            if dates:
                ev = "; ".join(
                    f"{d.role}: '{d.evidence(text)}'" for d in dates[:3]
                )
                reason = f"no effective date bound to this figure (dates present: {ev})"
            else:
                reason = "no date in source sentence"
            _set(f, UNDATED, None, None, reason, "none")


# --------------------------------------------------------------------
# Locating each registry sentence in the DB source text
# --------------------------------------------------------------------
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


_EXAMPLE_START = re.compile(r"^\s*(?:Examples?|EXAMPLES?)\b")
_POLICY_RESTART = re.compile(r"^\s*(?:\$|Note\b|NOTE\b|See\b|Refer\b|[A-Z][A-Z /&,'’-]{12,}$)")
_FED_HEADING = re.compile(
    r"(?<![A-Za-z.])[A-H]\.\s+(?=[A-Z][a-z])|\b\d{1,3}(?:\.\d{1,3})+\s*[-–]\s+(?=[A-Z])"
    r"|\(Rev\.|\bCITATIONS:"
)
_FED_EXAMPLE = re.compile(r"\bExamples?\b|\bEXAMPLES?\b|\bSituation\s*:")


class SourceIndex:
    """Section and document text from the DB, split into sentences."""

    def __init__(self, conn: sqlite3.Connection):
        self.sections: dict[tuple[str, str], str] = {}
        for m, s, t in conn.execute(
            "SELECT manual_id, section, text FROM sections"
        ):
            self.sections[(m, s)] = t or ""
        self.docs: dict[str, str] = {}
        self._doc_ids_needed: set[str] = set()
        self.conn = conn
        self._sec_cache: dict[tuple[str, str], tuple[str, list, list]] = {}

    def doc_text(self, doc_id: str) -> str:
        if doc_id not in self.docs:
            row = self.conn.execute(
                "SELECT text FROM docs WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            self.docs[doc_id] = _norm(row[0]) if row else ""
        return self.docs[doc_id]

    def section_units(self, manual: str, section: str):
        """(normalized text, sentence spans, block start offsets)."""
        key = (manual, section)
        if key not in self._sec_cache:
            raw = self.sections.get(key, "")
            blocks = [_norm(b) for b in raw.split("\n\n") if b.strip()]
            text, starts = "", []
            for b in blocks:
                starts.append(len(text) + (1 if text else 0))
                text = f"{text} {b}" if text else b
            sents = []
            for st, b in zip(starts, blocks):
                for a, e in sentence_bounds(b):
                    sents.append((st + a, st + e))
            self._sec_cache[key] = (text, sents, starts)
        return self._sec_cache[key]


def _norm_map(raw: str) -> tuple[str, list[int]]:
    """_norm(raw) plus raw-index -> normalized-index map."""
    out, mp, prev_space = [], [], True
    for ch in raw:
        if ch.isspace():
            mp.append(len(out))
            if not prev_space:
                out.append(" ")
            prev_space = True
        else:
            mp.append(len(out))
            out.append(ch)
            prev_space = False
    text = "".join(out)
    if text.endswith(" "):
        text = text[:-1]
    mp.append(len(text))
    return text, [min(i, len(text)) for i in mp]


def _content_tokens(s: str) -> set[str]:
    toks = {m.group(0).replace(" ", "") for m in _AMOUNT_RE.finditer(s)}
    toks |= {m.group(0) for m in _NUM_DATE.finditer(s)}
    return toks


_NAME_STOP = set("""
Example Examples The This That These Those If In For On At By To Of And Or But
When Where While After Before Since Because Based Both Each All Any Some No Not
Medicaid Medicare MEDWorks Indiana State Federal Social Security SSI SSA SNAP TANF
DFR FSSA IHCPPM HIP Section Sections Refer See Note Policy Office County Court
Male Female Mr Mrs Ms Dr January February March April May June July August
September October November December Monday Tuesday Wednesday Thursday Friday
Saturday Sunday Spouse Applicant Member Recipient Region Program Plan Waiver
Assistance Eligibility Income Resource Resources Total Step Since Then Their
He She They His Her Its Our Your Answer Question Example1 Example2 Facility
Certified Nursing Home Care Health Insurance Bank Account Trust Fund Fair Market
Value Life Estate Annuity Total Asset Policy Partnership Long Term ILTCP Med
""".split())


def _example_names(block: str) -> set[str]:
    body = re.sub(r"^\s*Examples?\s*\d*\s*[:.\-–—]?\s*", "", block)
    words = re.findall(r"\b([A-Z][a-z]{2,})(?:['’]s)?\b", body)
    return {w for w in words if w not in _NAME_STOP}


def _ihcppm_example(blocks_text: list[str], idx: int, sentence: str) -> bool:
    """Inside a worked example?  The region starts at an 'Example' block
    and continues only while later blocks mention its people."""
    if _EXAMPLE_START.match(sentence):
        return True
    start = None
    for back in range(0, 8):
        j = idx - back
        if j < 0:
            break
        if _EXAMPLE_START.match(blocks_text[j]):
            start = j
            break
    if start is None:
        return False
    if start == idx:
        return True
    names = _example_names(blocks_text[start])
    if not names:
        return False
    for j in range(start + 1, idx + 1):
        b = blocks_text[j]
        if not any(re.search(r"\b" + re.escape(n) + r"\b", b) for n in names):
            return False
        names |= _example_names(b)
    return True


def _federal_example(doc: str, pos: int) -> bool:
    lo = max(0, pos - 6000)
    window = doc[lo:pos]
    last_head = -1
    for m in _FED_HEADING.finditer(window):
        last_head = m.start()
    last_ex = -1
    for m in _FED_EXAMPLE.finditer(window):
        last_ex = m.start()
    if last_ex < 0:
        return False
    if last_ex > last_head:
        return True
    # Heading itself titled "Examples" ("C. Examples").
    head_text = window[last_head:last_head + 40]
    return bool(re.search(r"Example", head_text))


def build_context(src: SourceIndex, rec: dict) -> tuple[Context, str, int]:
    """Context for a registry sentence; returns (ctx, how_found, offset).

    offset maps registry-sentence coordinates into ctx.text (0 when the
    registry rendering is used for analysis).
    """
    span = rec.get("source_span") or {}
    sent = span.get("text", "") or ""
    fid = rec["figure_id"]
    manual = fid.split(":", 1)[0]
    nsent = _norm(sent)
    if manual in ("ihcppm", "dfr"):
        text, sents, starts = src.section_units(manual, rec.get("section", ""))
        blocks = [text[a:(starts[i + 1] - 1 if i + 1 < len(starts) else len(text))]
                  for i, a in enumerate(starts)]
        pos = text.find(nsent) if nsent else -1
        reading = "exact"
        source_sentence = nsent
        if pos < 0:
            # Same content, different PDF text layout: pick the block
            # that holds the figure and shares the most words.
            fig = rec.get("figure", "")
            words = set(re.findall(r"\w+", nsent.lower()))
            best, best_score = None, -1
            for i, b in enumerate(blocks):
                if fig and fig.strip() not in b:
                    continue
                score = len(words & set(re.findall(r"\w+", b.lower())))
                if score > best_score:
                    best, best_score = i, score
            if best is None:
                return (Context(nsent, "", [], [], False, manual, "not-found"),
                        "not-found", 0)
            pos = starts[best]
            source_sentence = blocks[best]
            consistent = _content_tokens(nsent) <= _content_tokens(text)
            reading = "registry-rendering" if consistent else "v2-block"
            end = pos + len(source_sentence)
        else:
            end = pos + len(nsent)
        bidx = max(i for i, a in enumerate(starts) if a <= pos)
        prev_s = [text[a:b] for a, b in sents if b <= pos][-6:]
        next_s = [text[a:b] for a, b in sents if a >= end][:3]
        analysis = nsent if reading in ("exact", "registry-rendering") else source_sentence
        ex_spans = []
        if reading == "exact":
            for i, a in enumerate(starts):
                b = starts[i + 1] - 1 if i + 1 < len(starts) else len(text)
                if b <= pos or a >= end:
                    continue
                if _ihcppm_example(blocks, i, blocks[i]):
                    ex_spans.append((max(0, a - pos), min(len(analysis), b - pos)))
            in_ex = False
        else:
            in_ex = _ihcppm_example(blocks, bidx, nsent)
        return (Context(analysis, source_sentence, prev_s, next_s, in_ex,
                        manual, reading, ex_spans), reading, 0)
    doc = src.doc_text(str(rec.get("doc_id", "")))
    pos = doc.find(nsent) if nsent else -1
    if pos < 0:
        return (Context(nsent, nsent, [], [], False, "federal", "not-found"),
                "not-found", 0)
    after = doc[pos + len(nsent):pos + len(nsent) + 600]
    nb = sentence_bounds(after.strip())
    next_s = [after.strip()[a:b] for a, b in nb[:2]]
    in_ex = _federal_example(doc, pos) or bool(_EXAMPLE_START.match(nsent))
    return (Context(nsent, nsent, [], next_s, in_ex, "federal", "exact"),
            "exact", 0)


def _block_with(src: SourceIndex, rec: dict, figure: str) -> str | None:
    """The v2 block (verbatim, whitespace-normalized) holding a figure."""
    manual = rec["figure_id"].split(":", 1)[0]
    text, _sents, starts = src.section_units(manual, rec.get("section", ""))
    fig = (figure or "").strip().rstrip(",")
    for i, a in enumerate(starts):
        b = starts[i + 1] - 1 if i + 1 < len(starts) else len(text)
        blk = text[a:b]
        if re.search(re.escape(fig) + r"(?![\d,]\d)", blk):
            return blk
    return None


def _locate_fig(ctx: Context, rec: dict, ordinal: int) -> tuple[int, int] | None:
    """Figure span inside ctx.text."""
    span = rec.get("source_span") or {}
    fig = rec.get("figure", "") or ""
    raw = span.get("text", "") or ""
    cs, ce = span.get("char_start"), span.get("char_end")
    if ctx.reading in ("exact", "registry-rendering") and cs is not None:
        ntext, nmap = _norm_map(raw)
        if 0 <= cs < len(nmap) and ce <= len(raw):
            ns = nmap[cs]
            frag = _norm(raw[cs:ce])
            if ntext[ns:ns + len(frag)] == frag and ctx.text[ns:ns + len(frag)] == frag:
                return ns, ns + len(frag)
    if not fig:
        return None
    occ = [m.start() for m in re.finditer(re.escape(fig.strip()), ctx.text)]
    if not occ:
        return None
    i = min(ordinal, len(occ) - 1)
    return occ[i], occ[i] + len(fig.strip())


def date_registry(conn: sqlite3.Connection, registry: list[dict]) -> dict[str, dict]:
    """Date every registry figure from the DB's source text.

    Returns figure_id -> result dict (date fields, basis, evidence,
    source_sentence, reading).
    """
    src = SourceIndex(conn)
    by_passage: dict[str, list[dict]] = {}
    for rec in registry:
        key = rec["figure_id"].rsplit("~", 1)[0]
        by_passage.setdefault(key, []).append(rec)
    out: dict[str, dict] = {}
    for key, recs in by_passage.items():
        ctx, how, _ = build_context(src, recs[0])
        if how == "not-found":
            for rec in recs:
                out[rec["figure_id"]] = {
                    "date_note": UNDATED, "effective_date": None,
                    "date_precision": None, "period_end": None,
                    "superseded": 0,
                    "date_evidence": "source sentence not found in DB text",
                    "basis": "not-found", "source_sentence": ctx.text,
                    "reading": "not-found",
                }
            continue
        figs = []
        seen_count: dict[str, int] = {}
        for rec in sorted(recs, key=lambda r: (r.get("source_span") or {}).get("char_start") or 0):
            f = rec.get("figure", "") or ""
            ordinal = seen_count.get(f, 0)
            seen_count[f] = ordinal + 1
            loc = _locate_fig(ctx, rec, ordinal)
            if loc is None:
                out[rec["figure_id"]] = {
                    "date_note": UNDATED, "effective_date": None,
                    "date_precision": None, "period_end": None,
                    "superseded": 0,
                    "date_evidence": "figure not locatable in source text",
                    "basis": "not-found", "source_sentence": ctx.source_sentence,
                    "reading": ctx.reading,
                }
                continue
            figs.append(Fig(rec["figure_id"], loc[0], loc[1], rec.get("kind", ""),
                            f, rec.get("value")))
        date_sentence(ctx, figs)
        for f in figs:
            res = dict(f.result)
            res["source_sentence"] = ctx.source_sentence
            if ctx.reading == "registry-rendering":
                blk = _block_with(src, recs[0], f.figure)
                if blk:
                    res["source_sentence"] = blk
            res["reading"] = ctx.reading
            res["analysis_text"] = ctx.text if ctx.reading == "registry-rendering" else None
            out[f.figure_id] = res
    _cross_sentence_prior(conn, registry, out)
    return out


def _cross_sentence_prior(conn, registry: list[dict], out: dict[str, dict]) -> None:
    """IHCPPM/DFR: '[Please, note the exempted value prior to June 1, 2014,
    was $1,500].' dates the current value stated one or two sentences
    earlier in the same section (same kind, different value)."""
    by_sec: dict[tuple[str, str], list[dict]] = {}
    for rec in registry:
        manual = rec["figure_id"].split(":", 1)[0]
        if manual in ("ihcppm", "dfr"):
            by_sec.setdefault((manual, rec.get("section", "")), []).append(rec)

    def sidx(fid: str) -> int:
        m = re.search(r"#s(\d+)~", fid)
        return int(m.group(1)) if m else -1

    for recs in by_sec.values():
        olds = [r for r in recs if out.get(r["figure_id"], {}).get("basis") == "prior-to-old"]
        for old in olds:
            o = out[old["figure_id"]]
            # The change date is the day after period_end.
            change = date.fromordinal(
                date.fromisoformat(o["period_end"]).toordinal() + 1
            ).isoformat()
            k = sidx(old["figure_id"])
            for r in recs:
                res = out.get(r["figure_id"], {})
                if res.get("basis") != "none":
                    continue
                if not (k - 2 <= sidx(r["figure_id"]) < k):
                    continue
                if r.get("kind") != old.get("kind") or r.get("value") == old.get("value"):
                    continue
                if find_dates(mask_text(res.get("source_sentence") or "")):
                    continue
                res.update({
                    "date_note": IN_SOURCE, "effective_date": change,
                    "date_precision": "day",
                    "date_evidence": (
                        "current value since the change date stated in the "
                        f"same section: '{_norm(old.get('source_span', {}).get('text', ''))[:160]}'"
                    ),
                    "basis": "prior-to-change-nearby",
                })


# --------------------------------------------------------------------
# Value corrections and cross-flags (shared by repair and build)
# --------------------------------------------------------------------
# Only corrections proven from the DB's own source text belong here.
CORRECTIONS = (
    {
        "figure_id": "ihcppm:3010.20.10#s6~f1",
        "expect_figure": "$525",
        "figure": "$52",
        "value": 52.0,
        "reason": (
            "Personal needs allowance: '$525 Effective 7-1-02' is $52 with "
            "footnote marker 5 fused to it. Chapter 3000 footnote markers run "
            "'are:4' (3005.25.00) then 'applied.6' and 'allocation7' "
            "(3010.20.10); marker 5 is otherwise missing, and chapter "
            "footnote (f5) cites IC 12-15-7-2; 405 IAC 2-3-17 (post-"
            "eligibility). The prior value in the same sentence is "
            "'$50 effective 7-1-99'."
        ),
    },
)

BURIAL_FLAG = (
    "Burial-fund amounts differ by context and BOTH are correct; do not "
    "harmonize. Resource assessment / spousal share (IHCPPM 2635.10.10.05): "
    "up to $2,000 excluded (the pre-June 1, 2014 assessment value was "
    "$1,500). Institutionalized-spouse resource eligibility (IHCPPM "
    "2635.10.10.10): up to $1,500 disregarded."
)
CROSS_FLAGS = (
    ("ihcppm:2635.10.10.05#s5~f1", BURIAL_FLAG),
    ("ihcppm:2635.10.10.05#s6~f1", BURIAL_FLAG),
    ("ihcppm:2635.10.10.05#s7~f1", BURIAL_FLAG + " This row is that "
     "superseded pre-2014 assessment value, not the eligibility $1,500."),
    ("ihcppm:2635.10.10.10#s13~f1", BURIAL_FLAG),
    ("ihcppm:2635.10.10.10#s14~f1", BURIAL_FLAG),
    ("ihcppm:2635.10.10.10#s14~f2", BURIAL_FLAG),
)

TRACKED_FIELDS = (
    "effective_date", "date_note", "date_precision", "period_end",
    "superseded", "date_evidence", "program_detail", "cross_flag",
    "figure", "value",
)


def ensure_columns(conn: sqlite3.Connection) -> None:
    have = {r[1] for r in conn.execute("PRAGMA table_info(figures)")}
    for name, decl in NEW_COLUMNS:
        if name not in have:
            conn.execute(f"ALTER TABLE figures ADD COLUMN {name} {decl}")


def apply_dating(conn: sqlite3.Connection, registry: list[dict],
                 build_date: str | None = None) -> tuple[list[dict], dict]:
    """Date, correct and cross-flag every figure row in conn.

    Returns (changes, results). Each change is one field of one row:
    figure_id, field, old, new, section, program, basis, reading,
    source_sentence (verbatim DB source text).
    """
    global BUILD_DATE
    if build_date:
        BUILD_DATE = build_date
    ensure_columns(conn)
    results = date_registry(conn, registry)
    reg = {r["figure_id"]: r for r in registry}
    corr = {c["figure_id"]: c for c in CORRECTIONS}
    flags = dict(CROSS_FLAGS)
    cols = ("figure_id", "section", "program") + TRACKED_FIELDS
    changes: list[dict] = []
    rows = conn.execute(f"SELECT {', '.join(cols)} FROM figures").fetchall()
    for row in rows:
        cur = dict(zip(cols, row))
        fid = cur["figure_id"]
        res = results.get(fid)
        if res is None:
            continue
        new = {
            "effective_date": res["effective_date"],
            "date_note": res["date_note"],
            "date_precision": res["date_precision"],
            "period_end": res["period_end"],
            "superseded": int(res["superseded"] or 0),
            "date_evidence": res["date_evidence"],
            "program_detail": ",".join(reg.get(fid, {}).get("programs") or []) or None,
            "cross_flag": flags.get(fid),
            "figure": cur["figure"],
            "value": cur["value"],
        }
        c = corr.get(fid)
        if c and cur["figure"] == c["expect_figure"]:
            new["figure"], new["value"] = c["figure"], c["value"]
        diff = {k: v for k, v in new.items() if cur[k] != v}
        if not diff:
            continue
        conn.execute(
            "UPDATE figures SET " + ", ".join(f"{k} = ?" for k in diff)
            + " WHERE figure_id = ?",
            (*diff.values(), fid),
        )
        if "figure" in diff:
            conn.execute(
                "UPDATE figure_fts SET figure = ? WHERE figure_id = ?",
                (new["figure"], fid),
            )
        for k, v in diff.items():
            ch = {
                "figure_id": fid, "field": k, "old": cur[k], "new": v,
                "section": cur["section"], "program": cur["program"],
                "basis": res.get("basis"), "reading": res.get("reading"),
                "source_sentence": res.get("source_sentence"),
            }
            if res.get("analysis_text"):
                ch["analysis_text"] = res["analysis_text"]
            if k in ("figure", "value") and c:
                ch["reason"] = c["reason"]
            changes.append(ch)
    return changes, results
