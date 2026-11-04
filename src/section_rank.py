"""Section-level ranking arm (Phase 3).

The chunk index is dominated by long documents (member handbooks, agency
pages) that repeat everyday words; a short manual section such as
IHCPPM 2015.20.00 (453 characters) loses a raw BM25 race against them even
when its title is the question ("REPORT CHANGES IN CIRCUMSTANCES").  This
module ranks the structured manual sections (the `sections` table) on their
own, with three general features:

  * BM25F over stemmed title + body, title weighted;
  * title coverage: how much of the section title the question covers;
  * deadline intent: a "how long / how many days / deadline" question
    favours sections that actually state a day-count limit.

It is a retrieval feature, not a per-query patch: nothing here names a
section number.  The Store fuses its output with the chunk arms.
"""
from __future__ import annotations

import math
import re
from collections import Counter

# Generic question words that carry no topic.  Kept deliberately small;
# topic words (report, appeal, spouse, ...) must stay.
FLUFF = {
    "a", "an", "the", "of", "in", "on", "to", "for", "do", "does", "did", "how",
    "can", "i", "my", "me", "we", "our", "us", "you", "your", "is", "are", "am",
    "was", "were", "be", "been", "being", "it", "its", "this", "that", "these",
    "those", "and", "or", "but", "if", "when", "what", "which", "who", "whom",
    "whose", "with", "without", "as", "at", "by", "from", "have", "has", "had",
    "will", "would", "should", "could", "may", "might", "must", "shall", "not",
    "no", "than", "then", "so", "just", "about", "into", "over", "out", "up",
    "down", "also", "there", "their", "they", "them", "he", "she", "his", "her",
    "get", "got", "gets", "getting", "go", "going", "goes", "need", "needs",
    "much", "many", "long", "soon", "any", "some", "all", "one", "ones",
    "right", "now", "last", "new", "own", "while", "before", "after", "since",
    "again", "only", "even", "ever", "still", "yet", "per", "via", "vs",
    "like", "want", "wants", "let", "make", "makes", "made", "take", "takes",
    "keep", "kept", "tell", "told", "say", "said", "ask", "asked",
    "indiana", "medicaid", "ihcpp", "manual", "policy", "official", "section",
    "rule", "rules", "standard", "current", "currently", "year", "month",
    "week", "day", "days", "today", "kind", "type", "thing", "things",
    "apply", "applicant", "member", "person", "someone", "people",
    "happens", "happen", "work", "works", "mean", "means", "count", "counts",
}
# FLUFF removes only from the *body* match.  Words below are dropped from the
# query entirely (pure function words / question frames).
_TOKEN = re.compile(r"[a-z0-9]+")

_IRREG = {"children": "child", "men": "man", "women": "woman", "people": "person"}


def stem(w: str) -> str:
    """Small deterministic suffix stripper (not full Porter)."""
    w = _IRREG.get(w, w)
    if len(w) <= 3 or w.isdigit():
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("sses"):
        return w[:-2]
    if w.endswith("ing") and len(w) > 5:
        w = w[:-3]
        if len(w) > 2 and w[-1] == w[-2] and w[-1] not in "lsz":
            w = w[:-1]
        return w
    if w.endswith("ed") and len(w) > 4:
        w = w[:-2]
        if len(w) > 2 and w[-1] == w[-2] and w[-1] not in "lsz":
            w = w[:-1]
        return w
    if w.endswith("ly") and len(w) > 5:
        return w[:-2]
    if w.endswith("es") and len(w) > 4 and w[-3] in "sxzh":
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    if w.endswith("e") and len(w) > 4:
        return w[:-1]
    return w


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def content_stems(text: str, drop_fluff: bool = True) -> list[str]:
    out = []
    for t in tokens(text):
        if drop_fluff and t in FLUFF:
            continue
        if len(t) < 2 and not t.isdigit():
            continue
        out.append(stem(t))
    return out


DEADLINE_Q = re.compile(
    r"\bhow (long|many days|soon|much time|late)\b|\bdeadline\b|\bby when\b|"
    r"\btime (limit|frame)\b|\bwithin how\b|\bhow many (days|weeks|months)\b|"
    r"\bwhen (do|must|should|is it due)\b|\bdue date\b|\bhow far back\b",
    re.I,
)
DEADLINE_S = re.compile(
    r"\bwithin\s+(?:\w+\s+)?\(?\d+\)?\s*(?:calendar\s+|business\s+|working\s+)?"
    r"(?:days?|months?)|"
    r"\b\d+\s*[- ]?(?:calendar\s+|business\s+|working\s+)?day\b|"
    r"\b(?:ten|fifteen|thirty|sixty|ninety)\s+(?:\(\d+\)\s*)?days\b|"
    r"\bno later than\b|\bwithin\s+\d+\s+(?:days|months)",
    re.I,
)


DUTY_Q = re.compile(
    r"\b(have to|has to|had to|must|need to|needs to|required|requirement|"
    r"obligat\w*|supposed to|responsib\w*|how (?:long|soon|many days)|"
    r"deadline|by when|when (?:do|must|should))\b", re.I)
OBLIG_S = re.compile(
    r"\b(?:must|shall|required to|responsible for|is to|are to|need to|needs to|"
    r"have to|has to|obligated to|may be required to)\s+(?:not\s+|also\s+|promptly\s+|immediately\s+)?"
    r"(?:\w+\s+){0,1}?(\w+)", re.I)

SNAP_CUES = {"snap", "tanf", "food", "stamps", "ebt", "foodstamps", "wic",
             "cash assistance", "impact"}
MEDICAID_CUES = {"medicaid", "ihcp", "ihcppm", "ompp", "hip", "medicare",
                 "waiver", "qmb", "slmb", "msp", "nursing", "mmmna", "avs",
                 "ssi", "hcbs", "pathways", "hoosier"}


def query_program(query: str) -> str | None:
    """'snap_tanf' | 'medicaid' | None, from explicit wording only."""
    toks = set(tokens(query))
    low = query.lower()
    snap = bool(toks & SNAP_CUES) or "food stamp" in low or "cash assistance" in low
    med = bool(toks & MEDICAID_CUES)
    if snap and not med:
        return "snap_tanf"
    if med and not snap:
        return "medicaid"
    return None


# Plain words -> the manual's words, used only by the section arm (weight 0.5
# each).  Phrase triggers match on the lowercased question.
SECTION_SYNONYMS = [
    (r"\b(tell|told|notify|notified|inform|informed|let (?:them|medicaid|dfr) know)\b", "report"),
    (r"\b(went up|goes up|raise|raised|promotion|more hours|fewer hours|hours)\b", "change increase income"),
    (r"\bfair hearings?\b|\bhearing\b", "appeal request"),
    (r"\b(denies|denied|denial|cut|reduced|terminated)\b", "adverse action notice appeal"),
    (r"\b(gift|gave|give|giving|given|donate)\b", "transfer property uncompensated"),
    (r"\b(house|home|homestead)\b", "home equity residence property"),
    (r"\b(wife|husband)\b", "spouse"),
    (r"\b(nursing home|nursing facility|long term care)\b", "institutionalized spouse long term care"),
    (r"\bkeep\b", "protected allowance standard"),
    (r"\b(joint|jointly|my name is on|name is on)\b", "jointly owned account owner"),
    (r"\b(bank|savings|checking)\b", "savings checking account"),
    (r"\b(funeral|burial)\b", "burial funeral funds exclusion"),
    (r"\b(minimum|maximum)\b.*\bmaintenance\b|\bmaintenance needs\b", "community spouse monthly maintenance needs allowance standard"),
    (r"\bwork(?:ing)? disabled\b|\bworking disabled\b", "medicaid for workers with disabilities"),
    (r"\bhouseholds?\b", "assistance group AG"),
    (r"\b(elderly|senior|older|over (?:60|62|65)|aged)\b", "elderly aged 65 or older"),
    (r"\bresource limit\b|\bresources? (?:count|limit)\b", "resource limits"),
]


def synonym_terms(query: str) -> str:
    low = query.lower()
    out: list[str] = []
    for pat, terms in SECTION_SYNONYMS:
        if re.search(pat, low):
            out.append(terms)
    return " ".join(out)


class SectionRanker:
    K1 = 1.2
    B = 0.6
    TITLE_W = 4.0

    def __init__(self, rows):
        """rows: iterable of (manual_id, section, title, text)."""
        self.rows = [(m, s, t or "", x or "") for m, s, t, x in rows]
        self.n = len(self.rows)
        self.title_stems: list[set] = []
        self.tf: list[Counter] = []
        self.len: list[float] = []
        self.has_deadline: list[bool] = []
        self.oblig: list[set] = []
        df: Counter = Counter()
        for m, s, t, x in self.rows:
            ts = content_stems(t)
            ttf = Counter(ts)
            btf = Counter(content_stems(x[:20000]))
            tf = Counter()
            for k, v in btf.items():
                tf[k] += v
            for k, v in ttf.items():
                tf[k] += self.TITLE_W * v
            self.title_stems.append(set(ts))
            self.tf.append(tf)
            self.len.append(sum(tf.values()) or 1.0)
            self.has_deadline.append(bool(DEADLINE_S.search(x[:20000])))
            ob = set()
            for mt in OBLIG_S.finditer(x[:20000]):
                for g in re.findall(r"[a-z]+", mt.group(0).lower())[-2:]:
                    ob.add(stem(g))
            self.oblig.append(ob)
            for k in tf:
                df[k] += 1
        self.df = df
        self.avg = sum(self.len) / max(self.n, 1)
        self.inv: dict[str, list[int]] = {}
        for i, tf in enumerate(self.tf):
            for k in tf:
                self.inv.setdefault(k, []).append(i)

    def idf(self, term: str) -> float:
        d = self.df.get(term, 0)
        return math.log(1.0 + (self.n - d + 0.5) / (d + 0.5))

    def rank(self, query: str, extra_terms: str = "", top: int = 40,
             program: str | None = "auto"):
        """-> list of (score, row_index), best first."""
        q = content_stems(query)
        if not q:
            return []
        qset = list(dict.fromkeys(q))
        qw = {t: 1.0 for t in qset}
        for t in content_stems(extra_terms):
            if t not in qw:
                qw[t] = 0.5
        deadline = bool(DEADLINE_Q.search(query))
        duty = bool(DUTY_Q.search(query))
        if program == "auto":
            program = query_program(query)
        qs = set(qset)
        cand: set[int] = set()
        for t in qw:
            cand.update(self.inv.get(t, ()))
        scored = []
        for i in cand:
            tf = self.tf[i]
            norm = self.K1 * (1 - self.B + self.B * self.len[i] / self.avg)
            s = 0.0
            for t, w in qw.items():
                f = tf.get(t)
                if f:
                    s += w * self.idf(t) * (f * (self.K1 + 1)) / (f + norm)
            ts = self.title_stems[i]
            if ts:
                tmass = sum(self.idf(t) for t in ts)
                mmass = sum(self.idf(t) for t in ts if t in qw and qw[t] >= 1.0)
                if mmass > 0 and tmass > 0:
                    cov = mmass / tmass
                    s += 1.6 * mmass * (0.35 + 0.65 * cov)
            if deadline and self.has_deadline[i]:
                s *= 1.35
            if duty and (self.oblig[i] & qs):
                s *= 1.4
            m = self.rows[i][0]
            if program == "snap_tanf":
                s *= 1.0 if m == "dfr" else 0.7
            elif program == "medicaid":
                s *= 0.7 if m == "dfr" else 1.0
            else:
                s *= 0.85 if m == "dfr" else 1.0
            scored.append((s, i))
        scored.sort(key=lambda x: -x[0])
        return scored[:top]
