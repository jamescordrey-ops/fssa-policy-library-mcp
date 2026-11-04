"""Source-authority labels for SARA documents (Phase 1 Step 0).

One deterministic mapping, shared by build_index.py (build time),
retrofit_schema.py (existing DB copies) and retrieval.py (label
lookups for records that have no docs row, e.g. manual sections).

LABEL MAPPING (first matching rule wins)
----------------------------------------
Inputs: title, url, doc_type, jurisdiction, dfr_dup, explicit_status.
`dfr_dup` is only known for DFR manual docs: (duplicate, total) counts of
the DFR sections whose source_url is that doc's URL (see rule 4).

 1. url starts handmade://          -> authority=explainer
                                       source_type=explainer
 2. url starts verified-answer://   -> authority=verified_answer
                                       source_type=verified_answer
 2b. Manual transmittal PDFs        -> authority=official_current
    (TASK D: title contains "Transmittal", host in.gov, URL path is a
    PDF; the version-history tables the state publishes per year)
                                       source_type=version_record
    The PDF + in.gov restriction is deliberate: the bare "title contains
    Transmittal" test would also catch an SSA POMS page ("Field Office
    Transmittal of Paper Disability Claims") and two in.gov landing
    pages that merely list transmittals. Those stay as before.
 3. IHCPPM official manual PDF      -> authority=official_current
    (host is in.gov, and title starts "IHCPPM" or "Medicaid Policy
    Manual Ch", or the URL names Medicaid_PM_<n>.pdf)
                                       source_type=manual
 4. DFR Policy Manual chapter       -> source_type=manual, and
    (host in.gov, title starts "DFR Policy Manual"). TASK C, the frozen-
    duplicate rule, keyed on section-number DUPLICATION with IHCPPM and
    NOT on the program field (every DFR record is tagged SNAP/TANF, so
    the program tag is unreliable):
      a DFR section whose number also exists in IHCPPM is the frozen
      duplicate -> official_frozen (OMPP/IHCPPM is the authority);
      a DFR-only section stays official_current.
    Section rows (classify_section) apply this exactly, per section.
    A DFR chapter DOC holds both kinds, so its single label follows the
    majority: official_frozen when MORE THAN HALF of its DFR sections
    are IHCPPM duplicates, otherwise official_current. Section-level
    labels (get_section, pins) are always exact.
      no section rows for the doc   -> authority=secondary
        (we do not guess official_current)
    "IHCPPM section numbers" excludes the per-chapter footnote records
    (x99.00.00 "FOOTNOTES FOR CHAPTER ####"): both manuals carry one by
    convention but they cite different law, so they are not duplicates.
 5. Indiana rules and statutes      -> authority=regulation
    (host iga.in.gov / iar.iga.in.gov; or a .gov/in.gov page titled
    "405 IAC ..." / "Indiana Code ...")
                                       source_type=regulation
 6. Handbook / member documents     -> authority=secondary
    (title or URL contains "handbook" or "member guide")
                                       source_type=handbook
 7. Federal material                -> authority=federal
    (any .gov host that is not in.gov: ssa.gov, cms.gov, medicaid.gov,
    ecfr.gov, usda.gov, medicare.gov, ...; plus law.cornell.edu/cfr)
      source_type=regulation when the host is ecfr.gov or
      federalregister.gov, the URL is a CFR page, or doc_type is
      regulation / statute/regulation; otherwise federal_guidance
      (POMS, CMS manuals, agency pages)
 8. Anything else                   -> authority=secondary, with the
    best-fit source_type: bulletin | provider_module | manual
    (doc_type "policy manual" that is not rule 3/4) | agency_page
    (in.gov page) | other. Never official_current.

status: "draft" only when the ingest record explicitly says so
(explicit_status == "draft", any case); otherwise "final". No record
in the current corpus is marked draft; titles that merely contain
the word "draft" are NOT treated as drafts.

archive_status:
    archived  URL host is an archive service (web.archive.org,
              archive.org, archive.today/.ph/.is) or the title starts
              with "ARCHIVED" (an agency's own archived-page marker)
    official  not archived, and served from a government host
              (.gov or in.gov family, incl. iga.in.gov)
    none      everything else (handmade, verified answers, third
              party sites)
"""
import re
from urllib.parse import urlparse

LABEL_COLUMNS = ("authority", "source_type", "status", "archive_status")

AUTHORITIES = (
    "official_current",
    "official_frozen",
    "regulation",
    "federal",
    "secondary",
    "explainer",
    "verified_answer",
)

_ARCHIVE_HOSTS = ("web.archive.org", "archive.org", "archive.today",
                  "archive.ph", "archive.is")
_HANDBOOK_RE = re.compile(r"handbook|member[ -]guide", re.IGNORECASE)
_IHCPPM_URL_RE = re.compile(r"Medicaid_PM_\d+\.pdf", re.IGNORECASE)
_IN_RULE_TITLE_RE = re.compile(r"\b405 IAC\b|\bIndiana Code\b", re.IGNORECASE)


def host_of(url: str) -> str:
    try:
        return (urlparse(url or "").hostname or "").lower()
    except ValueError:
        return ""


def _is_in_gov(host: str) -> bool:
    return host == "in.gov" or host.endswith(".in.gov")


def _is_gov(host: str) -> bool:
    return host.endswith(".gov") or host == "gov" or _is_in_gov(host)


def program_marks_medicaid(program: str | None) -> bool:
    return "medicaid" in (program or "").lower()


def archive_status_for(title: str, url: str) -> str:
    host = host_of(url)
    if host in _ARCHIVE_HOSTS or (title or "").startswith("ARCHIVED"):
        return "archived"
    if _is_gov(host):
        return "official"
    return "none"


def classify_doc(
    title: str,
    url: str,
    doc_type: str = "",
    jurisdiction: str = "",
    dfr_dup: tuple[int, int] | None = None,
    explicit_status: str | None = None,
) -> dict:
    """Return {authority, source_type, status, archive_status}."""
    title = title or ""
    url = url or ""
    host = host_of(url)
    status = "draft" if (explicit_status or "").lower() == "draft" else "final"
    archive = archive_status_for(title, url)

    def out(authority: str, source_type: str, archive_override: str | None = None):
        return {
            "authority": authority,
            "source_type": source_type,
            "status": status,
            "archive_status": archive_override or archive,
        }

    if url.startswith("handmade://"):
        return out("explainer", "explainer", "none")
    if url.startswith("verified-answer://"):
        return out("verified_answer", "verified_answer", "none")
    if (
        _is_in_gov(host)
        and "transmittal" in title.lower()
        and urlparse(url).path.lower().endswith(".pdf")
    ):
        return out("official_current", "version_record")
    if _is_in_gov(host) and (
        title.startswith("IHCPPM")
        or title.startswith("Medicaid Policy Manual Ch")
        or _IHCPPM_URL_RE.search(url)
    ):
        return out("official_current", "manual")
    if _is_in_gov(host) and title.startswith("DFR Policy Manual"):
        if not dfr_dup or dfr_dup[1] <= 0:
            return out("secondary", "manual")
        if dfr_dup[0] * 2 > dfr_dup[1]:
            return out("official_frozen", "manual")
        return out("official_current", "manual")
    if host.endswith("iga.in.gov") or (
        _is_gov(host) and _IN_RULE_TITLE_RE.search(title)
    ):
        return out("regulation", "regulation")
    if _HANDBOOK_RE.search(title) or _HANDBOOK_RE.search(url):
        return out("secondary", "handbook")
    federal = (_is_gov(host) and not _is_in_gov(host)) or (
        host.endswith("law.cornell.edu") and "/cfr/" in url
    )
    if federal:
        is_reg = (
            host.endswith("ecfr.gov")
            or host.endswith("federalregister.gov")
            or "/cfr/" in url
            or doc_type in ("regulation", "statute/regulation")
        )
        return out("federal", "regulation" if is_reg else "federal_guidance")
    if doc_type == "bulletin":
        source_type = "bulletin"
    elif doc_type == "provider module":
        source_type = "provider_module"
    elif doc_type == "policy manual":
        source_type = "manual"
    elif _is_in_gov(host):
        source_type = "agency_page"
    else:
        source_type = "other"
    return out("secondary", source_type)


def is_footnote_title(title: str | None) -> bool:
    return (title or "").upper().startswith("FOOTNOTES FOR CHAPTER")


def classify_section(
    manual_id: str,
    section: str = "",
    ihcppm_sections: set[str] | frozenset[str] | None = None,
) -> dict:
    """Labels for a structured manual section record (sections table).

    ihcppm sections are official_current. dfr sections follow the TASK C
    duplication rule: official_frozen when the same section number exists
    in IHCPPM (`ihcppm_sections`, footnote records excluded), otherwise
    official_current. ihcppm_draft sections are official_current with
    status=draft. Any other manual_id is not guessed: secondary.
    """
    base = {"source_type": "manual", "status": "final",
            "archive_status": "official"}
    if manual_id == "ihcppm":
        return {**base, "authority": "official_current"}
    if manual_id == "ihcppm_draft":
        return {**base, "authority": "official_current", "status": "draft"}
    if manual_id == "dfr":
        frozen = section in (ihcppm_sections or ())
        return {**base,
                "authority": "official_frozen" if frozen else "official_current"}
    return {**base, "authority": "secondary"}


def base_url(url: str) -> str:
    """URL without its #fragment (section records and docs differ there)."""
    return (url or "").split("#", 1)[0]


def ihcppm_section_set(section_rows) -> frozenset[str]:
    """Section numbers present in IHCPPM, from (manual_id, section, title)
    rows. Footnote records are excluded (see the module docstring)."""
    return frozenset(
        sec for manual, sec, title in section_rows
        if manual == "ihcppm" and not is_footnote_title(title)
    )


def dfr_dup_by_url(section_rows) -> dict[str, tuple[int, int]]:
    """{base source_url: (duplicate, total)} for DFR sections, from
    (manual_id, section, title, source_url) rows. A DFR section is a
    duplicate when its number is in the IHCPPM set."""
    rows = list(section_rows)
    ihcppm = ihcppm_section_set((m, s, t) for m, s, t, _ in rows)
    stats: dict[str, list[int]] = {}
    for manual, sec, title, source_url in rows:
        if manual != "dfr":
            continue
        entry = stats.setdefault(base_url(source_url), [0, 0])
        entry[1] += 1
        if sec in ihcppm and not is_footnote_title(title):
            entry[0] += 1
    return {u: (d, t) for u, (d, t) in stats.items()}


def label_rows(conn, explicit_status: dict[str, str] | None = None) -> int:
    """(Re)compute labels for every docs row. Columns must exist.

    The DFR frozen-duplicate rule needs both manuals' section numbers, so
    it reads them from the sections table here: build_index (after the
    sections are loaded) and retrofit_schema both call this function and
    therefore always agree. Deterministic and idempotent: the labels
    depend only on the docs and sections rows, so running it twice gives the same result.
    `explicit_status` maps doc_id -> 'draft'/'final' for records that
    declare it at ingest; retrofit passes none and keeps a stored
    'draft' value if one is already there.
    """
    dfr_dups = dfr_dup_by_url(
        conn.execute(
            "SELECT manual_id, section, title, source_url FROM sections"
        ).fetchall()
        if _has_table(conn, "sections")
        else []
    )
    explicit_status = explicit_status or {}
    rows = conn.execute(
        "SELECT doc_id, title, url, doc_type, jurisdiction, status FROM docs"
    ).fetchall()
    updates = []
    for doc_id, title, url, doc_type, jurisdiction, stored_status in rows:
        status = explicit_status.get(doc_id) or (
            "draft" if (stored_status or "").lower() == "draft" else None
        )
        lab = classify_doc(
            title,
            url,
            doc_type,
            jurisdiction,
            dfr_dup=dfr_dups.get(base_url(url)),
            explicit_status=status,
        )
        updates.append(
            (lab["authority"], lab["source_type"], lab["status"],
             lab["archive_status"], doc_id)
        )
    conn.executemany(
        "UPDATE docs SET authority=?, source_type=?, status=?, "
        "archive_status=? WHERE doc_id=?",
        updates,
    )
    return len(updates)


def _has_table(conn, name: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (name,),
        ).fetchone()
        is not None
    )
