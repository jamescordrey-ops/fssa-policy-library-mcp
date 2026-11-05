"""FSSA Policy Library MCP server: Indiana Medicaid / FSSA policy search tools.

Serves the organized corpus through the Model Context Protocol.
Every tool result carries its source link and the single disclaimer,
so answer-writers using this server always see them.
"""
import argparse
import logging
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from retrieval import Store
from term_sheet import TERM_SHEET

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

DISCLAIMER = (
    "Disclaimer: this is public policy information, not legal or "
    "case advice. Eligibility is decided by DFR on the facts of an "
    "individual case; check the linked source and confirm with a "
    "caseworker before acting."
)

mcp = MCPServer("fssa-policy-library")
_store: Store | None = None


def store() -> Store:
    assert _store is not None
    return _store


@mcp.tool()
def search_manual(query: str, limit: int = 8) -> dict:
    """Search Indiana Medicaid / FSSA policy for a question or keywords.

    Every pin and result carries source labels: authority
    (official_current, official_frozen, regulation, federal,
    secondary, explainer, verified_answer), source_type, status
    (final or draft) and, when not official, archive_status. Prefer
    official_current over secondary or explainer sources.

    Check "pins" first: those are curated target sections for
    questions like this one, saved from prior verified research.
    Then "results": the best matching passages, each with its
    source link. Use read_section to open a passage in full.
    When the question is about dollar amounts, check "figures" in
    the result: registered figures for the governing sections,
    each with its effective date. Use those numbers, not memory.
    """
    found = store().add_labels(store().search(query, limit))
    return {**found, "disclaimer": DISCLAIMER}


@mcp.tool()
def get_term_sheet() -> dict:
    """Plain words -> the manual's own words, for better searches.

    If the user's question is in everyday language ("does my house
    count against me?"), call this first, rewrite the question in
    the manual's terms ("principal place of residence, home
    exemption, countable resources"), and search the rewritten
    question. Measured on never-seen questions, rewriting roughly
    doubled the chance the right document is found.
    """
    return {"term_sheet": TERM_SHEET, "disclaimer": DISCLAIMER}


@mcp.tool()
def read_section(chunk_id: str) -> dict:
    """Open one search passage in full, with its neighbors and source."""
    chunk = store().get_chunk(chunk_id)
    if chunk is None:
        return {"error": f"no passage found for {chunk_id}"}
    chunk["disclaimer"] = DISCLAIMER
    return chunk


@mcp.tool()
def read_document(doc_id: str) -> dict:
    """Open a full document by its id, with its source link."""
    doc = store().get_doc(doc_id)
    if doc is None:
        return {"error": f"no document found for {doc_id}"}
    doc["disclaimer"] = DISCLAIMER
    return doc


@mcp.tool()
def get_figure(query: str, limit: int = 8) -> dict:
    """Look up exact figures (dollar amounts, percents, limits) by topic.

    Returns registered figures with their value, unit, the manual
    section they came from, the date they took effect, and the
    source link. Use for money and eligibility numbers.
    """
    results = store().figures(query, limit)
    return {"results": results, "disclaimer": DISCLAIMER}


@mcp.tool()
def get_section(section_number: str) -> dict:
    """Open a manual section directly by its number, e.g. 2615.10.05.

    Use this when a section number is known or cited. Returns the
    structured record (title, breadcrumb, full text, official source)
    from the IHCPPM and DFR manuals; if a number exists in both
    manuals, both come back labeled. Falls back to passages that
    mention the number, labeled as text matches. Each result carries
    authority, source_type, status (and archive_status when not
    official).
    """
    result = store().add_labels(store().get_section(section_number))
    result["disclaimer"] = DISCLAIMER
    return result


@mcp.tool()
def get_limits() -> dict:
    """The current Indiana Medicaid and SNAP standards in one call.

    "current" lists the standards in force today, Medicaid resource
    standards first (single and couple), then spousal impoverishment
    (CSRA min/max, MMMNA, shelter standard, home equity), the
    transfer-penalty divisor, personal needs allowance and SIL, both
    burial amounts (they differ by context and both are correct),
    income standards, then SNAP resource limits, allotments, income
    standards, deductions and utility allowances. Every value carries
    its program, effective date (or "not stated in source (checked)"),
    section and source link. "historical" holds superseded values
    behind the current ones; never use them for a current answer.
    """
    result = store().limits()
    result["disclaimer"] = DISCLAIMER
    return result


@mcp.tool()
def verify_figures(draft: str, program: str | None = None) -> dict:
    """Check every dollar amount in a draft answer against the book.

    Call this before giving a final answer that contains dollar
    figures. Every match names its program (medicaid, snap_tanf,
    federal). The draft's program is read from its wording, or pass
    program="medicaid" / "snap_tanf" / "federal". Matches for that
    program come first, current-dated before undated or historical.
    Trust an amount only when its verdict is verified_current; an
    other_program_only amount belongs to a different program (often
    Medicare/SSA) and must not be cited for this one. Amounts the
    book does not contain are listed under not_found.
    """
    if program not in (None, "medicaid", "snap_tanf", "federal"):
        return {"error": "program must be medicaid, snap_tanf or federal",
                "disclaimer": DISCLAIMER}
    result = store().verify_figures(draft, program)
    result["disclaimer"] = DISCLAIMER
    return result


@mcp.tool()
def list_chapters() -> dict:
    """List the manuals' chapters and how many sections each holds.

    Use to orient before browsing: pair with list_sections to see
    the sections inside a chapter instead of guessing numbers.
    """
    return {"chapters": store().chapters(), "disclaimer": DISCLAIMER}


@mcp.tool()
def list_sections(chapter: str, manual: str | None = None) -> dict:
    """List the sections inside a chapter or sub-chapter, in manual order.

    Give a chapter ("2600"), a sub-chapter prefix ("2615" or "2615.10")
    or a section number ("2615.10.05" lists it and its sub-sections).
    Optionally narrow to one manual ("ihcppm" or "dfr"). Each entry
    carries its authority and status (final or draft). Pair with
    get_section to open any of them in full.
    """
    results = store().sections_in_chapter(chapter, manual)
    return {"sections": results, "disclaimer": DISCLAIMER}


@mcp.tool()
def get_related(section_number: str) -> dict:
    """Sections connected to a section by cross-reference.

    Returns, per manual, the sections this one points to and the
    sections that point back at it, with titles. Policy rules chain
    across sections; check the neighbors before treating one
    section as the whole rule.
    """
    result = store().related(section_number)
    result["disclaimer"] = DISCLAIMER
    return result


@mcp.tool()
def about() -> dict:
    """What this server covers, how fresh its data is, and how to use it."""
    info = store().meta()
    info["disclaimer"] = DISCLAIMER
    info["term_sheet_guidance"] = (
        "If a question arrives in plain everyday words, call "
        "get_term_sheet first and rewrite it in the manual's terms "
        "before searching; it roughly doubles retrieval accuracy."
    )
    info["figures_guidance"] = (
        "Never state a dollar figure from memory. Use the figures "
        "attached to search results or the figures tools from this "
        "session, and run verify_figures on any draft answer that "
        "contains dollar amounts before sending it."
    )
    info["minimum_model_guidance"] = (
        "Use a current frontier-class model for anything involving "
        "money or eligibility; smaller free models are fine for "
        "simple 'what does this section say' lookups."
    )
    return info


@mcp.prompt()
def rules_check() -> str:
    """Phase-first verification prompt for eligibility answers."""
    return (
        "Answer from the passages returned by search_manual only, and "
        "cite the section and source link for every claim. Before "
        "applying any dollar limit or asset rule, state which phase "
        "the case is in: application, ongoing eligibility, or a "
        "specific program year. Rules that apply at application do "
        "not automatically apply ongoing. If passages disagree or "
        "the phase is unclear, say so instead of choosing a number. "
        "Take every dollar figure from the figures attached to your "
        "search results or from the figures tools in this session, "
        "never from memory, and run verify_figures on your draft "
        "before answering. End with the disclaimer."
    )


def main() -> int:
    global _store
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("data/sara.db"))
    parser.add_argument("--transport", default="stdio", choices=["stdio", "http"])
    parser.add_argument("--port", type=int, default=8401)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()
    _store = Store(args.db)
    if args.transport == "http":
        mcp.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
