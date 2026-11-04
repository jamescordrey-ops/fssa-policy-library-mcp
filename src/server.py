"""SARA MCP server: Indiana Medicaid / FSSA policy search tools.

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

mcp = MCPServer("sara-indiana-medicaid")
_store: Store | None = None


def store() -> Store:
    assert _store is not None
    return _store


@mcp.tool()
def search_manual(query: str, limit: int = 8) -> dict:
    """Search Indiana Medicaid / FSSA policy for a question or keywords.

    Check "pins" first: those are curated target sections for
    questions like this one, saved from prior verified research.
    Then "results": the best matching passages, each with its
    source link. Use read_section to open a passage in full.
    When the question is about dollar amounts, check "figures" in
    the result: registered figures for the governing sections,
    each with its effective date. Use those numbers, not memory.
    """
    found = store().search(query, limit)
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
    mention the number, labeled as text matches.
    """
    result = store().get_section(section_number)
    result["disclaimer"] = DISCLAIMER
    return result


@mcp.tool()
def get_limits() -> dict:
    """The headline Indiana Medicaid dollar limits in one call.

    Resource limits, spousal protections, home equity, penalty and
    income standards, pulled from the figures registry. Every value
    carries its manual section, the date it took effect, and its
    source link; check the date and section before relying on a
    number, and use get_section to read the rule in full.
    """
    results = store().limits()
    return {"results": results, "disclaimer": DISCLAIMER}


@mcp.tool()
def verify_figures(draft: str) -> dict:
    """Check every dollar amount in a draft answer against the book.

    Call this before giving a final answer that contains dollar
    figures. Amounts the book does not contain are flagged under
    not_found. A found amount counts as verified only if one of
    its matches is the right program with a current effective
    date; the same number often exists for other programs or
    older years.
    """
    result = store().verify_figures(draft)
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
    """List the sections inside one chapter (e.g. chapter "2600").

    Optionally narrow to one manual ("ihcppm" or "dfr"). Pair with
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
    args = parser.parse_args()
    _store = Store(args.db)
    if args.transport == "http":
        mcp.run(transport="streamable-http", host="0.0.0.0", port=args.port)
    else:
        mcp.run(transport="stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
