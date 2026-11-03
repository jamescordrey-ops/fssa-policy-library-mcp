# SARA MCP — Indiana Medicaid & FSSA Policy Server

![MCP](https://img.shields.io/badge/MCP-server-4c1d95)
![Python](https://img.shields.io/badge/python-3.12-3776ab)
![Tools](https://img.shields.io/badge/tools-6%20%2B%201%20prompt-0e7c3e)
![Data](https://img.shields.io/badge/data-Indiana%20FSSA%20%C2%B7%20g0019-b58900)
![Status](https://img.shields.io/badge/status-private%20testing-orange)
![License](https://img.shields.io/badge/license-MIT-green)

An [MCP](https://modelcontextprotocol.io) server that gives any AI
assistant direct access to Indiana's Medicaid and FSSA policy
manuals: searchable passages, full sections by number, and exact
figures (dollar amounts, limits, percentages) with effective dates
and official source links.

**Bring your own model.** The server provides no AI and needs no
API keys. Your AI client (Claude, ChatGPT, Muse, an open client)
does the reading and writing; SARA does the finding. Ask two
questions a year on a free account, or fifty a day on yours: the
cost stays on the asker's side, where it belongs.

> **Disclaimer:** public policy information, not legal or case
> advice. Eligibility is decided by Indiana DFR on the facts of an
> individual case. Every result this server returns carries its
> official source link and this disclaimer.

## Tools

| Tool | What it does |
|---|---|
| `search_manual` | Search the manuals for a question or keywords; returns the best passages with source links |
| `read_section` | Open one search passage in full, with its neighbors |
| `read_document` | Open a whole document by id |
| `get_section` | Jump straight to a manual section by number, e.g. `2615.10.05` (IHCPPM and DFR, labeled) |
| `get_figure` | Exact figures by topic: value, unit, section, effective date, source |
| `about` | What the server covers, how fresh the data is, model guidance |

Plus one prompt, **`rules_check`**: a phase-first verification
routine (application vs ongoing eligibility) that any client can
offer, so careful answering travels with the data.

By design there is **no eligibility decider**. The server informs;
it never says yes or no about a person. That call belongs to DFR.

## The data

- **6,440 documents** from Indiana FSSA, the IHCPPM and DFR policy
  manuals, Indiana administrative code, and the federal sources
  those manuals rest on (corpus generation g0019)
- **56,997 searchable passages**, indexed locally with SQLite FTS5
- **11,351 registered figures** with effective dates
- **1,684 structured sections** with full text and breadcrumbs

The corpus refreshes on the same weekly cycle as the
[SARA Library](https://jamescordrey-ops.github.io/fssa-medicaid-search/),
and the search index rebuilds from it in seconds. The `about` tool
reports the corpus generation and build date on every call, so a
stale book can never pose as a fresh one.

## Install

You need Python 3.12 or newer. The code is in this repo; the data
files live alongside it (they are rebuilt from the SARA Library
pipeline and are not committed here).

```bash
git clone https://github.com/jamescordrey-ops/sara-mcp.git
cd sara-mcp
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Place the data files in `data/` (the corpus JSONL, the figures
registry, and the two section-record files), then build the index:

```bash
.venv/bin/python src/build_index.py \
  --corpus data/g0019_docs.jsonl --db data/sara.db
```

## Run it

**Local (stdio), for desktop clients:**

```bash
.venv/bin/python src/server.py --db data/sara.db
```

**Hosted (HTTP), for remote clients:**

```bash
./start.sh            # streamable HTTP on port 8401
```

## Connect a client

**Claude Desktop / Claude Code (local stdio):**

```json
{
  "mcpServers": {
    "sara": {
      "command": "/path/to/sara-mcp/.venv/bin/python",
      "args": ["/path/to/sara-mcp/src/server.py",
               "--db", "/path/to/sara-mcp/data/sara.db"]
    }
  }
}
```

**Any client that takes a remote MCP URL:**

```
http://<server-address>:8401/mcp
```

(A public HTTPS address arrives with the public launch; the
private testing build runs on the home network / tailnet only.)

## Which models and apps

The protocol is the standard; the door each app opens is its own
policy, and those policies shift. Current guidance:

- **Works today:** Muse (connectors are core to it), Claude apps
  and Claude Code (outside connectors), and the free open clients
  (Cline, Continue, Cherry Studio), which also let you bring
  models like DeepSeek through their own keys.
- **ChatGPT:** MCP support is rolling out by plan and mode.
- **DeepSeek's own app:** takes no outside connections. DeepSeek
  models still work through the open clients above.
- **Minimum model guidance:** a current frontier-class model for
  anything involving money or eligibility; smaller free models
  are fine for "what does this section say" lookups.

## Using it

Ask your AI the way you would ask a person:

- "What is the resource limit for Indiana Medicaid, and which
  section says so?"
- "Open section 2615.10.05. What does it say about joint bank
  accounts?"
- "What figures exist for the community spouse resource
  allowance, and when did they take effect?"

A good client will search, open the section, and answer with the
section number and source link attached. If it answers a money
question without a citation, push it: the server hands it one on
every result.

## Layout

```
src/
  server.py       the MCP server (tools + the rules_check prompt)
  retrieval.py    search, section, figure, and document lookups
  build_index.py  builds data/sara.db from the corpus files
data/             corpus + registries + the built index (not in git)
start.sh          runs the hosted (HTTP) form
```

## The SARA projects

SARA MCP is one of three: **SARA Unified** (the original local
assistant build, now in cold storage), **SARA Library** (the
public search site, updated weekly), and **SARA MCP** (this
server). One corpus feeds all three.

## License

MIT. The policy documents themselves are public records of the
State of Indiana and the U.S. federal government.
