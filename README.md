# FSSA Policy Library MCP: Indiana Medicaid & FSSA Policy Server

![MCP](https://img.shields.io/badge/MCP-server-4c1d95)
![Python](https://img.shields.io/badge/python-3.12-3776ab)
![Tools](https://img.shields.io/badge/tools-12%20%2B%201%20prompt-0e7c3e)
![Data](https://img.shields.io/badge/data-Indiana%20FSSA%20policy-b58900)
![Status](https://img.shields.io/badge/status-private%20testing-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Last commit](https://img.shields.io/github/last-commit/jamescordrey-ops/fssa-policy-library-mcp)
![Top language](https://img.shields.io/github/languages/top/jamescordrey-ops/fssa-policy-library-mcp)
![Stars](https://img.shields.io/github/stars/jamescordrey-ops/fssa-policy-library-mcp)

The FSSA Policy Library MCP is a Model Context
Protocol (MCP) server that gives AI assistants searchable access
to Indiana's Medicaid and FSSA policy manuals. It returns manual passages, complete sections by
number, and exact figures (amounts, limits, percentages) with
effective dates and links to the official sources.

The server supplies data only. It contains no AI model and
requires no API keys. The user's AI application performs the
reading and reasoning; the library server performs the retrieval. Usage cost
therefore stays with the person asking, on whatever plan they
already have.

> **Disclaimer:** This server provides public policy information,
> not legal or case advice. Eligibility is determined by Indiana
> DFR on the facts of an individual case. Every result includes
> a link to its official source and this disclaimer.

## Getting started without technical experience

No installation is required to use a hosted copy of this server.
Two things are needed: an AI application, and one of the setup
prompts below. Copy the prompt for the relevant application,
paste it into a chat, and follow the steps provided.

Each application decides for itself whether it accepts outside
tools. Verified November 2026:

- **Claude (free plan): supported.** Custom connectors are
  available on all Claude plans. The free plan allows one custom
  connector; this server requires only one. Paid plans (Pro, $20/mo)
  raise the limit.
- **ChatGPT (free plan): not supported.** Adding a custom server
  requires Developer Mode, which is limited to paid plans
  (Plus, $20/mo, and above).
- **Grok (free plan): not supported.** Custom connectors require
  a paid plan (approximately $30/mo).
- **Agent applications (for example, Muse): supported.** An
  agent adds the connection itself when given the agent prompt
  below.

All clients connect the same way: the application contacts the
server at a web address and calls its tools. A public server
address will be published at the top of this page at launch.
The prompts also work with a privately hosted copy (see
"Running your own copy" below).

### Setup prompt: agent applications (Muse and similar)

Paste the following into an AI agent. The agent adds the
connection in its own settings; there is nothing to install.

> Add the FSSA Policy Library MCP server as a connector for yourself, so I can
> ask you questions about Indiana Medicaid and FSSA policy and
> get answers from the actual policy manuals.
>
> The server address is: [paste the server address from the top
> of this page]
> Project details, if needed:
> https://github.com/jamescordrey-ops/fssa-policy-library-mcp
>
> 1. Register that address as an MCP connector in your own
>    settings, under the name FSSA Policy Library. The server requires no
>    authentication.
> 2. Verify the connection: look up manual section 2615.10.05
>    with the section tool and show me its title and first
>    lines. Then ask the figure tool for the Medicaid resource
>    limit.
> 3. From now on, when I ask about Indiana Medicaid or FSSA
>    rules, search the manuals first and answer with the
>    section number and source link attached. Note whenever a
>    rule differs between the application stage and ongoing
>    eligibility.
>
> If your platform cannot add connectors itself, say so plainly
> and give me the manual steps instead. Ask before spending
> money on anything.

### Setup prompt: Claude (free plan is sufficient)

Open Claude (application or claude.ai), start a new chat, and
paste the following. Claude provides the steps; four clicks in
its settings are required, after which the connection is
available in every chat.

> I want to connect you to the FSSA Policy Library MCP server so you can answer
> my Indiana Medicaid questions from the official policy
> manuals. The server address is: [paste the server address from
> the top of this page]
>
> Walk me through adding it as a custom connector, one step at
> a time, and wait for me to confirm each step. The steps are:
> Customize, then Connectors, then Add custom connector, name it
> FSSA Policy Library, paste the address, and add it. My free account allows
> one custom connector, and this is the one I want.
>
> When it is connected, verify it: look up manual section
> 2615.10.05 and tell me what it covers. Then, whenever I ask
> about Indiana Medicaid or FSSA rules, search the library first and
> answer with the section number and source link.

### Setup prompt: ChatGPT (Plus plan or higher)

The free ChatGPT plan cannot add outside servers. On a paid
plan, in the web version, paste the following. ChatGPT provides
the steps for the two settings involved.

> I want to connect you to the FSSA Policy Library MCP server so you can answer
> my Indiana Medicaid questions from the official policy
> manuals. The server address is: [paste the server address from
> the top of this page]
>
> Walk me through it one step at a time and wait for me to
> confirm each step:
>
> 1. Turn on Developer Mode for my account and tell me exactly
>    where the switch is on my screen.
> 2. Add the server: on the Plugins page choose Add, then
>    Create MCP App, name it FSSA Policy Library, and paste the address.
> 3. In this chat, turn on Developer Mode from the + menu and
>    tick FSSA Policy Library so you can use it here.
>
> When it is connected, verify it: look up manual section
> 2615.10.05 and tell me what it covers. Then, whenever I ask
> about Indiana Medicaid or FSSA rules, search the library first and
> answer with the section number and source link.

### Grok (paid plan)

No prompt is required. At grok.com, open **Connectors**, choose
**New Connector**, then **Custom**, and paste the server address
from the top of this page. Grok discovers the tools
automatically.

## Tools

| Tool | Description |
|---|---|
| `search_manual` | Search the manuals for a question or keywords; returns the best passages with source links, plus the registered dollar figures for the governing sections |
| `get_term_sheet` | Plain words -> the manual's own words; rewrite a plain-language question in manual terms before searching (measured: roughly doubles retrieval accuracy) |
| `read_section` | Open one search passage in full, with neighboring passages |
| `read_document` | Open a complete document by id |
| `get_section` | Retrieve a manual section directly by number, e.g. `2615.10.05` (IHCPPM and DFR, labeled) |
| `get_figure` | Exact figures by topic: value, unit, section, effective date, source |
| `get_limits` | The headline dollar limits in one call, spousal figures first |
| `verify_figures` | Check every dollar amount in a draft answer against the registered figures; flags amounts the book does not contain |
| `list_chapters` | The manuals' chapters and section counts |
| `list_sections` | The sections of one chapter, in order |
| `get_related` | Sections that cite, implement, or follow from a given section |
| `about` | Coverage, data freshness, and model guidance |

The server also provides one prompt, **`rules_check`**: a
phase-first verification routine that distinguishes the
application stage from ongoing eligibility, so the checking
discipline travels with the data.

There is deliberately **no eligibility decision tool**. The
server informs; it does not determine whether a person
qualifies. That determination belongs to DFR.

## The data

- **6,497 documents** from Indiana FSSA, the IHCPPM and DFR
  policy manuals, Indiana administrative code, and the federal
  sources those manuals rest on (corpus generation g0020)
- **57,997 searchable passages**, indexed locally with SQLite
  FTS5
- **11,351 registered figures** with effective dates
- **1,970 structured sections** with full text and breadcrumbs

The corpus is rebuilt from the
[FSSA Policy Library](https://jamescordrey-ops.github.io/fssa-policy-library/)
pipeline, and the search index rebuilds from it in seconds.
The current build (Build 2, November 2026) completed the
IHCPPM chapter set, added federal and waiver sources, and
re-verified the registered figures against their sources.
The `about` tool reports the corpus generation and build
date on every call, so outdated data cannot present itself
as current.

## Running your own copy

The sections below describe the self-hosted route: a private
copy of the server on your own machine or server.

### Install

Python 3.12 or newer is required. The code is in this
repository. The data files are distributed alongside it; they
are rebuilt from the FSSA Policy Library pipeline and are not
committed here.

```bash
git clone https://github.com/jamescordrey-ops/fssa-policy-library-mcp.git
cd fssa-policy-library-mcp
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Place the data files in `data/` (the corpus JSONL, the figures
registry, and the two section-record files), then build the
index:

```bash
.venv/bin/python src/build_index.py \
  --corpus data/g0020_docs.jsonl --db data/sara.db
```

### Run

Local (stdio), for desktop clients:

```bash
.venv/bin/python src/server.py --db data/sara.db
```

Hosted (HTTP), for remote clients:

```bash
./start.sh            # streamable HTTP on port 8401
```

### Connect a client

Claude Desktop / Claude Code (local stdio):

```json
{
  "mcpServers": {
    "fssa-policy-library": {
      "command": "/path/to/fssa-policy-library-mcp/.venv/bin/python",
      "args": ["/path/to/fssa-policy-library-mcp/src/server.py",
               "--db", "/path/to/fssa-policy-library-mcp/data/sara.db"]
    }
  }
}
```

Any client that accepts a remote MCP URL:

```
http://<server-address>:8401/mcp
```

A public HTTPS address will accompany the public launch. The
current testing build runs on a home network / tailnet only.

## Client and model compatibility

MCP is a standard protocol; each application sets its own
policy for outside servers. Verified November 2026:

- **Claude:** custom connectors on all plans; the free plan is
  limited to one custom connector. Claude Code accepts the
  server as well.
- **Muse:** connectors are a core capability, and an agent can
  add the connection from the prompt above.
- **ChatGPT:** custom servers require Developer Mode, available
  on paid plans only (Plus $20/mo and above, web). Free accounts
  can use only servers listed by OpenAI.
- **Grok:** custom connectors on paid plans (approximately
  $30/mo) at grok.com/connectors.
- **Open clients** (Cline, Continue, Cherry Studio) accept any
  MCP server and can also run models such as DeepSeek through
  the user's own keys.
- **The DeepSeek application** accepts no outside connections.
  DeepSeek models remain usable through the open clients above.
- **Model guidance:** a current frontier-class model is
  recommended for questions involving money or eligibility.
  Smaller models are adequate for direct section lookups.

## Example queries

- "What is the resource limit for Indiana Medicaid, and which
  section states it?"
- "Open section 2615.10.05. What does it say about joint bank
  accounts?"
- "What figures exist for the community spouse resource
  allowance, and when did they take effect?"

A compliant client searches, opens the relevant section, and
answers with the section number and source link attached. The
server includes a citation in every result.

## Layout

```
src/
  server.py       the MCP server (tools + the rules_check prompt)
  retrieval.py    search, section, figure, and document lookups
  build_index.py  builds data/sara.db from the corpus files
  term_sheet.py   plain-language to manual-term mappings
  expansion.py    query expansion terms
  doc_labels.py   source authority and status labels
  phase3_rank.py  authority-aware section ranking
  section_rank.py section-number routing and aliases
  named_figures.py named figure registry lookups
  figure_dates.py figure effective-date handling (build time)
data/             corpus + registries + the built index (not in git)
start.sh          runs the hosted (HTTP) form
```

## One library, two doors

The FSSA Policy Library is a single project with one corpus
and two doors: the public search site, which also packages
found sections for pasting into any AI chat, and this MCP
server, for AI applications that accept connectors. One
weekly build feeds both.

## License

MIT. The policy documents themselves are public records of the
State of Indiana and the U.S. federal government.
