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

## New to AI? Start here

You do not need to install anything, and you do not need to know
how any of this works. You need an AI app on your phone or
computer and one of the prompts below. Copy a prompt, paste it
into the app, and the AI walks you through the rest, or does it
for you.

**The free doors come first.** SARA costs nothing to use. The
only question is which AI app you already have, because each app
decides for itself whether it accepts outside tools like this
one. Checked November 2026:

- **Claude, free plan: works.** Claude lets free accounts add
  one custom connector, and one is all SARA needs. Pro ($20/mo)
  removes the limit.
- **ChatGPT, free plan: does not work.** Adding your own server
  needs Developer Mode, which is paid only. Plus ($20/mo) has it.
- **Grok, free plan: does not work.** Custom connectors are on
  the paid plans (about $30/mo).
- **Muse (an AI agent that acts for you): works.** An agent
  like Muse sets the whole thing up itself when you hand it
  the prompt below. Nothing for you to configure.

Every app below connects the same way underneath: it talks to
the SARA server at a web address and calls its tools. The public
address will be posted at the top of this page at launch. Until
then, the prompts still work with any running copy of the
server, including one your agent sets up for you (see
"Run it yourself" further down).

### The Muse prompt (an agent does everything)

Paste this into Muse, or any AI agent that can work on your
computer:

> Set up the SARA MCP server for me and connect yourself to it,
> so I can ask you questions about Indiana Medicaid and FSSA
> policy and get answers from the actual policy manuals.
>
> The project is here: https://github.com/jamescordrey-ops/sara-mcp
> Read its README first. Then:
>
> 1. Get the server and its data files onto this machine (or
>    point me at the hosted address if one is listed in the
>    README).
> 2. Install what it needs (Python 3.12 or newer), build its
>    search index from the data files, and start it.
> 3. Connect yourself to it as an MCP connector, on its HTTP
>    address (it runs on port 8401, path /mcp). If the address
>    is only on this machine or my home network, expose it with
>    a free Cloudflare Tunnel so you can reach it, and use that
>    address.
> 4. Prove it works: look up manual section 2615.10.05 with the
>    section tool and show me its title and first lines. Then
>    ask the figure tool for the Medicaid resource limit.
> 5. From now on, when I ask about Indiana Medicaid or FSSA
>    rules, search the manuals first and answer with the section
>    number and source link attached. Always say when a rule
>    differs between applying and already being approved.
>
> Show me each step as you finish it. Ask me before you spend
> money on anything.

### The Claude prompt (free plan is fine)

Open Claude (the app or claude.ai), start a new chat, and paste
this. Claude will give you four clicks to make, then it can use
SARA in that chat and every chat after:

> I want to connect you to the SARA MCP server so you can answer
> my Indiana Medicaid questions from the official policy
> manuals. The server address is: [paste the SARA address from
> the top of this page]
>
> Walk me through adding it as a custom connector, one step at
> a time, and wait for me to confirm each step. The steps are:
> Customize, then Connectors, then Add custom connector, name it
> SARA, paste the address, and add it. My free account allows
> one custom connector, and this is the one I want.
>
> When it is connected, prove it: look up manual section
> 2615.10.05 and tell me what it covers. Then, whenever I ask
> about Indiana Medicaid or FSSA rules, search SARA first and
> answer with the section number and source link.

### The ChatGPT prompt (Plus plan, $20/mo)

ChatGPT's free plan cannot add outside servers; this needs
Plus or higher, on the web version. Paste this into ChatGPT and
it will walk you through the two settings:

> I want to connect you to the SARA MCP server so you can answer
> my Indiana Medicaid questions from the official policy
> manuals. The server address is: [paste the SARA address from
> the top of this page]
>
> Walk me through it one step at a time and wait for me to
> confirm each step:
>
> 1. Turn on Developer Mode for my account and tell me exactly
>    where the switch is on my screen.
> 2. Add the server: on the Plugins page choose Add, then
>    Create MCP App, name it SARA, and paste the address.
> 3. In this chat, turn on Developer Mode from the + menu and
>    tick SARA so you can use it here.
>
> When it is connected, prove it: look up manual section
> 2615.10.05 and tell me what it covers. Then, whenever I ask
> about Indiana Medicaid or FSSA rules, search SARA first and
> answer with the section number and source link.

### Grok (paid plan, about $30/mo)

No prompt needed; it is three clicks. On grok.com, open
**Connectors**, choose **New Connector**, then **Custom**, and
paste the SARA address from the top of this page. Grok finds
the tools itself, and you can ask it Medicaid questions in any
chat.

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

## Run it yourself

The rest of this page is the hands-on route: your own copy of
the server, on your own machine or server. Skip it unless you
want that; the prompts above are the easy way in.

### Install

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
policy, and those policies shift. Checked November 2026 (the
beginner section above has the step-by-step prompts):

- **Claude:** custom connectors on every plan. Free gets one
  custom connector, which is all SARA needs. Claude Code takes
  it too.
- **Muse:** connectors are core to it; an agent sets the whole
  connection up for you from the prompt above.
- **ChatGPT:** custom servers need Developer Mode, which is
  paid only (Plus $20/mo and up, web). The free plan can only
  use servers OpenAI lists itself.
- **Grok:** custom connectors on paid plans (about $30/mo), at
  grok.com/connectors.
- **Free open clients** (Cline, Continue, Cherry Studio) take
  any MCP server and also let you bring models like DeepSeek
  through their own keys.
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
