"""MCP smoke test: initialize, list tools, run the 5 trap searches.

Usage: python3 mcp_trap_test.py <base_url>
Prints the top hits per question so a human can sanity-check them.
"""
import json
import sys
import urllib.request

QUESTIONS = [
    "What is the resource limit for Medicaid?",
    "Does my wife's own bank account count against my asset limit?",
    "Does Medicaid cover pest control?",
    "Is there a waitlist for the CIH waiver?",
    "What happens if my wife inherits money?",
]


def main() -> int:
    base = sys.argv[1].rstrip("/")
    url = base + "/mcp"
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    class Resp:
        def __init__(self, status, headers, text):
            self.status_code = status
            self.headers = headers
            self.text = text

    def post(payload):
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(), headers=headers,
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return Resp(resp.status, resp.headers,
                            resp.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            return Resp(e.code, e.headers,
                        e.read().decode("utf-8", "replace"))

    class client:
        pass

    if True:
        r = post({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                       "clientInfo": {"name": "trap-test", "version": "1.0"}},
        })
        print("initialize:", r.status_code)
        sid = r.headers.get("mcp-session-id")
        if sid:
            headers["mcp-session-id"] = sid
        post({
            "jsonrpc": "2.0", "method": "notifications/initialized",
        })
        r = post({
            "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {},
        })
        tools = []
        for line in r.text.splitlines():
            if line.startswith("data:"):
                payload = json.loads(line[5:])
                tools = [t["name"] for t in
                         payload.get("result", {}).get("tools", [])]
        print("tools:", len(tools), tools)
        for i, q in enumerate(QUESTIONS, 3):
            r = post({
                "jsonrpc": "2.0", "id": i, "method": "tools/call",
                "params": {"name": "search_manual",
                           "arguments": {"query": q, "limit": 3}},
            })
            text = ""
            for line in r.text.splitlines():
                if line.startswith("data:"):
                    payload = json.loads(line[5:])
                    content = payload.get("result", {}).get("content", [])
                    if content:
                        text = content[0].get("text", "")
            print(f"\nQ: {q}")
            print(text[:600] if text else f"NO RESULT (http {r.status_code})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
