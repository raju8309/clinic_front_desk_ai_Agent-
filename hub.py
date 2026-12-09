"""
clinic-hub: an MCP AGGREGATOR
One MCP server that the AI connects to. Behind it, the hub is itself an
MCP CLIENT of many servers.

   AI ──MCP──▶ clinic-hub ──MCP──▶ clinic    (appointments)
                            ├────▶ notify    (SMS)
                            └────▶ insurance (coverage)

The hub does 5 jobs:
  1. CONNECT   to every server at startup
  2. DISCOVER  their tools and NAMESPACE them  (clinic__book_appointment)
  3. ROUTE     each tool call to the right server
  4. POLICY    decide which tools the AI may see (read-only mode)
  5. AUDIT     log every call in one place
"""
import json
import logging
import os
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime
from pathlib import Path

from mcp import Client, StdioServerParameters, types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

HERE = Path(__file__).parent
logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="[hub] %(message)s")
log = logging.getLogger("hub")

# ---------- CONFIG: add a new tool server = add one line here ----------
DOWNSTREAM = {
    "clinic": StdioServerParameters(command=sys.executable, args=[str(HERE / "servers/clinic_server.py")]),
    "notify": StdioServerParameters(command=sys.executable, args=[str(HERE / "servers/notify_server.py")]),
    "insurance": StdioServerParameters(command=sys.executable, args=[str(HERE / "servers/insurance_server.py")]),
}
SEP = "__"  # clinic + __ + book_appointment
READ_ONLY = os.environ.get("HUB_READ_ONLY") == "1"  # policy switch
AUDIT_LOG = HERE / "hub_audit.log"


# ---------- 1. CONNECT + 2. DISCOVER (runs once at startup) ----------
@asynccontextmanager
async def lifespan(_server):
    clients: dict[str, Client] = {}
    tools: dict[str, tuple[str, types.Tool]] = {}  # public name -> (server, original tool)
    async with AsyncExitStack() as stack:
        for name, params in DOWNSTREAM.items():
            try:
                client = await stack.enter_async_context(Client(params))
                listed = await client.list_tools()
            except Exception as exc:
                # Failure isolation: one broken server must not kill the hub.
                log.warning("could not connect to %s: %s", name, exc)
                continue
            clients[name] = client
            for t in listed.tools:
                public = f"{name}{SEP}{t.name}"
                tools[public] = (name, t)
            log.info("connected %s (%d tools)", name, len(listed.tools))
        yield {"clients": clients, "tools": tools}


def allowed(tool: types.Tool) -> bool:
    """4. POLICY: in read-only mode only tools marked readOnlyHint are visible."""
    if not READ_ONLY:
        return True
    return bool(tool.annotations and tool.annotations.read_only_hint)


# ---------- tools/list: show the merged, namespaced list ----------
async def list_tools(ctx, params) -> types.ListToolsResult:
    out = []
    for public, (server, t) in sorted(ctx.lifespan_context["tools"].items()):
        if allowed(t):
            out.append(t.model_copy(update={"name": public, "description": f"[{server}] {t.description}"}))
    return types.ListToolsResult(tools=out)


# ---------- tools/call: 3. ROUTE + 5. AUDIT ----------
async def call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
    entry = ctx.lifespan_context["tools"].get(params.name)
    if entry is None or not allowed(entry[1]):
        return types.CallToolResult(content=[types.TextContent(type="text", text=f"Unknown tool: {params.name}")], is_error=True)
    server, tool = entry
    client: Client = ctx.lifespan_context["clients"][server]
    result = await client.call_tool(tool.name, params.arguments or {})  # forward with ORIGINAL name
    with AUDIT_LOG.open("a") as f:
        f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "tool": params.name,
                            "args": params.arguments, "is_error": result.is_error}) + "\n")
    log.info("%s -> %s.%s (error=%s)", params.name, server, tool.name, result.is_error)
    return result


hub = Server("clinic-hub", lifespan=lifespan, on_list_tools=list_tools, on_call_tool=call_tool)


async def main():
    async with stdio_server() as (read, write):
        await hub.run(read, write, hub.create_initialization_options())


if __name__ == "__main__":
    import anyio
    anyio.run(main)