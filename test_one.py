"""Test ONE MCP server: start it, list its tools, optionally call one.
Usage:
  python test_one.py servers/clinic_server.py
  python test_one.py servers/clinic_server.py find_open_slots '{"doctor_id": 1, "day": "2026-12-09"}'
"""
import asyncio
import json
import sys

from mcp import Client, StdioServerParameters


async def main():
    server = StdioServerParameters(command=sys.executable, args=[sys.argv[1]])
    async with Client(server) as client:
        tools = await client.list_tools()
        print("Tools:")
        for t in tools.tools:
            print("  -", t.name)
        if len(sys.argv) > 2:
            name, args = sys.argv[2], json.loads(sys.argv[3])
            result = await client.call_tool(name, args)
            text = " ".join(c.text for c in result.content)
            print(f"\n{name} ->", "ERROR:" if result.is_error else "", text)


asyncio.run(main())