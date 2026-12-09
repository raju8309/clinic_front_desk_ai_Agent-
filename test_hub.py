"""Talk to the hub like an AI app would (no LLM yet): list tools, then
run the Ravi story across THREE servers through ONE connection."""
import asyncio
import os
import sys
from datetime import date, timedelta
from pathlib import Path

from mcp import Client, StdioServerParameters

HUB = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).parent / "hub.py")],
                             env=dict(os.environ))  # pass HUB_READ_ONLY etc. to the hub


def next_weekday() -> str:
    d = date.today() + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d.isoformat()


def text(result) -> str:
    return ("ERROR: " if result.is_error else "") + " | ".join(c.text for c in result.content)


async def main():
    async with Client(HUB) as hub:
        tools = await hub.list_tools()
        print("ONE server, tools from MANY servers:")
        for t in tools.tools:
            print("  -", t.name)

        day = next_weekday()
        print("\n1.", text(await hub.call_tool("insurance__check_coverage", {"plan": "Aetna", "specialty": "General Medicine"})))
        print("2.", text(await hub.call_tool("clinic__find_open_slots", {"doctor_id": 1, "day": day})))
        print("3.", text(await hub.call_tool("clinic__book_appointment", {"doctor_id": 1, "day": day, "time": "10:30",
                                                                          "patient_name": "Ravi", "phone": "6035550199"})))
        print("4.", text(await hub.call_tool("notify__send_sms", {"phone": "6035550199",
                                                                  "message": f"Ravi garu, Dr. Rao tho {day} 10:30 ki appointment confirm."})))
        print("5.", text(await hub.call_tool("notify__send_sms", {"phone": "12345", "message": "hi"})))


asyncio.run(main())