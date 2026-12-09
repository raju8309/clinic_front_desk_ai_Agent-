"""latency_test.py: where does the time go? Same question, with and without our tools."""
import asyncio
import time

from mcp import Client

from agent import HUB, MODEL, SYSTEM, llm, mcp_to_llm_tool

QUESTION = "Which doctor is for skin problems?"


def measure(label, messages, tools=None):
    t0 = time.perf_counter()
    first = None
    kwargs = {"tools": tools} if tools else {}
    stream = llm.chat.completions.create(model=MODEL, messages=messages, max_tokens=150, stream=True, **kwargs)
    for chunk in stream:
        delta = chunk.choices[0].delta if chunk.choices else None
        if delta and (delta.content or delta.tool_calls) and first is None:
            first = time.perf_counter() - t0
    total = time.perf_counter() - t0
    print(f"  {label}: first word {first or total:.2f}s | full reply {total:.2f}s")


async def main():
    async with Client(HUB) as hub:
        tools = [mcp_to_llm_tool(t) for t in (await hub.list_tools()).tools]
    short = [{"role": "system", "content": "You are a clinic front-desk assistant. Keep replies short."},
             {"role": "user", "content": QUESTION}]
    real = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": QUESTION}]
    measure("warm-up", short)  # wakes the worker; ignore this number
    for i in range(4):
        print(f"run {i + 1}")
        measure("A short prompt, no tools ", short)
        measure("B our SYSTEM + 5 tools   ", real, tools)


asyncio.run(main())