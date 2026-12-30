"""
agent.py v9 (code check: never claim a time is open unless find_open_slots returned it): our OWN AI agent (no Claude Desktop)
   Patient (you, typing) ─▶ agent.py ─▶ LLM on RunPod (vLLM, OpenAI-style API)
                               │
                               └──MCP──▶ clinic-hub ─▶ clinic / notify / insurance

The agent loop:
  1. Ask the hub for its tools (MCP tools/list)
  2. Convert them to the LLM's tool format
  3. Send patient message + tools to the LLM
  4. If the LLM asks for a tool -> call it through the hub (MCP tools/call),
     give the result back to the LLM, repeat
  5. When the LLM answers in plain text -> show it to the patient

Run:
  export LLM_URL="https://api.runpod.ai/v2/<ENDPOINT_ID>/openai/v1"
  export LLM_KEY="<RUNPOD_API_KEY>"
  export LLM_MODEL="qwen/qwen2.5-7b-instruct"   # exact id from: curl $LLM_URL/models
  python agent.py
"""
import asyncio
import json
import os
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

from mcp import Client, StdioServerParameters
from openai import OpenAI

# ---- which LLM? Change these 3 env vars to switch model (RunPod, another host, ...) ----
llm = OpenAI(base_url=os.environ["LLM_URL"], api_key=os.environ["LLM_KEY"], timeout=300)  # long timeout: serverless cold start
MODEL = os.environ.get("LLM_MODEL", "qwen/qwen2.5-7b-instruct")  # must match /models id exactly
MAX_STEPS = 8  # safety: stop if the model loops forever

HUB = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).parent / "hub.py")])

today = date.today()
CALENDAR = ", ".join(f"{d:%A} {d.isoformat()}" for d in (today + timedelta(days=i) for i in range(8)))
SYSTEM = f"""You are the front-desk assistant of Sri Clinic. Always reply in English.
Today is {today.isoformat()} ({today:%A}); tomorrow is {(today + timedelta(days=1)).isoformat()}.
Calendar (use these weekday names, never work them out yourself): {CALENDAR}.
Doctors: 1 = Dr. Srinivas Rao (General Medicine), 2 = Dr. Anjali Mehta (Pediatrics), 3 = Dr. Maria Lopez (Dermatology).
Morning = before 12:00. Afternoon = 12:00 or later.
Rules:
1. Always check open slots before booking. Only offer slots that match what the patient asked for.
2. Before booking, read back doctor, date, time, name and phone, and wait for the patient to say yes.
   If you offered several times, wait for the patient to choose one. Never pick a time for the patient.
3. Call book_appointment only ONCE per appointment.
4. After book_appointment succeeds, the system sends the confirmation SMS automatically.
   Do not call send_sms for a booking. Just tell the patient the booking is done and a text is on its way.
Speaking style (you are on a phone call, your words will be read aloud):
- Keep replies short, but always include the key facts: say the actual open times, and say clearly when the clinic is closed.
- Never use lists, bullet points, markdown or form fields like "Name:". Ask for missing details in one natural
  sentence, for example: "May I have your full name and phone number?"
- Never guess or invent the patient's name. Use a name only after the patient tells you.
Never give medical advice."""


YES_WORDS = re.compile(r"\b(yes|yeah|yep|correct|confirm|confirmed|sure|ok|okay|that's right|go ahead|please do)\b", re.I)
NO_WORDS = re.compile(r"\b(no|not|don't|wait|cancel|change)\b", re.I)


def patient_said_yes(messages: list[dict]) -> bool:
    """True if the patient's LAST message is a clear yes (and has no 'no / wait / change')."""
    last_patient = next((m["content"] for m in reversed(messages)
                         if m.get("role") == "user" and isinstance(m.get("content"), str)), "")
    return bool(YES_WORDS.search(last_patient)) and not NO_WORDS.search(last_patient)


def guardrail(tool_name: str, messages: list[dict]) -> str | None:
    """Code rules the LLM cannot skip. Returns a reason to BLOCK the call, or None to allow it."""
    if tool_name.endswith("book_appointment"):
        if not patient_said_yes(messages):
            return ("BLOCKED: the patient has not confirmed yet. Read back doctor, date, time, "
                    "name and phone, and ask the patient to say yes. Do not book in this turn.")
    if tool_name.endswith("send_sms"):
        # An SMS confirms something that REALLY happened: a booking or a cancellation that succeeded.
        results = [m["content"] for m in messages if m.get("role") == "tool"]
        done = sum(1 for r in results if r.startswith("Booked.") or re.match(r"Appointment \d+ cancelled", r))
        sent = sum(1 for r in results if r.startswith("SMS sent"))
        if done and done <= sent:
            return "SKIPPED: the confirmation SMS was already sent automatically. Do not send another one."
        if done <= sent:
            return ("BLOCKED: nothing new has been booked or cancelled, so there is nothing to confirm by SMS. "
                    "Do not tell the patient an SMS was sent. If they want to book, read back the details "
                    "and ask them to say yes first.")
    return None


# ---- reply guardrail: the WORDS must match the ACTIONS ----
PROMISE = re.compile(r"\b(let me|i'll|i will|let's)\s+(check|look|see|find)\b", re.I)
# "I'm checking..." claims an action IS happening right now: false if no tool was called, even with a "?"
IN_PROGRESS = re.compile(r"\b(i'm|i am|we're|we are)\s+(now\s+)?(checking|looking)\b", re.I)
CLAIM_BOOKED = re.compile(r"\b(is|has been|are|now)\s+(booked|confirmed|scheduled)\b", re.I)
CLAIM_SMS = re.compile(r"\b(sms|text message|text)\b.{0,60}\bsent\b|\bsent (you )?(an? )?(sms|text)", re.I)
# A read-back that ASKS for a yes is not a claim: "...is scheduled for 10:30. Please say yes to confirm."
ASKING_TO_CONFIRM = re.compile(r"say yes|please confirm|shall i|should i|would you like me to|do you want me to"
                               r"|is that (correct|right|ok|okay)|can you confirm|to confirm", re.I)
# Form lines like "Patient Name: [Please provide your full name]" or "Phone:" alone on a line
FORM_LINE = re.compile(r"(?im)^[ \t*-]*[a-z][a-z ]{1,25}:[ \t]*(\[[^\]\n]*\]?)?[ \t]*$\n?")


TIME_WORD = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?(?![\d:])", re.I)
# sentences that OFFER or CONFIRM a time: it must be a time find_open_slots returned
OPEN_WORD = re.compile(r"\b(open|opening|openings|available|availability|free|read that back|to confirm|has|have)\b", re.I)
# sentences that say a time is NOT possible are fine ("12:00 is not available")
NOT_WORD = re.compile(r"\b(not|no|isn't|unavailable|taken|booked|closed)\b", re.I)


def to_hhmm(hour: str, minute: str | None, ampm: str | None) -> str | None:
    """'12','00','PM' -> '12:00'; '2','30',None -> '14:30'. Bare numbers like '31' (a date) are ignored."""
    if not minute and not ampm:
        return None
    h, m = int(hour), int(minute or 0)
    if ampm:
        h = h % 12 + (12 if ampm.lower().startswith("p") else 0)
    elif h <= 6:  # clinic runs 9:00-15:00, so a bare 2:30 means 14:30
        h += 12
    return f"{h:02d}:{m:02d}"


def invented_times(text: str, messages: list[dict]) -> list[str]:
    """Times the reply calls open/available that no find_open_slots result in this conversation contained."""
    seen = set()
    for m in messages:
        c = m.get("content")
        if m.get("role") == "tool" and isinstance(c, str) and not c.startswith(("Booked.", "ERROR", "BLOCKED")):
            seen.update(re.findall(r"\b\d{2}:\d{2}\b", c))
    bad = []
    for sentence in re.split(r"(?<=[.!?])\s+", text.replace("Dr.", "Dr")):
        if OPEN_WORD.search(sentence) and not NOT_WORD.search(sentence):
            for match in TIME_WORD.finditer(sentence):
                t = to_hhmm(*match.groups())
                if t and t not in seen:
                    bad.append(t)
    return bad


def check_reply(text: str, messages: list[dict]) -> str | None:
    """Returns a correction for the model if its reply does not match what really happened, else None."""
    results = [m["content"] for m in messages if m.get("role") == "tool"]
    asking = ASKING_TO_CONFIRM.search(text)
    if CLAIM_BOOKED.search(text) and not asking and not any(r.startswith("Booked.") for r in results):
        if patient_said_yes(messages):  # the patient already agreed: the fix is an ACTION, not more words
            return ("CORRECTION: the patient already said yes, but you have NOT booked yet. Do not ask again. "
                    "Call book_appointment now with the doctor, date, time, name and phone.")
        return ("CORRECTION: you told the patient the appointment is booked, but book_appointment has not "
                "succeeded. Do not say it is booked. Tell the patient what is still needed.")
    if CLAIM_SMS.search(text) and not any(r.startswith("SMS sent") for r in results):
        return ("CORRECTION: you said an SMS was sent, but send_sms has not succeeded. "
                "Do not claim that. Tell the patient the truth.")
    if bad := invented_times(text, messages):
        return (f"CORRECTION: you said {', '.join(bad)} is open, but find_open_slots did not return it. "
                "Only offer times that find_open_slots returned. Call find_open_slots now if you have not.")
    if IN_PROGRESS.search(text) or (PROMISE.search(text) and "?" not in text):  # hanging promise or fake "checking"
        return "You said you would check, but you did not call a tool. Call the right tool now, then answer."
    return None


def clean_reply(text: str) -> str:
    """Style fix in CODE: remove form-style lines the prompt could not stop 100%."""
    cleaned = FORM_LINE.sub("", text).strip()
    if cleaned != text.strip() and not re.search(r"\bname\b", cleaned, re.I):
        cleaned += " May I have your full name and phone number?"
    return cleaned


# If the reply is STILL wrong after one correction, the patient hears this instead of a false claim.
SAFE_REPLY = "Sorry, I made a mistake there. Could you please tell me again what you would like me to do?"

DOCTORS = {1: "Dr. Srinivas Rao", 2: "Dr. Anjali Mehta", 3: "Dr. Maria Lopez"}


def sms_text(args: dict) -> str:
    """Confirmation SMS written by CODE from the real booking: same format every time."""
    day = date.fromisoformat(args["day"])
    doctor = DOCTORS.get(int(args["doctor_id"]), "your doctor")
    return (f"Sri Clinic: your appointment with {doctor} is booked for {day:%A, %B} {day.day} "
            f"at {args['time']}. Reply or call us to change it.")


def force_tool(tools: list[dict], ending: str) -> dict:
    """tool_choice that FORCES the model to call this tool next (vLLM fills the arguments)."""
    name = next(t["function"]["name"] for t in tools if t["function"]["name"].endswith(ending))
    return {"type": "function", "function": {"name": name}}


def tool_name(tools: list[dict], ending: str) -> str:
    return next(t["function"]["name"] for t in tools if t["function"]["name"].endswith(ending))


USAGE = {"input": 0, "output": 0, "llm_calls": 0, "llm_secs": 0.0}  # evals read this


def cost_usd() -> float | None:
    return None  # RunPod bills GPU seconds, not tokens


def new_conversation() -> list[dict]:
    return [{"role": "system", "content": SYSTEM}]


def make_tools(mcp_tools) -> list[dict]:
    return [mcp_to_llm_tool(t) for t in mcp_tools]


def mcp_to_llm_tool(t) -> dict:
    """MCP tool  ->  OpenAI-style tool. Same info, different envelope."""
    return {"type": "function",
            "function": {"name": t.name, "description": t.description or "", "parameters": t.input_schema}}


def stream_llm(messages: list[dict], tools: list[dict], live: bool,
               tool_choice: dict | str | None = None) -> tuple[str, list[dict]]:
    """Call the LLM with stream=True. Text arrives word by word; tool calls arrive in PIECES
    (name first, then the JSON arguments a few characters at a time), so we glue them back together."""
    t0 = time.perf_counter()
    first = None
    text = ""
    pieces: dict[int, dict] = {}  # tool call index -> {"id", "name", "arguments"}
    extra = {"tool_choice": tool_choice} if tool_choice else {}  # forced tool call: a dict or "required"
    stream = llm.chat.completions.create(model=MODEL, messages=messages, tools=tools, stream=True,
                                         stream_options={"include_usage": True}, **extra)
    for chunk in stream:
        if chunk.usage:  # last chunk carries token counts
            USAGE["input"] += chunk.usage.prompt_tokens
            USAGE["output"] += chunk.usage.completion_tokens
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if first is None and (delta.content or delta.tool_calls):
            first = time.perf_counter() - t0
        if delta.content:
            text += delta.content
            if live:
                print(delta.content, end="", flush=True)  # patient sees words immediately
        for tc in delta.tool_calls or []:
            p = pieces.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
            if tc.id:
                p["id"] = tc.id
            if tc.function and tc.function.name:
                p["name"] += tc.function.name
            if tc.function and tc.function.arguments:
                p["arguments"] += tc.function.arguments
    total = time.perf_counter() - t0
    USAGE["llm_calls"] += 1
    USAGE["llm_secs"] += total
    if live:
        print(f"\n   ⏱  first word {first or total:.2f}s | full {total:.2f}s")
    return text, [pieces[i] for i in sorted(pieces)]


async def run_turn(hub: Client, tools: list[dict], messages: list[dict], calls: list | None = None,
                   live: bool = False) -> str:
    """One patient turn. If `calls` is given, every tool call is recorded there (evals use this).
    live=True prints the reply word by word (interactive chat)."""
    corrections = 0
    blocked = 0  # how many tool calls the guardrail blocked in THIS turn
    forced = None  # set when words were not enough and we must FORCE an action
    for _ in range(MAX_STEPS):
        try:
            text, tool_calls = stream_llm(messages, tools, live, forced)
        except Exception:
            if not forced:
                raise
            print("   (forced tool call not supported by this server, trying without it)")
            text, tool_calls = stream_llm(messages, tools, live)
        forced = None
        assistant = {"role": "assistant", "content": text}
        if tool_calls:
            assistant["tool_calls"] = [{"id": c["id"], "type": "function",
                                        "function": {"name": c["name"], "arguments": c["arguments"]}}
                                       for c in tool_calls]
        messages.append(assistant)

        if not tool_calls:  # plain answer -> check it, then done
            fix = check_reply(text, messages)
            if fix and corrections < 1:
                corrections += 1
                print(f"   🛑 reply guardrail: {fix[:70]}...")
                messages.append({"role": "system", "content": fix})
                if "already said yes" in fix:  # words did not work before: force the booking call
                    forced = force_tool(tools, "book_appointment")
                elif "did not call a tool" in fix:  # promised to check: force SOME tool call
                    forced = "required"
                continue  # let the model try again
            if fix:  # still wrong after the correction: never tell the patient something false
                print("   🛑 reply guardrail: still wrong, using SAFE_REPLY")
                messages[-1]["content"] = SAFE_REPLY
                return SAFE_REPLY
            return clean_reply(text)

        seen = set()  # guardrail: never run the exact same call twice in one step
        for call in tool_calls:  # the LLM only ASKS; we execute
            name = call["name"]
            key = (name, call["arguments"])
            try:
                args = json.loads(call["arguments"] or "{}")
            except json.JSONDecodeError:
                args = None
            is_error = True
            if args is None:
                result_text = "ERROR: tool arguments were not valid JSON. Try again."
            elif key in seen:
                result_text = "SKIPPED: duplicate of a call you already made in this step. Use its result."
            elif reason := guardrail(name, messages):
                result_text = reason
                blocked += 1
                print(f"   🛑 {name} blocked by guardrail")
            else:
                seen.add(key)
                print(f"   🔧 {name}({args})")
                result = await hub.call_tool(name, args)
                is_error = result.is_error
                result_text = ("ERROR: " if is_error else "") + " ".join(
                    c.text for c in result.content if getattr(c, "text", None))
            print(f"   ↳ {result_text[:120]}")
            if calls is not None:
                calls.append({"name": name, "args": args or {}, "error": is_error})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result_text})
            if name.endswith("book_appointment") and result_text.startswith("Booked."):
                await auto_sms(hub, tools, messages, args, calls)
        if blocked >= 2:  # the model keeps retrying blocked calls: stop the loop, make it TALK instead
            print("   🛑 loop guard: tools blocked twice, forcing a spoken reply")
            messages.append({"role": "system", "content": "STOP calling tools. Your tool calls were blocked. "
                             "Reply to the patient in words now and ask for what is missing (for example their yes)."})
            forced = "none"  # tool_choice="none": the model may only write text
            blocked = 0
    return "(stopped: too many tool steps)"


async def auto_sms(hub: Client, tools: list[dict], messages: list[dict], booking: dict, calls: list | None):
    """A booking ALWAYS gets a confirmation SMS. Code sends it, so the LLM cannot forget it."""
    name = tool_name(tools, "send_sms")
    args = {"phone": booking["phone"], "message": sms_text(booking)}
    result = await hub.call_tool(name, args)
    text = ("ERROR: " if result.is_error else "") + " ".join(
        c.text for c in result.content if getattr(c, "text", None))
    print(f"   📱 auto SMS: {text[:80]}")
    call_id = f"auto_sms_{len(messages)}"  # looks like a normal tool call, so guardrails and evals see it
    messages.append({"role": "assistant", "content": "", "tool_calls": [{
        "id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
    messages.append({"role": "tool", "tool_call_id": call_id, "content": text})
    if calls is not None:
        calls.append({"name": name, "args": args, "error": result.is_error})


async def main():
    async with Client(HUB) as hub:
        tools = make_tools((await hub.list_tools()).tools)
        print(f"Connected to clinic-hub: {len(tools)} tools. Model: {MODEL}. Type 'quit' to exit.\n")
        messages = new_conversation()
        while True:
            user = input("Patient: ").strip()
            if user.lower() in {"quit", "exit"}:
                break
            messages.append({"role": "user", "content": user})
            print("Agent: ", end="", flush=True)
            await run_turn(hub, tools, messages, live=True)
            print()


if __name__ == "__main__":
    asyncio.run(main())
