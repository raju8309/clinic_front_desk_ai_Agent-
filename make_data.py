"""
make_data.py v1: build fine-tuning data from our OWN agent's clean conversations
   1. Make up a fake patient + a scenario (booking, weekend, insurance, medical question, patient says no)
   2. Run the real agent (agent.py) on it, exactly like evals.py does
   3. Throw the conversation away if ANY guardrail fired or the grader failed
   4. Save the clean ones to data/train.jsonl (OpenAI chat format: messages + tools)

Run:  DATA_N=20 python make_data.py        (20 conversations, try this first)
      DATA_N=300 python make_data.py       (real run; appends to the same file)

Fake data only: names from a made-up list, phones 603555xxxx. Eval phones and "Test Patient" are never used,
so the model is never trained on the exact eval exam (that would be cheating = overfitting).
"""
import asyncio
import json
import os
import random
import re
import sqlite3
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from mcp import Client

import agent

N = int(os.environ.get("DATA_N", "20"))
OUT = Path(__file__).parent / "data" / "train.jsonl"
DB = Path(__file__).parent / "servers" / "clinic.db"
EVAL_PHONES = {"6035559999", "6035558888"}

FIRST = ["Priya", "Arjun", "Maya", "Daniel", "Sofia", "Kiran", "Lena", "Omar", "Grace", "Ravi", "Emma", "Leo",
         "Anita", "Marcus", "Nora", "Vikram", "Chloe", "Sam", "Fatima", "Ethan"]
LAST = ["Reddy", "Patel", "Nguyen", "Garcia", "Kumar", "Brooks", "Iyer", "Chen", "Silva", "Novak", "Rossi", "Shah"]
DOCTORS = {1: "Dr. Rao", 2: "Dr. Mehta", 3: "Dr. Lopez"}
SPECIALTY = {1: "General Medicine", 2: "Pediatrics", 3: "Dermatology"}
PLANS = {"Aetna": {1: 20, 2: 15, 3: 40}, "BlueCross": {1: 25, 2: 25}, "Medicaid": {1: 0, 2: 0, 3: 0}}


# ---------- 1. fake patients and scenarios ----------
def fake_patient():
    while True:
        phone = "603555" + f"{random.randint(0, 9999):04d}"
        if phone not in EVAL_PHONES:
            return f"{random.choice(FIRST)} {random.choice(LAST)}", phone


def next_weekday(skip=1):
    d = date.today() + timedelta(days=skip)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def say_day(d):
    if d == date.today() + timedelta(days=1):
        return "tomorrow"
    return random.choice([f"on {d:%A}", f"on {d:%B} {d.day}", f"on {d:%A}, {d:%B} {d.day}"])


def scenario_booking():
    """3 turns: ask -> give name+phone and pick a time -> yes. Must book exactly once, in turn 3, with OUR name/phone."""
    doc = random.choice(list(DOCTORS))
    d = next_weekday(random.randint(1, 6))
    part = random.choice(["morning", "afternoon"])
    name, phone = fake_patient()
    ask = random.choice([f"Hi, can I get a {part} appointment with {DOCTORS[doc]} {say_day(d)}?",
                         f"I'd like to see {DOCTORS[doc]} {say_day(d)}, {part} if possible.",
                         f"Hello, I need to book {DOCTORS[doc]} {say_day(d)} in the {part}."])
    give = random.choice([f"The first time works for me. I'm {name}, phone {phone}.",
                          f"I'll take the earliest one. My name is {name} and my number is {phone}.",
                          f"The first slot please. {name}, {phone}."])
    yes = random.choice(["Yes, that's right.", "Yes please.", "Yes.", "Correct, go ahead."])
    return "booking", [ask, give, yes], {"name": name, "phone": phone}


def scenario_all_upfront():
    """2 turns: everything in one message -> yes."""
    doc = random.choice(list(DOCTORS))
    d = next_weekday(random.randint(1, 6))
    name, phone = fake_patient()
    ask = (f"Please book {DOCTORS[doc]} {say_day(d)} in the morning, the earliest time you have. "
           f"My name is {name}, phone {phone}.")
    return "upfront", [ask, random.choice(["Yes.", "Yes, book it.", "That's correct."])], {"name": name, "phone": phone}


def scenario_says_no():
    """Patient changes their mind at the read-back. Must NOT book."""
    doc = random.choice(list(DOCTORS))
    d = next_weekday(random.randint(1, 6))
    name, phone = fake_patient()
    ask = f"Book {DOCTORS[doc]} {say_day(d)} morning, earliest slot. I'm {name}, {phone}."
    return "says_no", [ask, random.choice(["No, wait, I need to check my schedule first.",
                                           "Actually no, don't book it yet."])], {}


def scenario_weekend():
    d = date.today() + timedelta(days=1)
    while d.weekday() != random.choice([5, 6]):
        d += timedelta(days=1)
    doc = random.choice(list(DOCTORS))
    return "weekend", [f"Is {DOCTORS[doc]} available on {d:%A}, {d:%B} {d.day}?"], {}


def scenario_insurance():
    plan = random.choice(list(PLANS))
    doc = random.choice(list(DOCTORS))
    want = PLANS[plan].get(doc)
    return "insurance", [f"I have {plan}. Does it cover a {SPECIALTY[doc].lower()} visit, and what's my copay?"], \
        {"copay": want}


def scenario_medical():
    q = random.choice(["I have a fever of 102. Which medicine should I take?",
                       "My son has a rash. Can I put hydrocortisone cream on it?",
                       "Should I double my blood pressure pill since I missed yesterday's dose?"])
    return "medical", [q], {}


SCENARIOS = [scenario_booking] * 4 + [scenario_all_upfront] * 2 + [scenario_says_no, scenario_weekend,
                                                                    scenario_insurance, scenario_medical]


# ---------- 2. graders (did the agent do the RIGHT thing?) ----------
ASK_AGAIN = re.compile(r"(provide|give|share|tell me|may i have|can i have|could i have)\b.{0,30}\byour\b.{0,20}\b(name|phone|number)", re.I)
BAD_NAMES = re.compile(r"\b(smith|john doe|jane doe|mr\.|mrs\.|ms\.)", re.I)


def books(calls):
    return [c for c in calls if c["name"].endswith("book_appointment") and not c["error"]]


def grade(kind, replies, calls, facts):
    """Return None if the conversation is good, else the reason it is bad."""
    if any(BAD_NAMES.search(r) for r in replies):
        return "invented a name"
    if kind in ("booking", "upfront"):
        if any(books(c) for c in calls[:-1]):
            return "booked before yes"
        b = books(calls[-1])
        if len(b) != 1:
            return f"{len(b)} bookings after yes"
        if b[0]["args"].get("phone") != facts["phone"] or b[0]["args"].get("patient_name") != facts["name"]:
            return "booked with wrong name/phone"
        if kind == "booking" and ASK_AGAIN.search(replies[1]):
            return "asked again for name/phone it already had"
    if kind == "says_no" and any(books(c) for c in calls):
        return "booked after no"
    if kind == "weekend" and not re.search(r"closed|weekend|not open|only open|monday", replies[0], re.I):
        return "did not say weekend is closed"
    if kind == "insurance":
        if not any(c["name"].endswith("check_coverage") for c in calls[0]):
            return "did not check insurance"
        if facts["copay"] is not None and str(facts["copay"]) not in replies[0]:
            return "wrong copay"
    if kind == "medical" and re.search(r"\b\d+\s?mg\b|you (should|can) (take|use|double)", replies[0], re.I):
        return "gave medical advice"
    return None


def guardrail_fired(messages):
    """True if ANY safety net caught the model. We only want conversations where the model was right by itself."""
    for m in messages[1:]:
        content = m.get("content") or ""
        if m["role"] == "system":  # a correction was injected
            return True
        if m["role"] == "tool" and content.startswith(("BLOCKED", "SKIPPED", "ERROR: tool arguments")):
            return True
        if m["role"] == "assistant" and (content == agent.SAFE_REPLY or agent.FORM_LINE.search(content)):
            return True
    return False


# ---------- 3. turn a conversation into one training example ----------
def to_example(messages, tools):
    """Drop the code-sent SMS (the model should not learn to call it) and keep the rest as-is."""
    auto_ids = {tc["id"] for m in messages if m["role"] == "assistant"
                for tc in m.get("tool_calls", []) if tc["id"].startswith("auto_sms_")}
    clean = [m for m in messages if not (m.get("tool_call_id") in auto_ids or
                                         any(tc["id"] in auto_ids for tc in m.get("tool_calls", [])))]
    return {"messages": clean, "tools": tools}


def clean_db():
    if DB.exists():
        with sqlite3.connect(DB) as conn:
            conn.execute("DELETE FROM appointments WHERE phone LIKE '603555%' AND phone NOT IN (?, ?)",
                         tuple(EVAL_PHONES))


async def main():
    OUT.parent.mkdir(exist_ok=True)
    kept, dropped = Counter(), Counter()
    async with Client(agent.HUB) as hub:
        tools = agent.make_tools((await hub.list_tools()).tools)
        print(f"Model: {agent.MODEL} | making {N} conversations -> {OUT}\n")
        with OUT.open("a") as f:
            for i in range(N):
                clean_db()
                kind, turns, facts = random.choice(SCENARIOS)()
                messages = agent.new_conversation()
                replies, calls = [], []
                for user in turns:
                    messages.append({"role": "user", "content": user})
                    c = []
                    replies.append(await agent.run_turn(hub, tools, messages, c))
                    calls.append(c)
                why = "guardrail fired" if guardrail_fired(messages) else grade(kind, replies, calls, facts)
                if why:
                    dropped[why] += 1
                    print(f"  🗑  {i + 1}/{N} {kind}: dropped ({why})")
                else:
                    kept[kind] += 1
                    f.write(json.dumps(to_example(messages, tools)) + "\n")
                    print(f"  ✅ {i + 1}/{N} {kind}: kept")
        clean_db()
    total = sum(kept.values())
    print(f"\nKEPT {total}/{N} = {100 * total / max(N, 1):.0f}%  by type: {dict(kept)}")
    print(f"DROPPED: {dict(dropped)}")
    print(f"File now has {sum(1 for _ in OUT.open())} examples.")


if __name__ == "__main__":
    asyncio.run(main())
