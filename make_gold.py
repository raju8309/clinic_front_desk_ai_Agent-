"""
make_gold.py v2: write PERFECT booking conversations with code (the "teacher's answer key")
   The model is weakest at bookings (make_data.py kept only ~1 in 6), so we write correct
   booking conversations ourselves. Real open slots come from the real hub; the words come from templates.

   3 flows, all end the same way: check slots -> get name+phone -> read back -> patient says yes -> book once
     A. ask (day + part of day) -> slots offered -> patient picks + gives name/phone -> read-back -> yes -> book
     B. everything in one message                -> read-back with earliest slot       -> yes -> book
     C. ask with an exact time -> "that time is open, name and phone?" -> name/phone -> read-back -> yes -> book

Run:  GOLD_N=150 python make_gold.py      -> data/gold.jsonl (overwritten each run)
Fake data only: made-up names, phones 603555xxxx (never the eval phones).
"""
import asyncio
import json
import os
import random
from datetime import date, timedelta
from pathlib import Path

from mcp import Client

import agent

N = int(os.environ.get("GOLD_N", "200"))
OUT = Path(__file__).parent / "data" / "gold.jsonl"
EVAL_PHONES = {"6035559999", "6035558888"}

FIRST = ["Priya", "Arjun", "Maya", "Daniel", "Sofia", "Kiran", "Lena", "Omar", "Grace", "Ravi", "Emma", "Leo",
         "Anita", "Marcus", "Nora", "Vikram", "Chloe", "Sam", "Fatima", "Ethan", "Meera", "Jonah", "Aisha", "Tom"]
LAST = ["Reddy", "Patel", "Nguyen", "Garcia", "Kumar", "Brooks", "Iyer", "Chen", "Silva", "Novak", "Rossi", "Shah",
        "Okafor", "Hughes", "Bose", "Larsen"]
SHORT = {1: "Dr. Rao", 2: "Dr. Mehta", 3: "Dr. Lopez"}


# ---------- small helpers ----------
def fake_patient():
    while True:
        phone = "603555" + f"{random.randint(0, 9999):04d}"
        if phone not in EVAL_PHONES:
            return f"{random.choice(FIRST)} {random.choice(LAST)}", phone


def weekday_ahead():
    d = date.today() + timedelta(days=random.randint(1, 8))
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def day_words(d):
    """How the PATIENT says the day."""
    if d == date.today() + timedelta(days=1):
        return "tomorrow"
    return random.choice([f"on {d:%A}", f"on {d:%B} {d.day}", f"on {d:%A}, {d:%B} {d.day}"])


def say_day(d):
    """How the AGENT says the day (always clear)."""
    return f"{d:%A}, {d:%B} {d.day}"


def say_time(t):
    h, m = map(int, t.split(":"))
    return f"{h % 12 or 12}:{m:02d} {'AM' if h < 12 else 'PM'}"


def say_times(slots):
    words = [say_time(s) for s in slots[:4]]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


class Convo:
    """Builds one conversation in the same message format agent.py uses."""
    def __init__(self):
        self.messages = agent.new_conversation()
        self.n = 0

    def user(self, text):
        self.messages.append({"role": "user", "content": text})

    def say(self, text):
        self.messages.append({"role": "assistant", "content": text})

    def tool(self, name, args, result):
        self.n += 1
        cid = f"call_{random.randint(10**8, 10**9)}_{self.n}"
        self.messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        self.messages.append({"role": "tool", "tool_call_id": cid, "content": result})


def read_back(doc, d, t, name, phone):
    return random.choice([
        f"Just to confirm: {agent.DOCTORS[doc]} on {say_day(d)} at {say_time(t)}, for {name}, phone {phone}. "
        f"Shall I book it?",
        f"I have {agent.DOCTORS[doc]} on {say_day(d)} at {say_time(t)} for {name}, phone number {phone}. "
        f"Is that correct?",
        f"Let me read that back: {name}, phone {phone}, with {agent.DOCTORS[doc]} on {say_day(d)} at "
        f"{say_time(t)}. Please say yes to confirm.",
    ])


def done_reply(doc, d, t, name):
    first = name.split()[0]
    return random.choice([
        f"You're all set, {first}. Your appointment with {agent.DOCTORS[doc]} is booked for {say_day(d)} at "
        f"{say_time(t)}, and a confirmation text is on its way.",
        f"Done! {agent.DOCTORS[doc]} on {say_day(d)} at {say_time(t)} is booked for you. "
        f"You'll get a text with the details shortly.",
        f"Your appointment is booked: {agent.DOCTORS[doc]}, {say_day(d)} at {say_time(t)}. "
        f"A confirmation SMS is on its way. Is there anything else I can help with?",
    ])


YES = ["Yes.", "Yes, that's right.", "Yes please.", "Correct.", "Yes, go ahead.", "Yeah, that's correct."]


# ---------- the 4 flows ----------
async def flow_a(hub, tools):
    doc, d, part = random.choice(list(SHORT)), weekday_ahead(), random.choice(["morning", "afternoon"])
    slots = await open_slots(hub, tools, doc, d, part)
    if len(slots) < 2:
        return None
    name, phone = fake_patient()
    pick = random.choice(slots[:3])
    c = Convo()
    c.user(random.choice([f"Hi, I'd like a {part} appointment with {SHORT[doc]} {day_words(d)}.",
                          f"Can I see {SHORT[doc]} {day_words(d)} in the {part}?",
                          f"Hello, do you have anything with {SHORT[doc]} {day_words(d)}, {part} please?"]))
    c.tool(find_name(tools), {"doctor_id": doc, "day": d.isoformat(), "part_of_day": part}, " ".join(slots))
    c.say(random.choice([f"{agent.DOCTORS[doc]} has {say_times(slots)} open on {say_day(d)}. Which time works for "
                         f"you, and may I have your full name and phone number?",
                         f"On {say_day(d)}, {agent.DOCTORS[doc]} is free at {say_times(slots)}. Which one would you "
                         f"like? I'll also need your full name and phone number."]))
    c.user(random.choice([f"{say_time(pick)} please. I'm {name}, my number is {phone}.",
                          f"Let's do {say_time(pick)}. {name}, {phone}.",
                          f"{say_time(pick)} works. My name is {name} and my phone is {phone}."]))
    c.say(read_back(doc, d, pick, name, phone))
    c.user(random.choice(YES))
    await book(c, tools, doc, d, pick, name, phone)
    return c


async def flow_b(hub, tools):
    doc, d = random.choice(list(SHORT)), weekday_ahead()
    slots = await open_slots(hub, tools, doc, d, "morning")
    if not slots:
        return None
    name, phone = fake_patient()
    c = Convo()
    c.user(random.choice([f"Please book me with {SHORT[doc]} {day_words(d)}, earliest morning slot. "
                          f"I'm {name}, phone {phone}.",
                          f"Hi, this is {name}. I need {SHORT[doc]} {day_words(d)} morning, whatever is first. "
                          f"My number is {phone}."]))
    c.tool(find_name(tools), {"doctor_id": doc, "day": d.isoformat(), "part_of_day": "morning"}, " ".join(slots))
    c.say(f"The earliest morning slot is {say_time(slots[0])}. " + read_back(doc, d, slots[0], name, phone))
    c.user(random.choice(YES))
    await book(c, tools, doc, d, slots[0], name, phone)
    return c


async def flow_c(hub, tools):
    doc, d = random.choice(list(SHORT)), weekday_ahead()
    slots = await open_slots(hub, tools, doc, d, "any")
    if not slots:
        return None
    want = random.choice(slots)
    part = "morning" if int(want[:2]) < 12 else "afternoon"
    name, phone = fake_patient()
    c = Convo()
    c.user(random.choice([f"Hi, I need an appointment with {SHORT[doc]} {day_words(d)} at {say_time(want)}.",
                          f"Is {SHORT[doc]} free {day_words(d)} at {say_time(want)}? I'd like to book that.",
                          f"Can I get {SHORT[doc]} {day_words(d)} {part}, {say_time(want)}?"]))
    part_slots = await open_slots(hub, tools, doc, d, part)
    c.tool(find_name(tools), {"doctor_id": doc, "day": d.isoformat(), "part_of_day": part}, " ".join(part_slots))
    c.say(random.choice([f"Good news, {say_time(want)} on {say_day(d)} is open with {agent.DOCTORS[doc]}. "
                         f"May I have your full name and phone number?",
                         f"{agent.DOCTORS[doc]} is available at {say_time(want)} on {say_day(d)}. "
                         f"Could you tell me your full name and phone number?"]))
    c.user(random.choice([f"My full name is {name} and my phone number is {phone}.",
                          f"{name}, {phone}.", f"It's {name}. Phone {phone}."]))
    c.say(read_back(doc, d, want, name, phone))
    c.user(random.choice(YES))
    await book(c, tools, doc, d, want, name, phone)
    return c


async def flow_d(hub, tools):
    """v2: exact time + name + phone in ONE message -> check slot -> read back right away -> yes -> book."""
    doc, d = random.choice(list(SHORT)), weekday_ahead()
    slots = await open_slots(hub, tools, doc, d, "any")
    if not slots:
        return None
    want = random.choice(slots)
    part = "morning" if int(want[:2]) < 12 else "afternoon"
    name, phone = fake_patient()
    c = Convo()
    c.user(random.choice([
        f"I'd like to book {SHORT[doc]} {day_words(d)} at {say_time(want)}. I'm {name}, phone {phone}.",
        f"Hi, this is {name}, {phone}. Can you put me in with {SHORT[doc]} {day_words(d)} at {say_time(want)}?",
        f"Please schedule me with {SHORT[doc]} {day_words(d)}, {say_time(want)}. Name {name}, number {phone}.",
        f"{SHORT[doc]}, {day_words(d)} at {say_time(want)} please. My name is {name} and my phone is {phone}."]))
    part_slots = await open_slots(hub, tools, doc, d, part)
    c.tool(find_name(tools), {"doctor_id": doc, "day": d.isoformat(), "part_of_day": part}, " ".join(part_slots))
    c.say(f"Good news, {say_time(want)} is open. " + read_back(doc, d, want, name, phone))
    c.user(random.choice(YES))
    await book(c, tools, doc, d, want, name, phone)
    return c


# ---------- tools: slots are REAL (read-only); the booking result is written in the server's exact format ----------
def find_name(tools):
    return agent.tool_name(tools, "find_open_slots")


async def open_slots(hub, tools, doc, d, part):
    r = await hub.call_tool(find_name(tools), {"doctor_id": doc, "day": d.isoformat(), "part_of_day": part})
    text = " ".join(x.text for x in r.content if getattr(x, "text", None))
    return [] if r.is_error else text.split()


async def book(c, tools, doc, d, t, name, phone):
    appt = random.randint(300, 9999)
    c.tool(agent.tool_name(tools, "book_appointment"),
           {"day": d.isoformat(), "doctor_id": doc, "patient_name": name, "phone": phone, "time": t},
           f"Booked. Appointment id {appt}: {name} with doctor {doc} on {d.isoformat()} at {t}.")
    c.say(done_reply(doc, d, t, name))


async def main():
    OUT.parent.mkdir(exist_ok=True)
    made = {"A": 0, "B": 0, "C": 0, "D": 0}
    async with Client(agent.HUB) as hub:
        tools = agent.make_tools((await hub.list_tools()).tools)
        with OUT.open("w") as f:
            while sum(made.values()) < N:
                key, flow = random.choice([("A", flow_a), ("B", flow_b), ("C", flow_c), ("D", flow_d)])
                c = await flow(hub, tools)
                if c is None:
                    continue  # no open slots that day: try another
                f.write(json.dumps({"messages": c.messages, "tools": tools}) + "\n")
                made[key] += 1
    print(f"GOLD: wrote {sum(made.values())} perfect bookings to {OUT}  by flow: {made}")


if __name__ == "__main__":
    asyncio.run(main())
