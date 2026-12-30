"""patch_agent_v8.py: code check for invented open times (agent.py v7 -> v8).
REAL voice bug: patient asked for 12 PM, agent said "Good news, 12:00 PM is open". 12:00 is not even a slot."""
from pathlib import Path

p = Path("agent.py")
s = p.read_text()
assert "agent.py v7" in s, "this patch expects agent.py v7"
assert "def invented_times" not in s, "already patched"
s = s.replace("agent.py v7 (calendar in prompt + never pick a time for the patient)",
              "agent.py v8 (code check: never claim a time is open unless find_open_slots returned it)", 1)

HELPERS = '''TIME_WORD = re.compile(r"\\b(\\d{1,2})(?::(\\d{2}))?\\s*(a\\.?m\\.?|p\\.?m\\.?)?(?![\\d:])", re.I)
OPEN_WORD = re.compile(r"\\b(open|available|free)\\b", re.I)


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
            seen.update(re.findall(r"\\b\\d{2}:\\d{2}\\b", c))
    bad = []
    for sentence in re.split(r"(?<=[.!?])\\s+", text):
        if OPEN_WORD.search(sentence):
            for match in TIME_WORD.finditer(sentence):
                t = to_hhmm(*match.groups())
                if t and t not in seen:
                    bad.append(t)
    return bad


def check_reply('''
s = s.replace("def check_reply(", HELPERS, 1)

old = '''    if IN_PROGRESS.search(text)'''
new = '''    if bad := invented_times(text, messages):
        return (f"CORRECTION: you said {', '.join(bad)} is open, but find_open_slots did not return it. "
                "Only offer times that find_open_slots returned. Call find_open_slots now if you have not.")
    if IN_PROGRESS.search(text)'''
assert old in s, "check_reply not found"
s = s.replace(old, new, 1)
p.write_text(s)
print("✅ agent.py is now v8")
