"""patch_agent_v9.py: catch more ways of inventing a time (agent.py v8 -> v9).
REAL voice bug after v8: "I found an OPENING at 12:00 PM" and a read-back "at 12:00 PM" slipped through."""
from pathlib import Path

p = Path("agent.py")
s = p.read_text()
assert "agent.py v8" in s, "this patch expects agent.py v8"
s = s.replace("agent.py v8 (code check:", "agent.py v9 (code check:", 1)
old = 'OPEN_WORD = re.compile(r"\\b(open|available|free)\\b", re.I)\n'
new = ('# sentences that OFFER or CONFIRM a time: it must be a time find_open_slots returned\n'
       'OPEN_WORD = re.compile(r"\\b(open|opening|openings|available|availability|free|read that back|'
       'to confirm|has|have)\\b", re.I)\n'
       '# sentences that say a time is NOT possible are fine ("12:00 is not available")\n'
       'NOT_WORD = re.compile(r"\\b(not|no|isn\'t|unavailable|taken|booked|closed)\\b", re.I)\n')
assert old in s, "OPEN_WORD not found"
s = s.replace(old, new, 1)
old = "        if OPEN_WORD.search(sentence):\n"
new = "        if OPEN_WORD.search(sentence) and not NOT_WORD.search(sentence):\n"
assert old in s, "sentence check not found"
s = s.replace(old, new, 1)
# "Dr." is not the end of a sentence (it split the read-back in two)
old = '    for sentence in re.split(r"(?<=[.!?])\\s+", text):\n'
new = '    for sentence in re.split(r"(?<=[.!?])\\s+", text.replace("Dr.", "Dr")):\n'
assert old in s, "sentence split not found"
s = s.replace(old, new, 1)
p.write_text(s)
print("✅ agent.py is now v9")
