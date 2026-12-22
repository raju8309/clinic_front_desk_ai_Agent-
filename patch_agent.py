from pathlib import Path
p = Path("agent.py"); s = p.read_text()
old_head = 'agent.py v6 (auto SMS + forced tools + stop blocked loops)'
old_day = 'Today is {today.isoformat()} ({today:%A}); tomorrow is {(today + timedelta(days=1)).isoformat()}.\n'
old_rule = '2. Before booking, read back doctor, date, time, name and phone, and wait for the patient to say yes.\n'
assert old_head in s and old_day in s and old_rule in s, "agent.py is not v6, stop"
s = s.replace(old_head, 'agent.py v7 (calendar in prompt + never pick a time for the patient)', 1)
s = s.replace(old_day, old_day + 'Calendar (use these weekday names, never work them out yourself): {CALENDAR}.\n', 1)
s = s.replace(old_rule, old_rule + '   If you offered several times, wait for the patient to choose one. Never pick a time for the patient.\n', 1)
s = s.replace('today = date.today()\n', 'today = date.today()\n'
    'CALENDAR = ", ".join(f"{d:%A} {d.isoformat()}" for d in (today + timedelta(days=i) for i in range(8)))\n', 1)
p.write_text(s)
print("patched: agent.py v7")
