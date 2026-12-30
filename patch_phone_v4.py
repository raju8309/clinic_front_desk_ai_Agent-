"""patch_phone_v4.py: fewer "One moment, let me check." fillers (v3 -> v4)."""
from pathlib import Path

p = Path("phone_bot.py")
s = p.read_text()
assert '"""phone_bot.py v3' in s, "this patch expects phone_bot.py v3"
s = s.replace('"""phone_bot.py v3:', '"""phone_bot.py v4:', 1)
# 1) wait longer before the filler: most plain replies take 1.5-2s, only tool calls take longer
s = s.replace('os.environ.get("FILLER_AFTER", "1.2")', 'os.environ.get("FILLER_AFTER", "2.5")', 1)
s = s.replace('FILLER_TEXT = "One moment, let me check."',
              'FILLER_TEXT = "One moment, let me check."\nFILLER_GAP = 20.0  # never say the filler twice within 20 seconds', 1)
# 2) remember when we last said it
s = s.replace("        self.job: asyncio.Task | None = None\n",
              "        self.job: asyncio.Task | None = None\n        self.last_filler = -1e9                    # time of the last filler\n", 1)
# 3) only say it if we have not said it recently
old = """            if not done:  # agent still thinking -> fill the silence once
                await self.push_frame(TTSSpeakFrame(FILLER_TEXT, append_to_context=False))"""
new = """            if not done and time.monotonic() - self.last_filler > FILLER_GAP:  # long silence, not said recently
                self.last_filler = time.monotonic()
                await self.push_frame(TTSSpeakFrame(FILLER_TEXT, append_to_context=False))"""
assert old in s, "filler block not found"
s = s.replace(old, new, 1)
p.write_text(s)
print("✅ phone_bot.py is now v4")
