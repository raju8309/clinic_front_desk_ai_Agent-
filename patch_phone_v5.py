"""patch_phone_v5.py: wait for the caller to finish (v4 -> v5). Longer pause before the bot answers."""
from pathlib import Path

p = Path("phone_bot.py")
s = p.read_text()
assert '"""phone_bot.py v4' in s, "this patch expects phone_bot.py v4"
s = s.replace('"""phone_bot.py v4:', '"""phone_bot.py v5:', 1)
s = s.replace(
    "from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair\n",
    "from pipecat.audio.vad.silero import SileroVADAnalyzer\n"
    "from pipecat.audio.vad.vad_analyzer import VADParams\n"
    "from pipecat.processors.aggregators.llm_response_universal import (LLMContextAggregatorPair,\n"
    "                                                                   LLMUserAggregatorParams)\n", 1)
s = s.replace('VOICE_ID = os.environ.get(',
              '# Silence (seconds) before we even ASK "is the caller done?". Default 0.2 cut people off mid-sentence,\n'
              '# e.g. "Could you please book an ..." (pause) -> bot answered half a sentence. 0.8 waits for real pauses.\n'
              'PAUSE_SECS = float(os.environ.get("PAUSE_SECS", "0.8"))\n'
              'VOICE_ID = os.environ.get(', 1)
old = "    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)\n"
new = ("    vad = SileroVADAnalyzer(params=VADParams(stop_secs=PAUSE_SECS))  # VAD = is someone speaking right now?\n"
       "    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(\n"
       "        context, user_params=LLMUserAggregatorParams(vad_analyzer=vad))\n")
assert old in s, "aggregator line not found"
s = s.replace(old, new, 1)
p.write_text(s)
print("✅ phone_bot.py is now v5")
