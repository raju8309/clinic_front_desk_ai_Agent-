"""patch_phone_v3.py: turns phone_bot.py v2 into v3 (agent runs in the background, survives interruptions)."""
import re
from pathlib import Path

p = Path("phone_bot.py")
s = p.read_text()
assert '"""phone_bot.py v2' in s, "this patch expects phone_bot.py v2"
s = s.replace('"""phone_bot.py v2:', '"""phone_bot.py v3:', 1)

NEW_BRAIN = '''class ClinicBrain(FrameProcessor):
    """Takes the place of the LLM in the pipeline: caller's words in, spoken reply out.

    The agent works in a BACKGROUND task. Pipecat cancels whatever a processor is doing when the
    caller starts talking (an "interruption"). If we waited for the agent inside process_frame, a
    caller saying "ok, take your time" would cancel the booking halfway. So: start the job, return,
    and speak the reply when it is ready. Words said while the agent is busy wait in `pending`.
    """

    def __init__(self):
        super().__init__()
        self.messages = agent.new_conversation()  # one conversation per call
        self.pending: list[str] = []               # caller words that arrived while busy
        self.job: asyncio.Task | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)  # audio, control frames: pass through
            return
        users = [m for m in frame.context.get_messages() if m.get("role") == "user"]
        heard = text_of(users[-1]) if users else ""
        if not heard:
            return
        logger.info(f"📞 Patient: {heard}")
        self.pending.append(heard)
        if self.job is None or self.job.done():
            self.job = asyncio.create_task(self.think())

    async def think(self):
        while self.pending:  # also answers words that came in while we were busy
            heard = " ".join(self.pending)
            self.pending.clear()
            self.messages.append({"role": "user", "content": heard})
            t0 = time.perf_counter()
            ask = asyncio.create_task(BRAIN.ask(self.messages))
            done, _ = await asyncio.wait({ask}, timeout=FILLER_AFTER)
            if not done:  # agent still thinking -> fill the silence once
                await self.push_frame(TTSSpeakFrame(FILLER_TEXT, append_to_context=False))
            try:
                reply = await ask
            except Exception as e:
                logger.error(f"brain error: {e}")
                reply = "Sorry, I had a problem. Could you say that again?"
            logger.info(f"🤖 Agent: {reply}   (agent {time.perf_counter() - t0:.2f}s)")
            await self.push_frame(TTSSpeakFrame(for_speech(reply)))


'''
i, j = s.index("class ClinicBrain(FrameProcessor):"), s.index("async def run_bot(")
s = s[:i] + NEW_BRAIN + s[j:]

# warm up BEFORE taking calls (blocking), not in a background thread
s = re.sub(r"\nthreading\.Thread\(target=warm_up, daemon=True\)\.start\(\)\n", "\n", s, count=1)
s = s.replace("    main()\n", '    logger.info("waiting for the GPU worker to wake up (cold start can take ~90s)...")\n'
              "    warm_up()  # take calls only once the model answers\n    main()\n", 1)
p.write_text(s)
print("✅ phone_bot.py is now v3")
