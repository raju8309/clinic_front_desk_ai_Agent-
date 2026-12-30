"""phone_bot.py v5: talk to our clinic agent from a real phone (Twilio) or the browser (WebRTC).

How a phone call flows:

  Your phone ──▶ Twilio number ──▶ TwiML Bin says "stream audio to wss://<ngrok>/ws"
       ──▶ ngrok tunnel ──▶ this file (Pipecat, on your Mac, port 7860)

  Inside Pipecat (a pipeline = a chain of processors, audio and text flow through it):
    phone audio in ─▶ Deepgram STT ─▶ user turn (VAD: did the caller stop talking?)
        ─▶ ClinicBrain = agent.run_turn (SAME brain, tools, guardrails as voice.py / evals)
        ─▶ Cartesia TTS ─▶ phone audio out

Run (2 terminals):
  Terminal 1:  ngrok http 7860
  Terminal 2:  same 3 LLM env vars as agent.py, plus DEEPGRAM_API_KEY, CARTESIA_API_KEY,
               TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, then:
               python phone_bot.py -t twilio -x <your-ngrok-domain>
Browser instead (no Twilio, no ngrok): python phone_bot.py -t webrtc, open http://localhost:7860
"""
import asyncio
import os
import re
import threading
import time

from loguru import logger
from mcp import Client
from pipecat.frames.frames import Frame, LLMContextFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.processors.aggregators.llm_response_universal import (LLMContextAggregatorPair,
                                                                   LLMUserAggregatorParams)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments, WebSocketRunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.workers.runner import WorkerRunner

import agent  # the brain: SYSTEM prompt, guardrails, run_turn. We do not change it.

GREETING = "Hello, thanks for calling Sri Clinic. How can I help you today?"
FILLER_TEXT = "One moment, let me check."
FILLER_GAP = 20.0  # never say the filler twice within 20 seconds
FILLER_AFTER = float(os.environ.get("FILLER_AFTER", "2.5"))  # seconds of silence before the filler
# Silence (seconds) before we even ASK "is the caller done?". Default 0.2 cut people off mid-sentence,
# e.g. "Could you please book an ..." (pause) -> bot answered half a sentence. 0.8 waits for real pauses.
PAUSE_SECS = float(os.environ.get("PAUSE_SECS", "0.8"))
VOICE_ID = os.environ.get("CARTESIA_VOICE", "71a7ad14-091c-4e8e-a314-022ece01c121")


def spell_number(match: re.Match) -> str:
    """'6035551234' -> '6 0 3, 5 5 5, 1 2 3 4' so TTS reads digits, not 'six billion'."""
    d = match.group(0)
    groups = [d[:3], d[3:6], d[6:]] if len(d) == 10 else [d]
    return ", ".join(" ".join(g) for g in groups)


def for_speech(text: str) -> str:
    text = re.sub(r"(?<=\d)[ -](?=\d)", "", text)  # 603-555-1234 -> 6035551234
    return re.sub(r"\d{5,}", spell_number, text)


# ---------- the brain runs in its OWN thread ----------
# agent.run_turn calls the LLM with a normal (blocking) OpenAI client. If it ran inside Pipecat's
# event loop, all audio would freeze for 2s every turn. So the brain + MCP hub live in a separate
# thread with its own event loop, and Pipecat just waits for the answer without blocking.
class Brain:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()
        self.ready.wait()

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._open_hub())

    async def _open_hub(self):
        async with Client(agent.HUB) as hub:
            self.hub = hub
            self.tools = agent.make_tools((await hub.list_tools()).tools)
            self.closed = asyncio.Event()
            self.ready.set()
            await self.closed.wait()  # keep the hub open while the program runs

    async def ask(self, messages: list[dict]) -> str:
        """Called from Pipecat's loop. Runs agent.run_turn on the brain thread."""
        future = asyncio.run_coroutine_threadsafe(
            agent.run_turn(self.hub, self.tools, messages), self.loop)
        return await asyncio.wrap_future(future)


def warm_up() -> None:
    """Wake the RunPod worker before the first call (cold start ~90s)."""
    t0 = time.perf_counter()
    try:
        agent.llm.chat.completions.create(model=agent.MODEL, max_tokens=1,
                                          messages=[{"role": "user", "content": "hi"}])
        logger.info(f"🔥 model warm ({time.perf_counter() - t0:.0f}s). Ready for a call.")
    except Exception as e:
        logger.error(f"warm-up failed: {e}")


BRAIN = Brain()


def text_of(message: dict) -> str:
    content = message.get("content") or ""
    if isinstance(content, list):  # some contexts store [{"type": "text", "text": ...}]
        content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content.strip()


class ClinicBrain(FrameProcessor):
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
        self.last_filler = -1e9                    # time of the last filler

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
            if not done and time.monotonic() - self.last_filler > FILLER_GAP:  # long silence, not said recently
                self.last_filler = time.monotonic()
                await self.push_frame(TTSSpeakFrame(FILLER_TEXT, append_to_context=False))
            try:
                reply = await ask
            except Exception as e:
                logger.error(f"brain error: {e}")
                reply = "Sorry, I had a problem. Could you say that again?"
            logger.info(f"🤖 Agent: {reply}   (agent {time.perf_counter() - t0:.2f}s)")
            await self.push_frame(TTSSpeakFrame(for_speech(reply)))


async def run_bot(transport, phone: bool):
    stt = DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"])
    tts = CartesiaTTSService(api_key=os.environ["CARTESIA_API_KEY"],
                             settings=CartesiaTTSService.Settings(voice=VOICE_ID))
    context = LLMContext()
    vad = SileroVADAnalyzer(params=VADParams(stop_secs=PAUSE_SECS))  # VAD = is someone speaking right now?
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(vad_analyzer=vad))

    pipeline = Pipeline([
        transport.input(),     # caller audio (Twilio or browser)
        stt,                   # audio -> text
        user_aggregator,       # waits until the caller finishes a sentence (VAD)
        ClinicBrain(),         # our agent: tools, guardrails, reply text
        tts,                   # text -> audio
        transport.output(),    # audio back to the caller
        assistant_aggregator,
    ])
    rate = 8000 if phone else 16000  # phone lines carry 8 kHz audio; the browser can do better
    worker = PipelineWorker(pipeline, params=PipelineParams(audio_in_sample_rate=rate,
                                                            audio_out_sample_rate=rate))
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("📞 call connected")
        await worker.queue_frames([TTSSpeakFrame(GREETING, append_to_context=False)])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("📞 call ended")
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Pipecat's runner calls this for every incoming call (phone or browser)."""
    transport = await create_transport(runner_args)  # Twilio -> serializer; browser -> WebRTC
    await run_bot(transport, phone=isinstance(runner_args, WebSocketRunnerArguments))


if __name__ == "__main__":
    from pipecat.runner.run import main

    logger.info("waiting for the GPU worker to wake up (cold start can take ~90s)...")
    warm_up()  # take calls only once the model answers
    main()
