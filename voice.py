"""
voice.py v6: talk to the clinic agent with your voice (push-to-talk)
  v6: "Ready" only after the model is warm, so the first question never waits ~90s.
  v5: less silence. (1) warm-up: a tiny request wakes the GPU worker while Whisper loads,
      so the first question does not wait ~100s. (2) filler: if the agent needs more than
      FILLER_AFTER seconds, the patient hears "One moment, let me check." right away.
  v4: phone numbers are SPOKEN digit by digit ("six zero three, five five five...") not "six billion".
      Default Whisper model is small.en (base.en misheard phone numbers).
  v3: phone numbers said with gaps ("603 555 1234") are joined to "6035551234" before the model sees them.
  v2: Whisper gets a hint with our doctor names (so "Mehta" is not heard as "M. Hether"),
      and tries the Mac GPU (MPS) for faster speech-to-text.

   You speak ─▶ [mic] ─▶ [STT: Whisper, on your Mac] ─▶ text
                                                         │
                                          agent.run_turn (same brain as agent.py)
                                                         │
   You hear  ◀─ [TTS: macOS `say`] ◀──────────────── reply text

How to use:
  Press Enter -> speak -> press Enter again to stop. Type q + Enter to quit.

Setup (once):
  pip install faster-whisper sounddevice numpy
  (first run downloads the Whisper model, about 140 MB)

Run (same 3 env vars as agent.py):
  python voice.py
  WHISPER_DEVICE=cpu python voice.py      (compare speed: force CPU instead of Mac GPU)
"""
import asyncio
import os
import re
import subprocess
import threading
import time

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from mcp import Client

import agent  # the brain: SYSTEM prompt, guardrails, run_turn. We do not change it.

SAMPLE_RATE = 16000  # Whisper expects 16 kHz mono audio
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small.en")  # "base.en" = faster, but misheard phone numbers in testing
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "auto")  # auto = try Mac GPU (mps), else cpu

# Whisper has never heard of our doctors. We give it a hint BEFORE it listens:
#  - initial_prompt: text Whisper pretends it heard just before, so it expects these words
#  - hotwords: rare words it should prefer when the sound is close
CLINIC_HINT = "Sri Clinic front desk. Doctors: Dr. Srinivas Rao, Dr. Anjali Mehta, Dr. Maria Lopez."
HOTWORDS = "Rao Mehta Lopez Srinivas Anjali Maria appointment dermatology pediatrics"
VOICE_RATE = os.environ.get("VOICE_RATE", "185")  # words per minute for `say`
FILLER_AFTER = float(os.environ.get("FILLER_AFTER", "1.2"))  # seconds of silence before the filler line
FILLER_TEXT = "One moment, let me check."


def record() -> np.ndarray:
    """Push-to-talk: record from the mic until the user presses Enter."""
    chunks = []

    def on_audio(indata, frames, time_info, status):  # sounddevice calls this ~every 30 ms
        chunks.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=on_audio):
        input("   🎙  Recording... press Enter to stop ")
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks)[:, 0]


def transcribe(stt: WhisperModel, audio: np.ndarray) -> str:
    """STT: audio numbers -> English text."""
    segments, _ = stt.transcribe(audio, language="en", beam_size=1,
                                 initial_prompt=CLINIC_HINT, hotwords=HOTWORDS)
    return " ".join(s.text.strip() for s in segments).strip()


def spell_number(match: re.Match) -> str:
    """'6035551234' -> '6 0 3, 5 5 5, 1 2 3 4' so the voice reads digits, with short pauses."""
    d = match.group()
    groups = [d[:3], d[3:6], d[6:]] if len(d) == 10 else [d]
    return ", ".join(" ".join(g) for g in groups)


def speak(text: str) -> None:
    """TTS: macOS built-in voice. Blocks until it finishes speaking.
    Long numbers (5+ digits, like phones) are spelled out; times like 10:30 stay as they are."""
    spoken = re.sub(r"\d{5,}", spell_number, text)
    subprocess.run(["say", "-r", VOICE_RATE, spoken])


WARM = threading.Event()  # set when the GPU worker answered the warm-up request


def warm_up() -> None:
    """Wake the serverless GPU worker in the background (1-token request). Cold start is ~100s."""
    def run():
        t = time.perf_counter()
        try:
            agent.llm.chat.completions.create(model=agent.MODEL, max_tokens=1,
                                              messages=[{"role": "user", "content": "hi"}])
            print(f"   🔥 model warm ({time.perf_counter() - t:.0f}s)")
        except Exception as e:
            print(f"   warm-up failed: {str(e)[:80]}")
        WARM.set()  # also on failure, so we never wait forever
    threading.Thread(target=run, daemon=True).start()


def load_whisper() -> WhisperModel:
    """Try the Mac GPU first (faster). If it does not work on this machine, use the CPU."""
    if WHISPER_DEVICE in ("auto", "mps"):
        try:
            model = WhisperModel(WHISPER_MODEL, device="mps", compute_type="auto")
            list(model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en")[0])  # warm-up test
            print("   Whisper on Mac GPU (mps)")
            return model
        except Exception as e:
            print(f"   GPU not available ({str(e)[:60]}), using CPU")
    print("   Whisper on CPU")
    return WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")


async def main():
    print("   warming up the model in the background...")
    warm_up()  # starts now, runs while Whisper loads and while you speak
    print(f"Loading Whisper '{WHISPER_MODEL}' (first time downloads it)...")
    stt = load_whisper()

    async with Client(agent.HUB) as hub:
        tools = agent.make_tools((await hub.list_tools()).tools)
        messages = agent.new_conversation()
        if not WARM.is_set():
            print("   waiting for the GPU worker to wake up (cold start, about 90s)...")
            await asyncio.to_thread(WARM.wait)
        print(f"Ready. Model: {agent.MODEL}. Press Enter to talk, q + Enter to quit.\n")

        while True:
            if input("Press Enter to talk: ").strip().lower() in {"q", "quit", "exit"}:
                break

            audio = record()
            seconds = len(audio) / SAMPLE_RATE
            if seconds < 0.5:
                print("   (too short, try again)\n")
                continue

            t0 = time.perf_counter()
            heard = transcribe(stt, audio)
            heard = re.sub(r"(?<=\d)[ -](?=\d)", "", heard)  # "603 555 1234" -> "6035551234"
            t_stt = time.perf_counter() - t0
            if not heard:
                print("   (heard nothing, check the mic permission)\n")
                continue
            print(f"Patient (heard): {heard}")

            messages.append({"role": "user", "content": heard})
            # Filler: a timer says FILLER_TEXT if the agent is still working after FILLER_AFTER seconds.
            # (A timer thread, because the LLM call blocks this loop while it runs.)
            filler = {}
            timer = threading.Timer(FILLER_AFTER, lambda: filler.setdefault(
                "proc", subprocess.Popen(["say", "-r", VOICE_RATE, FILLER_TEXT])))
            t1 = time.perf_counter()
            timer.start()
            reply = await agent.run_turn(hub, tools, messages)
            timer.cancel()
            t_agent = time.perf_counter() - t1
            if "proc" in filler:
                filler["proc"].wait()  # let the filler finish, never talk over it
                first_sound = t_stt + FILLER_AFTER
            else:
                first_sound = t_stt + t_agent
            print(f"Agent: {reply}")
            print(f"   ⏱  audio {seconds:.1f}s | STT {t_stt:.2f}s | agent {t_agent:.2f}s "
                  f"| silence before first sound {first_sound:.2f}s"
                  f"{' (filler)' if 'proc' in filler else ''}\n")
            speak(reply)


if __name__ == "__main__":
    asyncio.run(main())
