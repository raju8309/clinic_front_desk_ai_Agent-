"""
voice.py v2: talk to the clinic agent with your voice (push-to-talk)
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
import subprocess
import time

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from mcp import Client

import agent  # the brain: SYSTEM prompt, guardrails, run_turn. We do not change it.

SAMPLE_RATE = 16000  # Whisper expects 16 kHz mono audio
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base.en")  # "small.en" = more accurate, slower
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "auto")  # auto = try Mac GPU (mps), else cpu

# Whisper has never heard of our doctors. We give it a hint BEFORE it listens:
#  - initial_prompt: text Whisper pretends it heard just before, so it expects these words
#  - hotwords: rare words it should prefer when the sound is close
CLINIC_HINT = "Sri Clinic front desk. Doctors: Dr. Srinivas Rao, Dr. Anjali Mehta, Dr. Maria Lopez."
HOTWORDS = "Rao Mehta Lopez Srinivas Anjali Maria appointment dermatology pediatrics"
VOICE_RATE = os.environ.get("VOICE_RATE", "185")  # words per minute for `say`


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


def speak(text: str) -> None:
    """TTS: macOS built-in voice. Blocks until it finishes speaking."""
    subprocess.run(["say", "-r", VOICE_RATE, text])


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
    print(f"Loading Whisper '{WHISPER_MODEL}' (first time downloads it)...")
    stt = load_whisper()

    async with Client(agent.HUB) as hub:
        tools = agent.make_tools((await hub.list_tools()).tools)
        messages = agent.new_conversation()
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
            t_stt = time.perf_counter() - t0
            if not heard:
                print("   (heard nothing, check the mic permission)\n")
                continue
            print(f"Patient (heard): {heard}")

            messages.append({"role": "user", "content": heard})
            t1 = time.perf_counter()
            reply = await agent.run_turn(hub, tools, messages)
            t_agent = time.perf_counter() - t1
            print(f"Agent: {reply}")
            print(f"   ⏱  audio {seconds:.1f}s | STT {t_stt:.2f}s | agent {t_agent:.2f}s "
                  f"| wait before speaking {t_stt + t_agent:.2f}s\n")
            speak(reply)


if __name__ == "__main__":
    asyncio.run(main())