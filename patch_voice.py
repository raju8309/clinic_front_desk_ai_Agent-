from pathlib import Path
p = Path("voice.py"); s = p.read_text()
assert 'voice.py v5:' in s, "voice.py is not v5, stop"
s = s.replace('voice.py v5: talk to the clinic agent with your voice (push-to-talk)\n',
              'voice.py v6: talk to the clinic agent with your voice (push-to-talk)\n'
              '  v6: "Ready" only after the model is warm, so the first question never waits ~90s.\n', 1)
s = s.replace('def warm_up() -> None:', 'WARM = threading.Event()  # set when the GPU worker answered the warm-up request\n\n\ndef warm_up() -> None:', 1)
s = s.replace('''            print(f"\\n   🔥 model warm ({time.perf_counter() - t:.0f}s)")
        except Exception as e:
            print(f"\\n   warm-up failed: {str(e)[:80]}")''', '''            print(f"   🔥 model warm ({time.perf_counter() - t:.0f}s)")
        except Exception as e:
            print(f"   warm-up failed: {str(e)[:80]}")
        WARM.set()  # also on failure, so we never wait forever''', 1)
s = s.replace('''        messages = agent.new_conversation()
''', '''        messages = agent.new_conversation()
        if not WARM.is_set():
            print("   waiting for the GPU worker to wake up (cold start, about 90s)...")
            await asyncio.to_thread(WARM.wait)
''', 1)
p.write_text(s)
print("patched: voice.py v6")
