"""Full local simulation of the DAISY voice agent loop.

You talk -> silence detected -> Whisper transcribes -> LLM responds -> TTS speaks back.
Adapts to ambient noise. Half-duplex: mic paused while agent speaks.
Talk over the agent to interrupt.

Usage:
    python test_local.py

Press Ctrl+C to stop.
"""

import asyncio
import io
import time
import wave
import numpy as np
import sounddevice as sd

from openai import AsyncOpenAI
from config import OPENAI_API_KEY

# Audio settings
SAMPLE_RATE = 16000
CHUNK_DURATION = 0.1
SPEECH_MULTIPLIER = 2.5
SILENCE_DURATION = 1.5     # seconds of silence to trigger submission
MIN_SPEECH_DURATION = 0.5
AMBIENT_SMOOTHING = 0.15
AMBIENT_CALIBRATION = 2.0

# TTS playback settings
TTS_SAMPLE_RATE = 24000

# Interrupt detection during TTS playback
INTERRUPT_DURATION = 0.25  # seconds of talking-over to trigger interrupt
INTERRUPT_MULTIPLIER = 3.0 # higher threshold during playback (speaker bleed)

SYSTEM_PROMPT = ""


def pcm_to_wav(pcm_data: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()


def generate_beep(freq: float, duration: float, sample_rate: int = 24000, volume: float = 0.3) -> np.ndarray:
    """Generate a simple sine wave beep."""
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    beep = (volume * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    # Fade in/out to avoid clicks
    fade = int(sample_rate * 0.01)
    beep[:fade] *= np.linspace(0, 1, fade).astype(np.float32)
    beep[-fade:] *= np.linspace(1, 0, fade).astype(np.float32)
    return beep


# Pre-generate beeps
BEEP_CAPTURED = generate_beep(880, 0.15)          # high A - "got it"
BEEP_DONE = generate_beep(660, 0.12)              # E - "done speaking, your turn"
BEEP_INTERRUPT = generate_beep(440, 0.08)          # low A - quick blip
BEEP_INTERRUPT2 = generate_beep(550, 0.08)         # C# - second blip
BEEP_INTERRUPT_SOUND = np.concatenate([BEEP_INTERRUPT, np.zeros(int(24000 * 0.04), dtype=np.float32), BEEP_INTERRUPT2])


def play_beep(beep: np.ndarray):
    """Play a beep synchronously."""
    sd.play(beep, samplerate=TTS_SAMPLE_RATE)
    sd.wait()


async def transcribe(client: AsyncOpenAI, audio_data: bytes) -> str:
    wav_data = pcm_to_wav(audio_data, SAMPLE_RATE)
    result = await client.audio.transcriptions.create(
        model="whisper-1",
        file=("audio.wav", wav_data, "audio/wav"),
        language="en",
    )
    return result.text.strip()


async def chat(client: AsyncOpenAI, messages: list[dict]) -> str:
    full = ""
    stream = await client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        stream=True,
    )
    async for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            full += delta.content
            print(delta.content, end="", flush=True)
    return full


async def speak_with_interrupt(client: AsyncOpenAI, text: str, ambient_rms_ref: list) -> bool:
    """Convert text to speech and play, but allow user to interrupt by talking over.
    Returns True if interrupted, False if completed normally."""
    print("  [Speaking...]")
    response = await client.audio.speech.create(
        model="tts-1",
        voice="alloy",
        input=text,
        response_format="pcm",
    )
    pcm_data = response.content
    audio_array = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32) / 32768.0

    interrupted = False
    interrupt_start = None
    check_interval = 0.05
    monitor_chunk = int(SAMPLE_RATE * check_interval)

    playback_duration = len(audio_array) / TTS_SAMPLE_RATE
    playback_start = time.monotonic()

    sd.play(audio_array, samplerate=TTS_SAMPLE_RATE)
    print(f"  (playback: {playback_duration:.1f}s, interrupt thresh: {int(ambient_rms_ref[0] * 2)} RMS)")

    def interrupt_callback(indata, frames, time_info, status):
        nonlocal interrupt_start, interrupted
        if interrupted:
            return
        samples = indata[:, 0].astype(np.float64)
        rms = int(np.sqrt(np.mean(samples ** 2)))

        thresh = ambient_rms_ref[0] * 2

        now = time.monotonic()
        if rms > thresh:
            if interrupt_start is None:
                interrupt_start = now
            elif (now - interrupt_start) >= INTERRUPT_DURATION:
                interrupted = True
                # Don't call sd.stop() here — let the main loop do it
        else:
            interrupt_start = None

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=monitor_chunk,
        callback=interrupt_callback,
    ):
        while not interrupted and (time.monotonic() - playback_start) < playback_duration:
            await asyncio.sleep(check_interval)

    # Stop playback from main thread, not from callback
    sd.stop()

    if interrupted:
        elapsed = time.monotonic() - playback_start
        print(f"  🔇 Interrupted at {elapsed:.1f}s / {playback_duration:.1f}s")
        play_beep(BEEP_INTERRUPT_SOUND)
    else:
        print("  [Done speaking] 🔔")
        play_beep(BEEP_DONE)
    return interrupted


async def main():
    client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    messages = []

    audio_buffer = bytearray()
    has_speech = False
    silence_start = None
    speech_start = None
    transcribe_event = asyncio.Event()
    pending_audio = bytearray()
    listening = True

    ambient_rms = None
    ambient_rms_ref = [100.0]
    calibration_samples = []
    calibration_done = False
    start_time = time.monotonic()

    def audio_callback(indata, frames, time_info, status):
        nonlocal has_speech, silence_start, speech_start, audio_buffer
        nonlocal ambient_rms, calibration_samples, calibration_done
        if status:
            print(f"\n!! Audio status: {status}")

        if not listening:
            return

        pcm_bytes = indata.tobytes()
        samples = indata[:, 0].astype(np.float64)
        rms = int(np.sqrt(np.mean(samples ** 2)))
        now = time.monotonic()

        # Calibration phase
        if not calibration_done:
            calibration_samples.append(rms)
            elapsed = now - start_time
            pct = min(int(elapsed / AMBIENT_CALIBRATION * 20), 20)
            print(f"\r  Calibrating... [{'█' * pct}{'░' * (20 - pct)}] {elapsed:.1f}s", end="", flush=True)
            if elapsed >= AMBIENT_CALIBRATION:
                ambient_rms = float(np.median(calibration_samples))
                calibration_done = True
                speech_thresh = int(ambient_rms * SPEECH_MULTIPLIER)
                print(f"\n  Ambient RMS: {int(ambient_rms)} | Speech threshold: {speech_thresh}")
                print(f"  Silence duration: {SILENCE_DURATION}s\n")
                print("=" * 60)
                print("  DAISY ready. Start talking!")
                print("=" * 60 + "\n")
            return

        speech_thresh = ambient_rms * SPEECH_MULTIPLIER
        if not has_speech:
            ambient_rms = ambient_rms * (1 - AMBIENT_SMOOTHING) + rms * AMBIENT_SMOOTHING
            ambient_rms_ref[0] = ambient_rms

        # Visual
        bar_max = int(speech_thresh * 2)
        bar_len = min(int(rms / max(bar_max, 1) * 50), 50)
        thresh_pos = min(int(speech_thresh / max(bar_max, 1) * 50), 50)
        bar = list("░" * 50)
        for i in range(bar_len):
            bar[i] = "█"
        if 0 <= thresh_pos < 50:
            bar[thresh_pos] = "┃"

        state = "SPEECH" if has_speech else f"AMB:{int(ambient_rms):4d}"
        print(f"\r  [{''.join(bar)}] RMS:{rms:5d} T:{int(speech_thresh):5d} {state}", end="", flush=True)

        if rms > speech_thresh:
            if not has_speech:
                has_speech = True
                speech_start = now
                print(f"\n>> Speech detected")
            silence_start = None
            audio_buffer.extend(pcm_bytes)

        elif has_speech:
            audio_buffer.extend(pcm_bytes)
            silence_ceil = max(ambient_rms * 1.3, 200)
            if rms < silence_ceil:
                if silence_start is None:
                    silence_start = now
                else:
                    elapsed = now - silence_start
                    dots = min(int(elapsed / 0.5), int(SILENCE_DURATION / 0.5))
                    total_dots = int(SILENCE_DURATION / 0.5)
                    bar_s = "●" * dots + "○" * (total_dots - dots)
                    print(f"\r  STOP [{bar_s}] {elapsed:.1f}s / {SILENCE_DURATION:.1f}s              ", end="", flush=True)
                if silence_start is not None and (now - silence_start) >= SILENCE_DURATION:
                    speech_dur = now - (speech_start or now)
                    if speech_dur >= MIN_SPEECH_DURATION:
                        pending_audio.clear()
                        pending_audio.extend(audio_buffer)
                        transcribe_event.set()
                        print(f"\n>> 🔔 Captured ({speech_dur:.1f}s of speech)")
                    else:
                        print(f"\n>> Too short ({speech_dur:.1f}s), skipping\n")
                    audio_buffer.clear()
                    has_speech = False
                    silence_start = None
                    speech_start = None
            else:
                silence_start = None

    print("\n" + "=" * 60)
    print("  DAISY Voice Agent — Local Test")
    print("=" * 60)
    print(f"  Calibrating ambient level for {AMBIENT_CALIBRATION}s — stay quiet...\n")

    chunk_size = int(SAMPLE_RATE * CHUNK_DURATION)

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=chunk_size,
        callback=audio_callback,
    ):
        try:
            while True:
                await asyncio.sleep(0.1)
                if transcribe_event.is_set():
                    transcribe_event.clear()
                    audio_data = bytes(pending_audio)

                    listening = False

                    # Play capture beep
                    play_beep(BEEP_CAPTURED)

                    # Transcribe
                    print("  Transcribing...")
                    text = await transcribe(client, audio_data)
                    if not text:
                        print("  (empty transcript, resuming)\n")
                        listening = True
                        continue

                    print(f"\n  YOU: {text}\n")

                    # Send to LLM
                    messages.append({"role": "user", "content": text})
                    print("  DAISY: ", end="", flush=True)
                    response = await chat(client, messages)
                    messages.append({"role": "assistant", "content": response})
                    print("\n")

                    # Speak the response (mic monitors for interrupt)
                    was_interrupted = await speak_with_interrupt(client, response, ambient_rms_ref)
                    if was_interrupted:
                        print("  (Listening for your next input...)\n")
                    else:
                        print()

                    # Resume listening
                    listening = True

        except KeyboardInterrupt:
            print("\n\nStopping...")


if __name__ == "__main__":
    asyncio.run(main())
