# DAISY Voice Agent

A voice interface for talking to LLMs and agentic systems. Designed as a tool, not a fake human — you talk naturally, it captures your speech, sends it to an LLM, and speaks the response back. You can interrupt anytime by talking over it.

The goal is to be able to walk around, hike, bike, and work with AI agents hands-free. Eventually this connects to Claude Code instances, multiple LLM backends, and other agentic systems via WhatsApp/phone calls.

## Current State

The local loop works end-to-end:

```
You speak → silence detected → Whisper transcribes → GPT-4o responds → TTS speaks back
```

You need headphones. The mic picks up speaker output otherwise, which interferes with silence detection and interrupt detection.

## How It Works

### Speech Capture

Audio comes in from the mic continuously. The system needs to figure out when you start talking and when you stop.

**Adaptive noise floor:** On startup, it calibrates for 2 seconds to measure ambient noise (room noise, music, fan, etc.). This becomes the baseline. The baseline continuously adapts using exponential smoothing (factor 0.15), so if the environment gets louder or quieter over time, the thresholds adjust.

**Speech detection:** Speech is detected when the RMS energy exceeds 2.5x the ambient noise floor. This works because speech produces sharp spikes in energy relative to steady background noise. In testing, quiet room ambient is ~80-100 RMS while speech is 1000-2800 RMS. With moderate music playing (~300-500 RMS), speech still clearly spikes above the threshold.

**Silence detection / submission:** Once speech is detected, the system buffers all audio. When the RMS drops back to near-ambient levels (below max(ambient × 1.3, 200)) for 1.5 seconds, it triggers submission. The 200 floor prevents issues in very quiet rooms where tiny noises could prevent silence detection.

**Known limitation:** At very high noise levels (music at max volume, ~1000+ RMS), the gap between noise and speech gets too small for energy-based detection to work reliably. The system works best in quiet to moderately noisy environments. Frequency-based analysis or a proper speech detection model could handle extreme noise but isn't implemented yet.

### Interrupt Detection

While the agent is speaking (TTS playing through headphones), the mic stays active and monitors for you talking over it. If the RMS exceeds 2x the ambient level for 0.25 seconds, playback stops immediately. This lets you say "hey hey hey" or just start talking to cut the agent off.

### Audio Feedback

Beeps provide non-verbal feedback so you know what's happening:
- **High beep (880Hz)** — your speech was captured, transcription starting
- **Medium beep (660Hz)** — agent finished speaking, your turn
- **Two-tone blip (440→550Hz)** — you interrupted the agent

### Latency

There's a noticeable pause between when you stop talking and when the agent starts speaking. This comes from three sequential API calls:

1. **Whisper transcription** (~1-2s) — your audio is sent to OpenAI's Whisper API
2. **LLM response** (~1-3s) — the transcript is sent to GPT-4o, response streams back
3. **TTS generation** (~1-3s) — the full response is sent to OpenAI TTS, then playback starts

Total latency is typically 3-8 seconds. The biggest improvement would be streaming TTS sentence-by-sentence (start playing the first sentence while the LLM is still generating the rest). This isn't implemented yet.

## Setup

### Prerequisites

- Python 3.10+
- macOS (tested on macOS, should work on Linux with minor adjustments)
- Headphones (required — speaker output bleeds into mic otherwise)
- OpenAI API key

### Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install sounddevice numpy pyaudio
```

### Configure

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### Run

```bash
source .venv/bin/activate
python test_local.py
```

Put on headphones, wait for the 2-second calibration, then start talking. When you pause for 1.5 seconds, it captures and processes your speech.

### Testing Tips

- Watch the RMS level meter to understand your environment's noise profile
- The `┃` marker on the level bar shows where the speech threshold sits
- The STOP countdown shows silence accumulating toward the 1.5s trigger
- Try playing music at moderate volume — the adaptive threshold should handle it
- Try interrupting a long response by saying "hey hey hey"

## Architecture

```
test_local.py          — Local testing loop (mic → Whisper → LLM → TTS → speaker)
app.py                 — FastAPI server for Twilio (WhatsApp + voice calls)
voice_session.py       — Session manager for Twilio voice calls
stt.py                 — Whisper transcriber for Twilio (mulaw audio)
tts.py                 — TTS engine for Twilio (PCM → mulaw conversion)
backends/
  base.py              — Abstract Backend class
  openai_backend.py    — OpenAI GPT-4o implementation
config.py              — Environment variables and settings
```

The local test (`test_local.py`) is the main development file. The Twilio integration (`app.py`, `voice_session.py`, `stt.py`, `tts.py`) is scaffolded but not yet tested with real calls.

## Next Steps

1. **Improve capture quality** — the speech detection algorithm is the foundation. Better capture = better everything. Test in more environments, tune thresholds, potentially add frequency analysis for high-noise scenarios.

2. **Wire up to a phone number** — deploy with Twilio so you can call or WhatsApp from your phone. No app needed.

3. **Connect to agents** — the backend is pluggable (`backends/base.py`). Add Claude, Claude Code instances, or any agentic system as a backend. The vision is to configure which agents you can talk to and switch between them by voice.

4. **Reduce latency** — stream TTS sentence-by-sentence instead of waiting for the full response. Could also explore faster STT options or local Whisper.

## Tunable Parameters (in test_local.py)

| Parameter | Default | What it does |
|---|---|---|
| `SPEECH_MULTIPLIER` | 2.5 | Speech threshold = ambient × this |
| `SILENCE_DURATION` | 1.5s | How long to wait in silence before capturing |
| `AMBIENT_SMOOTHING` | 0.15 | How fast ambient adapts (higher = faster) |
| `AMBIENT_CALIBRATION` | 2.0s | Initial calibration duration |
| `INTERRUPT_DURATION` | 0.25s | How long you talk over before interrupt triggers |
| `MIN_SPEECH_DURATION` | 0.5s | Minimum speech length to bother transcribing |
