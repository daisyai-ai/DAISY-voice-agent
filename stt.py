import asyncio
import io
import logging
import struct
import tempfile
from openai import AsyncOpenAI
from config import OPENAI_API_KEY

logger = logging.getLogger(__name__)

# mulaw decode table for amplitude detection
MULAW_DECODE = []
for i in range(256):
    val = ~i
    sign = val & 0x80
    exponent = (val >> 4) & 0x07
    mantissa = val & 0x0F
    sample = (mantissa << 3) + 0x84
    sample <<= exponent
    sample -= 0x84
    if sign:
        sample = -sample
    MULAW_DECODE.append(sample)


def mulaw_to_linear(data: bytes) -> list[int]:
    return [MULAW_DECODE[b] for b in data]


def audio_energy(data: bytes) -> float:
    """RMS energy of mulaw audio. Returns 0-1 normalized value."""
    if not data:
        return 0.0
    samples = mulaw_to_linear(data)
    rms = (sum(s * s for s in samples) / len(samples)) ** 0.5
    return rms / 32768.0


def mulaw_to_wav(audio_buffer: bytes, sample_rate: int = 8000) -> bytes:
    """Convert raw mulaw bytes to a WAV file in memory (PCM 16-bit) for Whisper."""
    import wave
    samples = mulaw_to_linear(audio_buffer)
    pcm = struct.pack(f"<{len(samples)}h", *samples)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


class WhisperTranscriber:
    """Buffers audio, detects speech/silence, transcribes with Whisper.

    Logic:
    - Audio comes in continuously as mulaw bytes from Twilio
    - We track energy levels to detect speech start and silence
    - Once we detect speech followed by sufficient silence, we send
      the buffered audio to Whisper for transcription
    - This avoids false triggers from background noise (wind, traffic)
    """

    def __init__(
        self,
        silence_threshold: float = 0.005,
        speech_threshold: float = 0.01,
        silence_duration: float = 3.0,
        min_speech_duration: float = 0.5,
        sample_rate: int = 8000,
    ):
        self.client = AsyncOpenAI(api_key=OPENAI_API_KEY)
        self.silence_threshold = silence_threshold
        self.speech_threshold = speech_threshold
        self.silence_duration = silence_duration
        self.min_speech_duration = min_speech_duration
        self.sample_rate = sample_rate

        self.audio_buffer = bytearray()
        self.transcript_queue: asyncio.Queue[str] = asyncio.Queue()

        self._has_speech = False
        self._silence_start: float | None = None
        self._speech_start: float | None = None
        self._lock = asyncio.Lock()

    async def feed_audio(self, audio_bytes: bytes):
        """Feed incoming mulaw audio. Automatically detects silence and transcribes."""
        async with self._lock:
            self.audio_buffer.extend(audio_bytes)

            energy = audio_energy(audio_bytes)
            now = asyncio.get_event_loop().time()

            if energy > self.speech_threshold:
                # Speech detected
                if not self._has_speech:
                    self._has_speech = True
                    self._speech_start = now
                    logger.info("Speech started")
                self._silence_start = None

            elif energy < self.silence_threshold and self._has_speech:
                # Silence after speech
                if self._silence_start is None:
                    self._silence_start = now
                elif (now - self._silence_start) >= self.silence_duration:
                    # Long enough silence — transcribe what we have
                    speech_duration = now - (self._speech_start or now)
                    if speech_duration >= self.min_speech_duration:
                        audio_data = bytes(self.audio_buffer)
                        self._reset()
                        # Transcribe in background so we don't block audio intake
                        asyncio.create_task(self._transcribe(audio_data))
                    else:
                        self._reset()

    async def _transcribe(self, audio_data: bytes):
        """Send audio to Whisper and put result on the queue."""
        try:
            wav_data = mulaw_to_wav(audio_data, self.sample_rate)
            logger.info(f"Sending {len(audio_data)} bytes to Whisper ({len(audio_data) / self.sample_rate:.1f}s)")

            # Write to a temp file since the API expects a file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as f:
                f.write(wav_data)
                f.flush()
                f.seek(0)
                result = await self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=f,
                    language="en",
                )

            text = result.text.strip()
            if text:
                logger.info(f"Whisper transcript: {text}")
                await self.transcript_queue.put(text)
            else:
                logger.info("Whisper returned empty transcript")
        except Exception as e:
            logger.error(f"Whisper transcription error: {e}")

    def _reset(self):
        self.audio_buffer.clear()
        self._has_speech = False
        self._silence_start = None
        self._speech_start = None

    def reset(self):
        """Public reset — clear buffer and state."""
        self._reset()
