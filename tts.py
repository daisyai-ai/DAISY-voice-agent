import asyncio
import base64
import io
import logging
from openai import AsyncOpenAI
from config import OPENAI_API_KEY

logger = logging.getLogger(__name__)


class TTSEngine:
    """OpenAI TTS — converts text to mulaw audio for Twilio."""

    def __init__(self, voice: str = "alloy"):
        self.client = AsyncOpenAI(api_key=OPENAI_API_KEY)
        self.voice = voice

    async def synthesize(self, text: str) -> bytes:
        """Convert text to 8kHz mulaw audio bytes (Twilio-compatible)."""
        response = await self.client.audio.speech.create(
            model="tts-1",
            voice=self.voice,
            input=text,
            response_format="pcm",  # raw PCM, we convert to mulaw
        )
        pcm_data = response.content
        return self._pcm_to_mulaw(pcm_data)

    async def synthesize_chunked(self, text: str, chunk_size: int = 200) -> list[bytes]:
        """Split long text into chunks and synthesize each.
        Returns list of mulaw audio chunks for streaming playback."""
        sentences = self._split_sentences(text)
        chunks = []
        current = ""
        for sentence in sentences:
            if len(current) + len(sentence) > chunk_size and current:
                chunks.append(current.strip())
                current = sentence
            else:
                current += " " + sentence
        if current.strip():
            chunks.append(current.strip())

        audio_chunks = await asyncio.gather(
            *[self.synthesize(chunk) for chunk in chunks]
        )
        return list(audio_chunks)

    def _split_sentences(self, text: str) -> list[str]:
        import re
        return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]

    @staticmethod
    def _pcm_to_mulaw(pcm_data: bytes) -> bytes:
        """Convert 24kHz 16-bit PCM to 8kHz 8-bit mulaw for Twilio."""
        import audioop
        # OpenAI TTS returns 24kHz 16-bit mono PCM
        # Downsample to 8kHz
        downsampled = audioop.ratecv(pcm_data, 2, 1, 24000, 8000, None)[0]
        # Convert to mulaw
        mulaw = audioop.lin2ulaw(downsampled, 2)
        return mulaw

    @staticmethod
    def audio_to_base64(audio: bytes) -> str:
        return base64.b64encode(audio).decode("utf-8")
