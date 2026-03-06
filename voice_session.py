import asyncio
import logging
from typing import Callable, Awaitable

from stt import WhisperTranscriber
from tts import TTSEngine
from backends.base import Backend
from config import INTERRUPT_COMMANDS, READBACK_COMMANDS

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are DAISY, a voice assistant accessed via phone/WhatsApp.
Keep responses concise and conversational — they will be read aloud.
Use short sentences. Avoid markdown, bullet points, or formatting.
If the user's request is ambiguous, ask a clarifying question."""


class VoiceSession:
    """Manages a single voice call session.

    Flow:
    1. Audio streams in → buffered until silence detected
    2. Silence after speech → audio sent to Whisper → transcript
    3. Transcript sent to LLM → response spoken back via TTS
    4. User can interrupt or request readback
    """

    def __init__(self, backend: Backend, send_audio: Callable[[bytes], Awaitable[None]]):
        self.backend = backend
        self.send_audio = send_audio
        self.transcriber = WhisperTranscriber()
        self.tts = TTSEngine()
        self.messages: list[dict] = []
        self.last_response = ""
        self._responding = False
        self._cancel_response = asyncio.Event()
        self._transcript_task: asyncio.Task | None = None

    async def start(self):
        self._transcript_task = asyncio.create_task(self._process_transcripts())
        logger.info("Voice session started")

    async def stop(self):
        if self._transcript_task:
            self._transcript_task.cancel()
        logger.info("Voice session stopped")

    async def receive_audio(self, audio_bytes: bytes):
        await self.transcriber.feed_audio(audio_bytes)

    async def _process_transcripts(self):
        """Listen for transcripts from Whisper and handle them."""
        while True:
            try:
                text = await self.transcriber.transcript_queue.get()
            except asyncio.CancelledError:
                break

            logger.info(f"Processing transcript: {text}")
            lower = text.lower().strip()

            # Check for special commands
            command = self._extract_command(lower)
            if command == "interrupt":
                self._cancel_response.set()
            elif command == "readback":
                if self.last_response:
                    await self._speak(self.last_response)
            else:
                # Normal speech — submit to LLM
                await self._handle_submit(text)

    def _extract_command(self, text: str) -> str | None:
        for cmd in INTERRUPT_COMMANDS:
            if text.strip().lower() in (cmd, f"{cmd}."):
                return "interrupt"
        for cmd in READBACK_COMMANDS:
            if text.strip().lower() in (cmd, f"{cmd}."):
                return "readback"
        return None

    async def _handle_submit(self, user_text: str):
        logger.info(f"Submitting to backend: {user_text}")
        self._cancel_response.clear()
        self._responding = True

        self.messages.append({"role": "user", "content": user_text})

        # Audio feedback
        await self._speak("Got it, thinking...")

        # Get LLM response
        full_response = ""
        try:
            async for chunk in self.backend.chat(self.messages, system=SYSTEM_PROMPT):
                if self._cancel_response.is_set():
                    full_response += " [interrupted]"
                    break
                full_response += chunk
        except Exception as e:
            logger.error(f"Backend error: {e}")
            full_response = "Sorry, I ran into an error processing that."

        self.last_response = full_response
        self.messages.append({"role": "assistant", "content": full_response})
        self._responding = False

        if not self._cancel_response.is_set():
            await self._speak(full_response)

    async def _speak(self, text: str):
        """Convert text to audio and send back to caller."""
        try:
            audio_chunks = await self.tts.synthesize_chunked(text)
            for chunk in audio_chunks:
                if self._cancel_response.is_set():
                    break
                await self.send_audio(chunk)
        except Exception as e:
            logger.error(f"TTS error: {e}")
