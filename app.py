import asyncio
import base64
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, Response
from fastapi.responses import JSONResponse
from twilio.twiml.voice_response import VoiceResponse, Connect
from twilio.rest import Client as TwilioClient

from config import (
    TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_WHATSAPP_NUMBER, SERVER_URL,
)
from voice_session import VoiceSession
from tts import TTSEngine
from backends import OpenAIBackend

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Active sessions keyed by call SID
sessions: dict[str, VoiceSession] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("DAISY voice agent starting up")
    yield
    # Cleanup all sessions
    for session in sessions.values():
        await session.stop()
    sessions.clear()


app = FastAPI(title="DAISY Voice Agent", lifespan=lifespan)


# --- WhatsApp text message handling ---

@app.post("/webhook/whatsapp")
async def whatsapp_webhook(request: Request):
    """Handle incoming WhatsApp text messages."""
    form = await request.form()
    body = form.get("Body", "")
    from_number = form.get("From", "")
    logger.info(f"WhatsApp message from {from_number}: {body}")

    # For text messages, just send to backend and reply
    backend = OpenAIBackend()
    messages = [{"role": "user", "content": body}]
    response_text = ""
    async for chunk in backend.chat(messages, system="You are DAISY, a helpful assistant. Keep responses concise."):
        response_text += chunk

    # Reply via Twilio
    twilio_client = TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    twilio_client.messages.create(
        body=response_text,
        from_=TWILIO_WHATSAPP_NUMBER,
        to=from_number,
    )
    return Response(content="", media_type="text/xml")


# --- Voice call handling ---

@app.post("/webhook/voice")
async def voice_webhook(request: Request):
    """Twilio calls this when a voice call comes in.
    We tell Twilio to open a WebSocket stream to us."""
    response = VoiceResponse()
    response.say("Connected to DAISY. Start speaking, say stop when you're done.", voice="alice")
    connect = Connect()
    connect.stream(url=f"wss://{SERVER_URL.replace('https://', '').replace('http://', '')}/stream")
    response.append(connect)
    return Response(content=str(response), media_type="text/xml")


@app.websocket("/stream")
async def websocket_stream(websocket: WebSocket):
    """Handle Twilio Media Stream WebSocket.
    Receives audio, processes it through the voice session pipeline."""
    await websocket.accept()
    session = None
    stream_sid = None

    try:
        async for message in websocket.iter_text():
            data = json.loads(message)
            event = data.get("event")

            if event == "start":
                stream_sid = data["start"]["streamSid"]
                call_sid = data["start"]["callSid"]
                logger.info(f"Stream started: {stream_sid} (call: {call_sid})")

                async def send_audio(audio_bytes: bytes):
                    """Send mulaw audio back to Twilio via the media stream."""
                    payload = base64.b64encode(audio_bytes).decode("utf-8")
                    await websocket.send_json({
                        "event": "media",
                        "streamSid": stream_sid,
                        "media": {"payload": payload},
                    })

                backend = OpenAIBackend()
                session = VoiceSession(backend, send_audio)
                sessions[call_sid] = session
                await session.start()

            elif event == "media" and session:
                # Decode audio and feed to transcriber
                audio = base64.b64decode(data["media"]["payload"])
                await session.receive_audio(audio)

            elif event == "stop":
                logger.info(f"Stream stopped: {stream_sid}")
                break

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    finally:
        if session:
            await session.stop()
            # Remove from active sessions
            sessions.pop(stream_sid, None)


# --- Health check ---

@app.get("/health")
async def health():
    return {"status": "ok", "active_sessions": len(sessions)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
