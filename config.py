import os
from dotenv import load_dotenv

load_dotenv()

TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_WHATSAPP_NUMBER = os.getenv("TWILIO_WHATSAPP_NUMBER", "whatsapp:+14155238886")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SERVER_URL = os.getenv("SERVER_URL", "http://localhost:8000")

# Silence detection settings (seconds)
SILENCE_DURATION = float(os.getenv("SILENCE_DURATION", "3.0"))

# Voice commands (detected after transcription)
INTERRUPT_COMMANDS = {"shut up", "pause", "cancel"}
READBACK_COMMANDS = {"read that back", "repeat that", "say that again"}
