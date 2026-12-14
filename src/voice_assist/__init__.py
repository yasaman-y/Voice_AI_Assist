"""Voice assistant for booking platforms — modular STT, LLM, TTS, CRM, telephony."""

from voice_assist.agent.factory import ApplicationFactory
from voice_assist.agent.voice_assistant import VoiceAssistant

__version__ = "0.2.0"
__all__ = ["ApplicationFactory", "VoiceAssistant"]