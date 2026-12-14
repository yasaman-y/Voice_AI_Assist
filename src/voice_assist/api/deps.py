from fastapi import Request

from voice_assist.agent.voice_assistant import VoiceAssistant
from voice_assist.config.settings import Settings, get_settings


def get_assistant(request: Request) -> VoiceAssistant:
    return request.app.state.voice_assistant


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings