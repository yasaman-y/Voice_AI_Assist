import logging

from voice_assist.agent.pipeline import VoicePipeline
from voice_assist.agent.session import SessionManager
from voice_assist.agent.voice_assistant import VoiceAssistant
from voice_assist.config.settings import Settings, get_settings
from voice_assist.crm.base import CrmClient
from voice_assist.crm.http_client import HttpCrmClient
from voice_assist.crm.mock_client import MockCrmClient
from voice_assist.llm.booking_agent import BookingAgent
from voice_assist.providers.registry import ProviderRegistry


def build_crm(settings: Settings) -> CrmClient:
    if settings.crm_mode == "http":
        return HttpCrmClient(settings)
    return MockCrmClient()


class ApplicationFactory:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._providers = ProviderRegistry(self.settings)
        self._crm = build_crm(self.settings)
        self._sessions = SessionManager()
        self._log = logging.getLogger(__name__)

    def new_booking_agent(self, settings: Settings | None = None) -> BookingAgent:
        s = settings or self.settings
        reg = ProviderRegistry(s)
        return BookingAgent(s, self._crm, client=reg.llm_client)

    def new_pipeline(self, *, synthesize_audio: bool = True) -> VoicePipeline:
        return VoicePipeline(
            self._providers.create_stt(),
            self.new_booking_agent(),
            self._providers.create_tts(),
            synthesize_audio=synthesize_audio and self.settings.speech_output_enabled(),
            settings=self.settings,
        )

    def build_voice_assistant(self) -> VoiceAssistant:
        return VoiceAssistant(
            settings=self.settings,
            crm=self._crm,
            sessions=self._sessions,
            factory=self,
        )