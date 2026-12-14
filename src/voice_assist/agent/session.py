from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4

from voice_assist.llm.booking_agent import BookingAgent
from voice_assist.llm.token_usage import TokenUsage


@dataclass
class CallSession:
    id: str
    caller_phone: str | None = None
    channel: str = "api"  # api | twilio | voice_message
    agent: BookingAgent | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    turn_count: int = 0
    tokens: TokenUsage = field(default_factory=TokenUsage)
    provider_key: str = "env"
    audio_artifacts: dict[str, bytes] = field(default_factory=dict)


class SessionManager:
    def __init__(self) -> None:
        self._sessions: dict[str, CallSession] = {}

    def get(self, session_id: str) -> CallSession | None:
        return self._sessions.get(session_id)

    def create(
        self,
        *,
        session_id: str | None = None,
        caller_phone: str | None = None,
        channel: str = "api",
        agent: BookingAgent,
    ) -> CallSession:
        sid = session_id or str(uuid4())
        session = CallSession(id=sid, caller_phone=caller_phone, channel=channel, agent=agent)
        self._sessions[sid] = session
        return session

    def get_or_create(
        self,
        session_id: str,
        *,
        caller_phone: str | None = None,
        channel: str = "api",
        provider_key: str = "env",
        agent_factory,
    ) -> CallSession:
        existing = self._sessions.get(session_id)
        if existing:
            if caller_phone and not existing.caller_phone:
                existing.caller_phone = caller_phone
            if existing.provider_key != provider_key:
                existing.agent = agent_factory()
                existing.provider_key = provider_key
            return existing
        agent = agent_factory()
        session = self.create(
            session_id=session_id, caller_phone=caller_phone, channel=channel, agent=agent
        )
        session.provider_key = provider_key
        return session

    def store_audio(self, session_id: str, key: str, data: bytes) -> None:
        session = self._sessions[session_id]
        session.audio_artifacts[key] = data

    def pop_audio(self, session_id: str, key: str) -> bytes | None:
        session = self._sessions.get(session_id)
        if not session:
            return None
        return session.audio_artifacts.pop(key, None)