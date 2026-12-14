import base64
import logging
from dataclasses import dataclass
from xml.sax.saxutils import escape

from voice_assist.agent.pipeline import TurnResult, VoicePipeline
from voice_assist.agent.session import SessionManager
from voice_assist.config.models_catalog import build_runtime_settings
from voice_assist.config.speech_catalog import apply_speech_models
from voice_assist.config.settings import (
    AiProvider,
    Settings,
    provider_stack_key,
)
from voice_assist.crm.base import CrmClient
from voice_assist.llm.booking_agent import BookingAgent
from voice_assist.llm.hearing_check import UnclearWord, correct_transcript, sentences_close
from voice_assist.llm.token_usage import TokenUsage
from voice_assist.providers.errors import SpeechProviderError
from voice_assist.providers.registry import ProviderRegistry
from voice_assist.telephony.twiml import gather_speech, play_or_say, twiml_response

_log = logging.getLogger("voice_assist.agent")


@dataclass
class AssistantReply:
    session_id: str
    user_text: str
    assistant_text: str
    assistant_audio_base64: str | None = None
    audio_play_key: str | None = None
    llm_model: str | None = None
    needs_clarification: bool = False
    unclear: list[UnclearWord] | None = None
    tts_error: str | None = None
    heard_text: str | None = None
    corrected_text: str | None = None
    suggestions: list[str] | None = None
    tokens: TokenUsage | None = None
    keep_heard: bool = False


class VoiceAssistant:
    """Application-facing agent: sessions, text, audio, Twilio, voice messages."""

    def __init__(
        self,
        settings: Settings,
        crm: CrmClient,
        sessions: SessionManager,
        factory,
    ) -> None:
        self._settings = settings
        self._crm = crm
        self._sessions = sessions
        self._factory = factory
        self._log = logging.getLogger(__name__)

    def _runtime_settings(
        self,
        provider: AiProvider | None,
        llm_model: str | None = None,
        stt_model: str | None = None,
        tts_model: str | None = None,
    ) -> Settings:
        runtime = build_runtime_settings(self._settings, provider, llm_model)
        return apply_speech_models(runtime, stt_model, tts_model)

    def _pipeline_for(self, agent: BookingAgent, runtime: Settings) -> VoicePipeline:
        reg = ProviderRegistry(runtime)
        return VoicePipeline(
            reg.create_stt(),
            agent,
            reg.create_tts(),
            synthesize_audio=runtime.speech_output_enabled(),
            settings=runtime,
        )

    def _open_session(
        self,
        sid: str,
        *,
        runtime: Settings,
        caller_phone: str | None,
        channel: str,
    ):
        pkey = provider_stack_key(runtime)

        def make_agent():
            return self._factory.new_booking_agent(runtime)

        return self._sessions.get_or_create(
            sid,
            caller_phone=caller_phone,
            channel=channel,
            provider_key=pkey,
            agent_factory=make_agent,
        )

    async def _prime_caller(self, agent: BookingAgent, phone: str | None) -> None:
        if not phone:
            return
        await agent.set_caller_phone(phone)
        customer = await self._crm.find_customer_by_phone(phone)
        if customer:
            await agent.add_context_note(
                f"تماس از شماره {phone}. مشتری در CRM: {customer.name or 'بدون نام'}."
            )
        else:
            await agent.add_context_note(f"تماس از شماره {phone}. مشتری در CRM یافت نشد.")

    async def handle_text(
        self,
        text: str,
        *,
        session_id: str | None = None,
        caller_phone: str | None = None,
        channel: str = "api",
        provider: AiProvider | None = None,
        llm_model: str | None = None,
        stt_model: str | None = None,
        tts_model: str | None = None,
    ) -> AssistantReply:
        runtime = self._runtime_settings(provider, llm_model, stt_model, tts_model)
        sid = session_id or "default"
        session = self._open_session(
            sid, runtime=runtime, caller_phone=caller_phone, channel=channel
        )
        agent = session.agent
        assert agent is not None
        await self._prime_caller(agent, caller_phone or session.caller_phone)
        assistant_text = await agent.reply(text)
        session.tokens.add(agent=agent.last_turn_tokens)
        session.turn_count += 1
        audio_b64 = None
        play_key = None
        tts_error = None
        if runtime.speech_output_enabled():
            try:
                audio = await ProviderRegistry(runtime).create_tts().synthesize(assistant_text)
                play_key = f"{sid}-t{session.turn_count}"
                self._sessions.store_audio(sid, play_key, audio)
                audio_b64 = base64.b64encode(audio).decode("ascii")
            except SpeechProviderError as exc:
                tts_error = str(exc)
                _log.warning("TTS failed (%s); returning text only.", exc)
            except Exception as exc:
                _log.warning(
                    "TTS failed (%s); returning text only. Use TTS_PROVIDER=openai with credits or Groq+OpenAI.",
                    exc,
                )
        return AssistantReply(
            session_id=sid,
            user_text=text,
            assistant_text=assistant_text,
            assistant_audio_base64=audio_b64,
            audio_play_key=play_key,
            llm_model=runtime.resolved_llm_model(),
            tts_error=tts_error,
            tokens=session.tokens.snapshot(),
        )

    async def refine_transcript(
        self,
        text: str,
        *,
        session_id: str | None = None,
        provider: AiProvider | None = None,
        llm_model: str | None = None,
        stt_model: str | None = None,
        tts_model: str | None = None,
        correct_with_llm: bool = False,
        agent_suggestion: bool = False,
    ) -> AssistantReply:
        """Optional steps after a shown transcript: LLM correction, then the agent suggestion."""
        runtime = self._runtime_settings(provider, llm_model, stt_model, tts_model)
        sid = session_id or "default"
        session = self._open_session(sid, runtime=runtime, caller_phone=None, channel="api")
        agent = session.agent
        assert agent is not None
        heard = " ".join((text or "").split())
        corrected = ""
        best = heard
        if correct_with_llm and heard:
            correction = await correct_transcript(runtime, heard)
            corrected = correction.corrected or heard
            session.tokens.add(correct=correction.tokens)
            best = corrected if sentences_close(heard, corrected) else heard
        assistant_text = ""
        audio_b64 = None
        play_key = None
        tts_error = None
        if agent_suggestion and best:
            assistant_text = await agent.reply(best)
            session.tokens.add(agent=agent.last_turn_tokens)
            session.turn_count += 1
            if runtime.speech_output_enabled():
                try:
                    audio = await ProviderRegistry(runtime).create_tts().synthesize(assistant_text)
                    play_key = f"{sid}-t{session.turn_count}"
                    self._sessions.store_audio(sid, play_key, audio)
                    audio_b64 = base64.b64encode(audio).decode("ascii")
                except SpeechProviderError as exc:
                    tts_error = str(exc)
                    _log.warning("TTS failed (%s); returning text only.", exc)
                except Exception as exc:
                    _log.warning("TTS failed (%s); returning text only.", exc)
        return AssistantReply(
            session_id=sid,
            user_text=heard,
            assistant_text=assistant_text,
            assistant_audio_base64=audio_b64,
            audio_play_key=play_key,
            llm_model=runtime.resolved_llm_model(),
            tts_error=tts_error,
            heard_text=heard,
            corrected_text=corrected if correct_with_llm else None,
            tokens=session.tokens.snapshot(),
        )

    async def handle_audio(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str = "audio/wav",
        session_id: str | None = None,
        caller_phone: str | None = None,
        channel: str = "api",
        provider: AiProvider | None = None,
        llm_model: str | None = None,
        stt_model: str | None = None,
        tts_model: str | None = None,
        accompanying_text: str | None = None,
        review_hearing: bool = False,
        correct_with_llm: bool = False,
        agent_suggestion: bool = False,
    ) -> AssistantReply:
        from voice_assist.agent.pipeline import compose_user_message

        runtime = self._runtime_settings(provider, llm_model, stt_model, tts_model)
        sid = session_id or "default"
        session = self._open_session(
            sid, runtime=runtime, caller_phone=caller_phone, channel=channel
        )
        agent = session.agent
        assert agent is not None
        await self._prime_caller(agent, caller_phone or session.caller_phone)
        pipeline = self._pipeline_for(agent, runtime)
        transcript = await pipeline.transcribe(audio_bytes, mime_type=mime_type)
        heard = " ".join((transcript or "").split())
        best = heard
        corrected = ""
        alternatives: list[str] = []
        correct_tokens = 0
        keep_heard = False
        use_correction = correct_with_llm or review_hearing
        if use_correction and heard:
            correction = await correct_transcript(runtime, heard)
            corrected = correction.corrected or heard
            best = corrected
            correct_tokens = correction.tokens
            if best and not sentences_close(heard, best):
                keep_heard = True
                alternatives = [best]
                best = heard
            for item in correction.alternatives:
                sentence = " ".join(item.split())
                if sentence and sentence not in alternatives and sentence != heard and sentence != best:
                    alternatives.append(sentence)
        session.tokens.add(
            stt=pipeline.last_stt_tokens,
            correct=correct_tokens + pipeline.last_cleanup_tokens,
        )
        shown = heard or best
        user_text = compose_user_message(shown, accompanying_text)
        if review_hearing and not correct_with_llm and (alternatives or keep_heard):
            note = (
                "این پیشنهاد با حرف شما فرق دارد. همان جملهٔ شنیده‌شده انتخاب شده است."
                if keep_heard
                else f"بهترین برداشت من این است:\n{best}"
            )
            return AssistantReply(
                session_id=sid,
                user_text=user_text,
                assistant_text=note,
                llm_model=runtime.resolved_llm_model(),
                needs_clarification=True,
                heard_text=heard,
                corrected_text=best,
                suggestions=alternatives,
                tokens=session.tokens.snapshot(),
                keep_heard=keep_heard,
            )
        assistant_text = ""
        if agent_suggestion or review_hearing:
            assistant_text = await agent.reply(compose_user_message(best, accompanying_text))
            session.tokens.add(agent=agent.last_turn_tokens)
        audio_out = await pipeline.synthesize(assistant_text) if assistant_text else None
        turn = TurnResult(
            user_text=user_text,
            assistant_text=assistant_text,
            assistant_audio=audio_out,
        )
        session.turn_count += 1
        play_key = None
        if turn.assistant_audio:
            play_key = f"{sid}-t{session.turn_count}"
            self._sessions.store_audio(sid, play_key, turn.assistant_audio)
        audio_b64 = (
            base64.b64encode(turn.assistant_audio).decode("ascii") if turn.assistant_audio else None
        )
        return AssistantReply(
            session_id=sid,
            user_text=turn.user_text,
            assistant_text=turn.assistant_text,
            assistant_audio_base64=audio_b64,
            audio_play_key=play_key,
            llm_model=runtime.resolved_llm_model(),
            tts_error=pipeline.last_tts_error,
            heard_text=heard,
            corrected_text=corrected if use_correction else None,
            tokens=session.tokens.snapshot(),
        )

    async def handle_voice_message_url(
        self,
        media_url: str,
        *,
        session_id: str,
        caller_phone: str | None = None,
        provider: AiProvider | None = None,
        llm_model: str | None = None,
        stt_model: str | None = None,
        tts_model: str | None = None,
    ) -> AssistantReply:
        import httpx

        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.get(media_url)
            r.raise_for_status()
            content_type = r.headers.get("content-type", "audio/ogg")
        return await self.handle_audio(
            r.content,
            mime_type=content_type,
            session_id=session_id,
            caller_phone=caller_phone,
            channel="voice_message",
            provider=provider,
            llm_model=llm_model,
            stt_model=stt_model,
            tts_model=tts_model,
        )

    def get_playback_audio(self, session_id: str, key: str) -> bytes | None:
        return self._sessions.pop_audio(session_id, key)

    def peek_playback_audio(self, session_id: str, key: str) -> bytes | None:
        session = self._sessions.get(session_id)
        if not session:
            return None
        return session.audio_artifacts.get(key)

    async def twiml_inbound(self, call_sid: str, from_number: str | None) -> str:
        greeting = (
            "سلام، به پشتیبانی رزرو و فروش خوش آمدید. "
            "لطفاً بفرمایید برای رزرو، پیگیری سفارش یا سوال دیگر چه کمکی از دست من برمی‌آید؟"
        )
        gather_url = f"{self._settings.public_base_url.rstrip('/')}/twilio/voice/gather"
        body = play_or_say(greeting, language=self._settings.twilio_say_language)
        body += gather_speech(gather_url)
        return twiml_response(body)

    async def twiml_after_speech(
        self,
        call_sid: str,
        from_number: str | None,
        speech: str | None,
    ) -> str:
        if not speech or not speech.strip():
            retry = "متوجه نشدم. لطفاً دوباره بفرمایید."
            gather_url = f"{self._settings.public_base_url.rstrip('/')}/twilio/voice/gather"
            body = play_or_say(retry, language=self._settings.twilio_say_language)
            body += gather_speech(gather_url)
            return twiml_response(body)

        reply = await self.handle_text(
            speech.strip(),
            session_id=call_sid,
            caller_phone=from_number,
            channel="twilio",
        )
        self._log.info("twilio turn call=%s user=%r assistant=%r", call_sid, speech, reply.assistant_text)

        body = ""
        if reply.audio_play_key and self._settings.use_openai_tts_on_calls:
            play_url = (
                f"{self._settings.public_base_url.rstrip('/')}/media/{call_sid}/{reply.audio_play_key}.mp3"
            )
            body += f'<Play>{escape(play_url)}</Play>'
        else:
            safe = _sanitize_for_twilio_say(reply.assistant_text)
            body += play_or_say(safe, language=self._settings.twilio_say_language)

        if _should_continue_call(reply.assistant_text):
            gather_url = f"{self._settings.public_base_url.rstrip('/')}/twilio/voice/gather"
            body += gather_speech(gather_url)
        else:
            body += play_or_say("ممنون از تماس شما. روز خوبی داشته باشید.", language="fa-IR")

        return twiml_response(body)


def _sanitize_for_twilio_say(text: str, max_len: int = 450) -> str:
    t = text.strip()
    if len(t) > max_len:
        t = t[: max_len - 3] + "..."
    return t


def _should_continue_call(assistant_text: str) -> bool:
    lower = assistant_text.lower()
    if "اپراتور" in assistant_text or "handoff" in lower:
        return False
    if any(x in assistant_text for x in ("ثبت شد", "تأیید شد", "تایید شد", "انجام شد")):
        return True
    return True