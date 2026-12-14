from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from voice_assist.api.deps import get_assistant, get_settings_dep
from voice_assist.api.schemas import (
    ChatRequest,
    ChatResponse,
    ClientConfigResponse,
    LlmModelOption,
    ProviderConfig,
    VoiceMessageRequest,
)
from voice_assist.agent.voice_assistant import VoiceAssistant
from voice_assist.api.errors import (
    ensure_llm_credentials,
    ensure_llm_model,
    ensure_stt_credentials,
    raise_llm_http_or_log,
)
from voice_assist.config.models_catalog import (
    catalog_for_provider,
    default_light_model,
)
from voice_assist.config.settings import (
    ALLOWED_UI_PROVIDERS,
    Settings,
    apply_provider_choice,
    first_configured_llm_provider,
)

router = APIRouter(prefix="/v1", tags=["assistant"])


def _provider_label(settings: Settings, provider: str | None) -> str:
    return provider or settings.llm_provider


def _runtime_from_request(
    settings: Settings,
    provider: str | None,
    llm_model: str | None,
) -> Settings:
    from voice_assist.config.settings import AiProvider

    prov: AiProvider | None = provider if provider in ALLOWED_UI_PROVIDERS else None  # type: ignore
    runtime = apply_provider_choice(settings, prov)
    ensure_llm_model(runtime, llm_model)
    if llm_model:
        from voice_assist.config.models_catalog import apply_llm_model_override

        runtime = apply_llm_model_override(runtime, llm_model)
    return runtime


@router.get("/config", response_model=ClientConfigResponse)
async def client_config(settings: Settings = Depends(get_settings_dep)) -> ClientConfigResponse:
    from voice_assist.config.settings import AiProvider

    providers: dict[str, ProviderConfig] = {}
    for name in sorted(ALLOWED_UI_PROVIDERS):
        pname: AiProvider = name  # type: ignore
        s = apply_provider_choice(settings, pname)
        default_model = default_light_model(pname, s)
        models = catalog_for_provider(pname, s)
        providers[name] = ProviderConfig(
            configured=s.has_llm_credentials(),
            llm=s.has_llm_credentials(),
            stt=s.has_stt_credentials(),
            tts=s.has_tts_credentials(),
            default_model=default_model,
            models=[LlmModelOption(id=m.id, label=m.label, tier=m.tier) for m in models],
        )

    env_choice = apply_provider_choice(settings, settings.llm_provider)
    default_prov = (
        settings.llm_provider
        if env_choice.has_llm_credentials()
        else first_configured_llm_provider(settings) or settings.llm_provider
    )
    default_llm = default_light_model(default_prov, apply_provider_choice(settings, default_prov))
    return ClientConfigResponse(
        default_provider=default_prov,
        default_llm_model=default_llm,
        providers=providers,
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    assistant: VoiceAssistant = Depends(get_assistant),
    settings: Settings = Depends(get_settings_dep),
) -> ChatResponse:
    runtime = _runtime_from_request(settings, body.provider, body.llm_model)
    ensure_llm_credentials(runtime)
    try:
        result = await assistant.handle_text(
            body.message,
            session_id=body.session_id,
            caller_phone=body.caller_phone,
            provider=body.provider,
            llm_model=body.llm_model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise_llm_http_or_log(exc)
    return ChatResponse(
        session_id=result.session_id,
        user_text=result.user_text,
        assistant_text=result.assistant_text,
        assistant_audio_base64=result.assistant_audio_base64,
        audio_play_key=result.audio_play_key,
        provider=_provider_label(settings, body.provider),
        llm_model=result.llm_model,
    )


@router.post("/voice", response_model=ChatResponse)
async def voice_turn(
    file: UploadFile = File(...),
    session_id: str | None = Form(None),
    caller_phone: str | None = Form(None),
    provider: str | None = Form(None),
    llm_model: str | None = Form(None),
    assistant: VoiceAssistant = Depends(get_assistant),
    settings: Settings = Depends(get_settings_dep),
) -> ChatResponse:
    audio = await file.read()
    mime = file.content_type or "audio/wav"
    prov = provider if provider in ALLOWED_UI_PROVIDERS else None
    # Voice STT must not hit OpenAI while that account has no credits.
    if prov in (None, "openai") and settings.gemini_api_key.strip():
        prov = "gemini"
    if prov and llm_model:
        from voice_assist.config.models_catalog import allowed_llm_model_ids

        if llm_model not in allowed_llm_model_ids(prov):  # type: ignore[arg-type]
            llm_model = None
    runtime = _runtime_from_request(settings, prov, llm_model)
    ensure_llm_credentials(runtime)
    ensure_stt_credentials(runtime)
    try:
        result = await assistant.handle_audio(
            audio,
            mime_type=mime,
            session_id=session_id,
            caller_phone=caller_phone,
            provider=prov,  # type: ignore[arg-type]
            llm_model=llm_model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise_llm_http_or_log(exc)
    return ChatResponse(
        session_id=result.session_id,
        user_text=result.user_text,
        assistant_text=result.assistant_text,
        assistant_audio_base64=result.assistant_audio_base64,
        audio_play_key=result.audio_play_key,
        provider=_provider_label(settings, prov),
        llm_model=result.llm_model,
    )


@router.post("/voice-message", response_model=ChatResponse)
async def voice_message(
    body: VoiceMessageRequest,
    assistant: VoiceAssistant = Depends(get_assistant),
    settings: Settings = Depends(get_settings_dep),
) -> ChatResponse:
    runtime = _runtime_from_request(settings, body.provider, body.llm_model)
    ensure_llm_credentials(runtime)
    try:
        result = await assistant.handle_voice_message_url(
            body.media_url,
            session_id=body.session_id,
            caller_phone=body.caller_phone,
            provider=body.provider,
            llm_model=body.llm_model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise_llm_http_or_log(exc)
    return ChatResponse(
        session_id=result.session_id,
        user_text=result.user_text,
        assistant_text=result.assistant_text,
        assistant_audio_base64=result.assistant_audio_base64,
        audio_play_key=result.audio_play_key,
        provider=_provider_label(settings, body.provider),
        llm_model=result.llm_model,
    )