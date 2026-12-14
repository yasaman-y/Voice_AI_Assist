from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from voice_assist.api.deps import get_assistant, get_settings_dep
from voice_assist.api.schemas import (
    ChatRequest,
    ChatResponse,
    RefineRequest,
    ClientConfigResponse,
    UnclearWordOption,
    LlmModelOption,
    ProviderConfig,
    SpeechChoice,
    TokenCounts,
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
    ui_stt_choice,
    ui_tts_choice,
)
from voice_assist.config.speech_catalog import (
    STT_MODELS,
    TTS_MODELS,
    apply_speech_models,
    default_stt_catalog_id,
    default_tts_catalog_id,
    speech_ready,
    speech_unavailable_reason,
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
    stt_model: str | None = None,
    tts_model: str | None = None,
) -> Settings:
    from voice_assist.config.settings import AiProvider

    prov: AiProvider | None = provider if provider in ALLOWED_UI_PROVIDERS else None  # type: ignore
    runtime = apply_provider_choice(settings, prov)
    ensure_llm_model(runtime, llm_model)
    if llm_model:
        from voice_assist.config.models_catalog import apply_llm_model_override

        runtime = apply_llm_model_override(runtime, llm_model)
    return apply_speech_models(runtime, stt_model or None, tts_model or None)


def _speech_choices(models, settings: Settings) -> list[SpeechChoice]:
    return [
        SpeechChoice(
            id=model.id,
            label=model.label,
            source=model.source,
            license=model.license,
            ready=speech_ready(model, settings),
            notes=model.notes,
            hosted=model.hosted,
            unavailable_reason=speech_unavailable_reason(model, settings),
        )
        for model in models
    ]


@router.get("/config", response_model=ClientConfigResponse)
async def client_config(settings: Settings = Depends(get_settings_dep)) -> ClientConfigResponse:
    from voice_assist.config.settings import AiProvider

    providers: dict[str, ProviderConfig] = {}
    for name in sorted(ALLOWED_UI_PROVIDERS):
        pname: AiProvider = name  # type: ignore
        s = apply_provider_choice(settings, pname)
        default_model = default_light_model(pname, s)
        models = catalog_for_provider(pname, s)
        stt_model, stt_label = ui_stt_choice(pname, settings)
        tts_model, tts_label = ui_tts_choice(pname, settings)
        providers[name] = ProviderConfig(
            configured=s.has_llm_credentials(),
            llm=s.has_llm_credentials(),
            stt=s.has_stt_credentials(),
            tts=s.has_tts_credentials(),
            default_model=default_model,
            models=[LlmModelOption(id=m.id, label=m.label, tier=m.tier) for m in models],
            stt_model=stt_model,
            stt_label=stt_label,
            tts_model=tts_model,
            tts_label=tts_label,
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
        default_stt_model=default_stt_catalog_id(default_prov, settings),
        default_tts_model=default_tts_catalog_id(default_prov, settings),
        stt_models=_speech_choices(STT_MODELS, settings),
        tts_models=_speech_choices(TTS_MODELS, settings),
        providers=providers,
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    assistant: VoiceAssistant = Depends(get_assistant),
    settings: Settings = Depends(get_settings_dep),
) -> ChatResponse:
    try:
        runtime = _runtime_from_request(settings, body.provider, body.llm_model, body.stt_model, body.tts_model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    ensure_llm_credentials(runtime)
    try:
        result = await assistant.handle_text(
            body.message,
            session_id=body.session_id,
            caller_phone=body.caller_phone,
            provider=body.provider,
            llm_model=body.llm_model,
            stt_model=body.stt_model,
            tts_model=body.tts_model,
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
        tts_error=result.tts_error,
        tokens=_token_counts(result),
    )


@router.post("/refine", response_model=ChatResponse)
async def refine_turn(
    body: RefineRequest,
    assistant: VoiceAssistant = Depends(get_assistant),
    settings: Settings = Depends(get_settings_dep),
) -> ChatResponse:
    if not body.correct_with_llm and not body.agent_suggestion:
        raise HTTPException(status_code=400, detail="یک گزینه را انتخاب کنید.")
    try:
        runtime = _runtime_from_request(
            settings, body.provider, body.llm_model, body.stt_model, body.tts_model
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    ensure_llm_credentials(runtime)
    try:
        result = await assistant.refine_transcript(
            body.message,
            session_id=body.session_id,
            provider=body.provider,
            llm_model=body.llm_model,
            stt_model=body.stt_model,
            tts_model=body.tts_model,
            correct_with_llm=body.correct_with_llm,
            agent_suggestion=body.agent_suggestion,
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
        tts_error=result.tts_error,
        heard_text=result.heard_text,
        corrected_text=result.corrected_text,
        suggestions=result.suggestions or [],
        unclear=[
            UnclearWordOption(word=item.word, suggestions=item.suggestions)
            for item in (result.unclear or [])
        ],
        tokens=_token_counts(result),
    )


@router.post("/voice", response_model=ChatResponse)
async def voice_turn(
    file: UploadFile = File(...),
    session_id: str | None = Form(None),
    caller_phone: str | None = Form(None),
    provider: str | None = Form(None),
    llm_model: str | None = Form(None),
    stt_model: str | None = Form(None),
    tts_model: str | None = Form(None),
    text: str | None = Form(None),
    correct_with_llm: str | None = Form(None),
    agent_suggestion: str | None = Form(None),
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
    try:
        runtime = _runtime_from_request(settings, prov, llm_model, stt_model, tts_model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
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
            stt_model=stt_model,
            tts_model=tts_model,
            accompanying_text=text,
            review_hearing=False,
            correct_with_llm=_form_flag(correct_with_llm),
            agent_suggestion=_form_flag(agent_suggestion),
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
        needs_clarification=result.needs_clarification,
        unclear=[
            UnclearWordOption(word=item.word, suggestions=item.suggestions)
            for item in (result.unclear or [])
        ],
        tts_error=result.tts_error,
        heard_text=result.heard_text,
        corrected_text=result.corrected_text,
        suggestions=result.suggestions or [],
        tokens=_token_counts(result),
        keep_heard=result.keep_heard,
    )


@router.post("/voice-message", response_model=ChatResponse)
async def voice_message(
    body: VoiceMessageRequest,
    assistant: VoiceAssistant = Depends(get_assistant),
    settings: Settings = Depends(get_settings_dep),
) -> ChatResponse:
    try:
        runtime = _runtime_from_request(
            settings, body.provider, body.llm_model, body.stt_model, body.tts_model
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    ensure_llm_credentials(runtime)
    try:
        result = await assistant.handle_voice_message_url(
            body.media_url,
            session_id=body.session_id,
            caller_phone=body.caller_phone,
            provider=body.provider,
            llm_model=body.llm_model,
            stt_model=body.stt_model,
            tts_model=body.tts_model,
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
        tts_error=result.tts_error,
        tokens=_token_counts(result),
    )


def _form_flag(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "on", "yes"}


def _token_counts(result) -> TokenCounts:
    usage = result.tokens
    if usage is None:
        return TokenCounts()
    return TokenCounts(stt=usage.stt, correct=usage.correct, agent=usage.agent, total=usage.total)