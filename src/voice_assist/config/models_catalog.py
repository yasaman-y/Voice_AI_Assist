from typing import Literal

from pydantic import BaseModel

from voice_assist.config.settings import AiProvider, Settings

ModelTier = Literal["light", "standard"]


class LlmModelOption(BaseModel):
    id: str
    label: str
    tier: ModelTier = "light"


# Curated list for the UI (fast / lower-cost models first).
LLM_MODEL_CATALOG: dict[AiProvider, list[LlmModelOption]] = {
    "openai": [
        LlmModelOption(id="gpt-4o-mini", label="GPT-4o mini (سبک)", tier="light"),
        LlmModelOption(id="gpt-4.1-mini", label="GPT-4.1 mini (سبک)", tier="light"),
        LlmModelOption(id="gpt-4o", label="GPT-4o (قدرتمند)", tier="standard"),
    ],
    "groq": [
        LlmModelOption(id="openai/gpt-oss-20b", label="GPT-OSS 20B (سبک)", tier="light"),
        LlmModelOption(id="llama-3.1-8b-instant", label="Llama 3.1 8B Instant (سبک)", tier="light"),
        LlmModelOption(id="openai/gpt-oss-120b", label="GPT-OSS 120B (قدرتمند)", tier="standard"),
    ],
    "gemini": [
        LlmModelOption(
            id="gemini-3.5-flash-lite",
            label="Gemini 3.5 Flash-Lite (پیشنهادی / سبک)",
            tier="light",
        ),
        LlmModelOption(id="gemini-3.8-flash", label="Gemini 3.8 Flash (سبک)", tier="light"),
    ],
    "nvidia": [
        # Live IDs from https://integrate.api.nvidia.com/v1/models (free preview endpoint).
        LlmModelOption(
            id="nvidia/nemotron-3.5-bolt-e4b",
            label="Nemotron 3.5 Bolt E4B (سبک)",
            tier="light",
        ),
        LlmModelOption(
            id="nvidia/nemotron-3.5-lightning-30b-a3b",
            label="Nemotron 3.5 Lightning",
            tier="light",
        ),
        LlmModelOption(
            id="google/gemma-3-4b-it",
            label="Gemma 3 4B",
            tier="light",
        ),
        LlmModelOption(
            id="thinkingmachines/inkling-2-mini",
            label="Inkling 2 Mini",
            tier="light",
        ),
        LlmModelOption(
            id="thinkingmachines/inkling-2-small",
            label="Inkling 2 Small",
            tier="light",
        ),
        LlmModelOption(
            id="nvidia/nemotron-3.5-super-vl-120b-a12b",
            label="Nemotron 3.5 Super VL",
            tier="standard",
        ),
        LlmModelOption(
            id="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
            label="Nemotron 3 Nano Omni",
            tier="standard",
        ),
        LlmModelOption(
            id="nvidia/nemotron-3-ultra-550b-a55b",
            label="Nemotron 3 Ultra",
            tier="standard",
        ),
        LlmModelOption(
            id="minimaxai/minimax-m3.1-flash",
            label="MiniMax M3.1 Flash",
            tier="standard",
        ),
        LlmModelOption(
            id="mistralai/mistral-large-4-1t-a52b",
            label="Mistral Large 4",
            tier="standard",
        ),
        LlmModelOption(
            id="moonshotai/kimi-k3.1-pro",
            label="Kimi K3.1 Pro",
            tier="standard",
        ),
        LlmModelOption(
            id="stepfun-ai/step-5-preview",
            label="Step 5 Preview",
            tier="standard",
        ),
        LlmModelOption(
            id="z-ai/glm-5.3-flash",
            label="GLM 5.3 Flash",
            tier="standard",
        ),
        LlmModelOption(
            id="poolside/laguna-xs-2.1",
            label="Laguna XS 2.1",
            tier="standard",
        ),
        LlmModelOption(
            id="google/gemma-3-12b-it",
            label="Gemma 3 12B",
            tier="standard",
        ),
        LlmModelOption(
            id="nvidia/cosmos-reason2-8b",
            label="Cosmos Reason 2 8B",
            tier="standard",
        ),
    ],
    "ollama": [
        LlmModelOption(id="llama3.2:1b", label="Llama 3.2 1B (محلی، سبک)", tier="light"),
        LlmModelOption(id="llama3.2:3b", label="Llama 3.2 3B (محلی، سبک)", tier="light"),
    ],
    "openrouter": [
        LlmModelOption(
            id="deepseek/deepseek-v4.1-flash:free",
            label="DeepSeek V4.1 Flash (رایگان)",
            tier="light",
        ),
        LlmModelOption(id="recursive/flint-v1.1:free", label="Flint 1.1 (رایگان)", tier="light"),
        LlmModelOption(id="meta/muse-ember-1.1:free", label="Muse Ember 1.1 (رایگان)", tier="light"),
        LlmModelOption(
            id="nvidia/nemotron-3.5-lightning:free",
            label="Nemotron 3.5 Lightning (رایگان)",
            tier="light",
        ),
        LlmModelOption(
            id="nvidia/nemotron-3.5-super-vl:free",
            label="Nemotron 3.5 Super VL (رایگان)",
            tier="light",
        ),
        LlmModelOption(
            id="subquadratic/subq-savant-1.4:free",
            label="SubQ Savant 1.4 (رایگان)",
            tier="standard",
        ),
        LlmModelOption(
            id="liquid/lfm-3-1.7b:free",
            label="LFM 3 1.7B (رایگان)",
            tier="light",
        ),
    ],
}


def allowed_llm_model_ids(provider: AiProvider) -> set[str]:
    return {m.id for m in LLM_MODEL_CATALOG[provider]}


def default_light_model(provider: AiProvider, settings: Settings) -> str:
    """Env default if it is in catalog; else first light tier model."""
    if provider == "gemini":
        from voice_assist.config.gemini_models import GEMINI_RECOMMENDED_CHAT

        return GEMINI_RECOMMENDED_CHAT
    env_default = settings.resolved_llm_model()
    if env_default in allowed_llm_model_ids(provider):
        return env_default
    for m in LLM_MODEL_CATALOG[provider]:
        if m.tier == "light":
            return m.id
    return LLM_MODEL_CATALOG[provider][0].id


def ui_stt_choice(provider: AiProvider, settings: Settings) -> tuple[str, str]:
    """Speech-to-text model the voice button will actually use for this provider."""
    from voice_assist.config.gemini_models import GEMINI_RECOMMENDED_CHAT
    from voice_assist.config.settings import apply_provider_choice

    if provider == "openai" and settings.gemini_api_key.strip():
        return GEMINI_RECOMMENDED_CHAT, "Gemini 3.5 Flash-Lite"
    runtime = apply_provider_choice(settings, provider)
    model = runtime.resolved_stt_model()
    if runtime.stt_provider == "groq":
        label = "Whisper Large v3" if "large" in model else model
        return model, label
    if runtime.stt_provider == "gemini":
        label = "Gemini 3.5 Flash-Lite" if model == GEMINI_RECOMMENDED_CHAT else model
        return model, label
    if runtime.stt_provider == "openai":
        label = "Whisper" if model == "whisper-1" else model
        return model, label
    return model, model


def ui_tts_choice(provider: AiProvider, settings: Settings) -> tuple[str, str]:
    """Text-to-speech model that speaks the reply for this provider."""
    from voice_assist.config.settings import apply_provider_choice

    # A voice turn sent as OpenAI is handled by Gemini when that key exists.
    if provider == "openai" and settings.gemini_api_key.strip():
        runtime = apply_provider_choice(settings, "gemini")
    else:
        runtime = apply_provider_choice(settings, provider)
    model = runtime.resolved_tts_model()
    speaker = runtime.resolved_tts_provider()
    if speaker == "gemini":
        label = "Gemini 2.5 Flash TTS" if "2.5-flash" in model else model
        return model, label
    if speaker == "openai":
        label = "GPT-4o mini TTS" if model == "gpt-4o-mini-tts" else model
        return model, label
    return model, model


def catalog_for_provider(provider: AiProvider, settings: Settings) -> list[LlmModelOption]:
    return list(LLM_MODEL_CATALOG[provider])


def apply_llm_model_override(settings: Settings, model_id: str) -> Settings:
    provider = settings.llm_provider
    if provider == "openai":
        return settings.model_copy(update={"openai_model": model_id})
    if provider == "groq":
        return settings.model_copy(update={"groq_model": model_id})
    if provider == "nvidia":
        return settings.model_copy(update={"nvidia_model": model_id})
    if provider == "ollama":
        return settings.model_copy(update={"ollama_model": model_id})
    if provider == "openrouter":
        return settings.model_copy(update={"openrouter_model": model_id})
    return settings.model_copy(update={"gemini_model": model_id})


def build_runtime_settings(
    settings: Settings,
    provider: AiProvider | None,
    llm_model: str | None,
) -> Settings:
    from voice_assist.config.settings import apply_provider_choice

    runtime = apply_provider_choice(settings, provider)
    if llm_model:
        if llm_model not in allowed_llm_model_ids(runtime.llm_provider):
            msg = f"Unknown model '{llm_model}' for {runtime.llm_provider}"
            raise ValueError(msg)
        runtime = apply_llm_model_override(runtime, llm_model)
    return runtime