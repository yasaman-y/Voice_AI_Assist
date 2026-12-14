# Voice stack options (for this project)

## Configured providers in this repo

Set in `.env` (each layer independent):

| Env | Values |
|-----|--------|
| `LLM_PROVIDER` | `openai`, `groq`, `gemini`, `nvidia`, `openrouter`, `ollama` |
| `STT_PROVIDER` | `openai`, `groq`, `gemini` |
| `TTS_PROVIDER` | `openai`, `gemini` (`groq` has no TTS — auto-falls back to OpenAI or Gemini) |

Keys: `OPENAI_API_KEY`, `GROQ_API_KEY` ([Groq console](https://console.groq.com/keys)), `GEMINI_API_KEY` (Google AI Studio), `NVIDIA_API_KEY` ([build.nvidia.com](https://build.nvidia.com/) — **LLM only**), `OPENROUTER_API_KEY` ([OpenRouter](https://openrouter.ai/) — **LLM only**, many `:free` models matching Cursor’s free list), **Ollama** — no key; local `OLLAMA_BASE_URL` (**LLM only**).

Cursor-only promo models (e.g. Big Pickle, Tidepool Alpha, Hy4 flash, Iceman) are **not** exposed on a public API; use OpenRouter free slugs or NVIDIA/Ollama instead.

Groq and Gemini **chat** use the OpenAI Python SDK with different `base_url`. Gemini **STT/TTS** use the `google-genai` SDK.

---

| Component | Pipeline MVP | Low-latency / full duplex |
|-----------|--------------|---------------------------|
| STT | OpenAI Whisper API | Realtime model audio in |
| LLM | `gpt-4o-mini` + tools | OpenAI Realtime / GPT-4o |
| TTS | OpenAI TTS / ElevenLabs | Realtime audio out / ElevenLabs streaming |
| Orchestration | Your `VoicePipeline` | LiveKit Agents, Vapi, Retell |
| Phone | Twilio Programmable Voice | Same + Media Streams |

**Recommendation for 3 weeks:** ship pipeline + Twilio `<Gather>` or recorded prompts in week 2; evaluate Vapi or Realtime in week 3 only if stakeholders require interruption.

**Persian:** confirm STT on real user audio early; TTS voice brand matters for trust on payments/booking.