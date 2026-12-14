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

**Persian STT:** self-host BuzzASR for general accuracy, Whisper medium SPS for casual speech, and Nemotron podcast for conversational streaming. In the cloud, Soniox is the low-cost realtime choice and Speechmatics is the dialect/batch choice.

**Persian TTS:** ElevenLabs v3/v4 or Azure Dilara/Farid when you can call an API. Locally, ParsVoice clones a voice and Piper (gyro, amir, ganji, ganji_adabi, magnoliasis, reza_ibrahim, plus Mana) runs on CPU. Pair Piper with [Piper-with-LCA-Phonemizer](https://github.com/MahtaFetrat/Piper-with-LCA-Phonemizer) for the ezafe. Google Cloud TTS and Amazon Polly have no built-in Persian voice. `gpt-4o-mini-tts` and `tts-1` shut down on 6 Jan 2027.

Every TTS call folds Arabic `ي`/`ك` to Persian `ی`/`ک` and keeps the half-space (ZWNJ). For a conversational voice, write the spoken forms yourself (`می‌خوام` rather than `می‌خواهم`).

## Persian speech models

Open weights run on this machine. Proprietary rows are HTTP APIs and stay disabled until their key is set.

| Role | Open weights | Proprietary API |
|------|----------------|-----------------|
| STT | BuzzASR/persian (about 4.7% CER), Whisper turbo and medium/small SPS, Parakeet CTC, Nemotron streaming plus the podcast fine-tune, SeamlessM4T v2, Wav2Vec2 ShEMO | Soniox, Speechmatics Enhanced (about 17% WER, Iranian/Dari/Tajik), Deepgram Nova-3, AssemblyAI Universal, OpenAI transcribe, Azure, Google Chirp 2 |
| TTS | Piper `fa_IR` voices and Mana, ParsVoice XTTS (MIT weights, CC BY-NC data), Audio8 (Apache 2.0, early), MMS-TTS (CC-BY-NC) | ElevenLabs v3/v4 only, Azure Dilara and Farid, Gemini preview, OpenAI `gpt-4o-mini-tts` until 6 Jan 2027, Sonex Pāṇini |

`gpt-realtime-2.1-mini` is listed and disabled: it is a full-duplex session, not the one-shot speech endpoint.