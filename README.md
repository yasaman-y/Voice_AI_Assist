# Voice AI Assist — Booking & Sales Platform

Modular Python project and Jupyter notebooks to learn and implement a **voice assistant** that answers calls/voice messages and integrates with a **CRM** (customers, reservations, orders).

**Target stack (learn in notebooks, wire in `src/`):** STT → LLM (tools) → TTS, plus telephony (Twilio/SIP) and CRM APIs.

## Quick start

```bash
cd ".../Voice AI assist"
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add API keys
jupyter lab notebooks/
```

## Repository layout

| Path | Purpose |
|------|---------|
| `notebooks/` | Step-by-step learning (STT, TTS, LLM, CRM, telephony, pipeline) |
| `src/voice_assist/` | Production-oriented modules (swap providers via config) |
| `docs/ROADMAP_3_WEEKS.md` | Milestones aligned with a 3-week delivery |
| `docs/ARCHITECTURE.md` | Data flow, interfaces, deployment notes |
| `tests/` | Unit tests for CRM tools and conversation logic |

## Suggested learning order

1. `01_stt_speech_to_text.ipynb` — capture audio, transcribe (OpenAI Whisper API or local faster-whisper)
2. `02_tts_text_to_speech.ipynb` — synthesize replies (OpenAI / ElevenLabs)
3. `03_llm_dialog_and_tools.ipynb` — booking intents, function calling, mock CRM
4. `04_voice_pipeline_local.ipynb` — chain STT → LLM → TTS without telephony
5. `05_crm_integration.ipynb` — REST client, idempotent create booking
6. `06_telephony_twilio.ipynb` — webhooks, Media Streams, or delegated providers (Vapi/LiveKit)
7. `07_openai_realtime_optional.ipynb` — full-duplex when you need lowest latency
8. `08_end_to_end_demo.ipynb` — run CLI demo + FastAPI webhook stub

## Run the full application agent

```bash
export PYTHONPATH=src
python -m voice_assist.cli.run_agent chat    # interactive text + TTS optional
python -m voice_assist.cli.run_agent serve   # default port 8765; auto-picks next free if busy
```

Open the URL printed in the terminal (usually **http://127.0.0.1:8765/**). Ports 8000/8010 may be taken by other apps on your machine.

**HTTP API**

| Endpoint | Purpose |
|----------|---------|
| `POST /v1/chat` | JSON text turn |
| `POST /v1/voice` | multipart audio file |
| `POST /v1/voice-message` | JSON `{ media_url, session_id }` |
| `POST /twilio/voice/inbound` | Twilio incoming call |
| `POST /twilio/voice/gather` | Twilio speech result |
| `GET /media/{session}/{key}.mp3` | TTS playback for `<Play>` |

Legacy demo: `python -m voice_assist.cli.demo_text_agent`

## AI providers (OpenAI + Groq + Gemini)

Set `LLM_PROVIDER`, `STT_PROVIDER`, and `TTS_PROVIDER` independently in `.env`.
Groq keys: [console.groq.com/keys](https://console.groq.com/keys). Gemini: Google AI Studio API key.
See `docs/PROVIDERS_COMPARISON.md`.

The voice page also lists Persian speech models separately from the chat model. Open weights (BuzzASR, Whisper fine-tunes, NeMo, Piper, MMS, ParsVoice, and the others in the research list) run locally when their libraries and files are installed. Cloud APIs (Deepgram Nova-3, AssemblyAI Universal, Speechmatics, Soniox, Azure, Google Chirp, Amazon Transcribe, ElevenLabs v3/v4, Sonex Pāṇini, plus the OpenAI transcribe/TTS models) run when the matching key in `.env.example` is set.

## Logs

On `serve`, logs are written under `logs/`:

- `logs/voice_assist.log` — general INFO+
- `logs/errors.log` — full errors: API response body, message, and complete traceback

## Environment variables

See `.env.example`. Never commit real secrets.

## License

Private / project use.