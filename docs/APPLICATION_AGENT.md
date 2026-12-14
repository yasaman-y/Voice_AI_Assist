# Application agent (`VoiceAssistant`)

The runtime entry point is **`VoiceAssistant`**, built via **`ApplicationFactory`**. It wires every layer the job posting expects:

```
Ingress (API / Twilio / voice URL)
    → SessionManager (per call / chat id)
    → BookingAgent (LLM + CRM tools)
    → STT / TTS when audio is involved
    → CRM (mock or HTTP)
```

## Create the agent in code

```python
from voice_assist import ApplicationFactory

factory = ApplicationFactory()
assistant = factory.build_voice_assistant()

reply = await assistant.handle_text(
    "می‌خوام برای فردا رزرو بگیرم",
    session_id="user-42",
    caller_phone="+989121234567",
)
print(reply.assistant_text)
```

## Configuration

| Variable | Meaning |
|----------|---------|
| `CRM_MODE` | `mock` (default) or `http` |
| `PUBLIC_BASE_URL` | Public URL for Twilio `<Gather>` and `<Play>` |
| `USE_OPENAI_TTS_ON_CALLS` | `true` = Twilio `<Play>` OpenAI MP3; `false` = Twilio `<Say>` |

## Twilio wiring

1. `python -m voice_assist.cli.run_agent serve`
2. Expose with ngrok → set `PUBLIC_BASE_URL`
3. Twilio number Voice URL: `{PUBLIC_BASE_URL}/twilio/voice/inbound`
4. Set `TWILIO_AUTH_TOKEN` to validate signatures

## Extend

- Add CRM tools in `llm/tools.py` + `BookingAgent.run_tool`
- Map real REST paths in `crm/http_client.py`
- Replace `Gather` with Media Streams when you need duplex (notebook 07)