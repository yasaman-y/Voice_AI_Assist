# Architecture

## High-level flow

```mermaid
flowchart LR
  subgraph ingress [Ingress]
    Phone[Phone / SIP / Twilio]
    VM[Voice message async]
  end

  subgraph voice [Voice core]
    STT[STT]
    Agent[LLM + tools]
    TTS[TTS]
  end

  subgraph data [Data]
    CRM[(CRM / Booking API)]
    Mem[(Session memory)]
  end

  Phone --> STT
  VM --> STT
  STT --> Agent
  Agent --> TTS
  Agent <--> CRM
  Agent <--> Mem
  TTS --> Phone
```

## Two implementation modes

| Mode | When to use | Latency | Complexity |
|------|-------------|---------|------------|
| **Pipeline** | MVP, learning, CRM-heavy logic | Higher (serial STT→LLM→TTS) | Lower |
| **Realtime** | Natural interruption, barge-in | Lower | Higher (OpenAI Realtime, LiveKit, Vapi) |

Start with **pipeline** in notebooks 1–6; add Realtime in notebook 7 if the product requires full duplex.

## Module boundaries (`src/voice_assist/`)

- **`config`** — settings from environment (Pydantic)
- **`stt`** — `SpeechToTextProvider` protocol; OpenAI implementation
- **`tts`** — `TextToSpeechProvider` protocol
- **`llm`** — chat + tool orchestration (`BookingAgent`)
- **`crm`** — HTTP client + domain models (customer, reservation, order)
- **`agent`** — `VoicePipeline`: one turn or streaming hook points
- **`telephony`** — Twilio webhook handlers (stubs); no vendor logic in CRM
- **`api`** — FastAPI app mounting webhooks and health checks

## Conversation design for booking

Typical tool set for the LLM:

1. `lookup_customer` — phone or email
2. `list_availability` — service, date range
3. `create_reservation` — idempotent key to avoid duplicates on retry
4. `get_order_status` — order id
5. `handoff_to_human` — queue callback

Keep **business rules** in CRM/client code; the LLM only selects tools and speaks results.

## Security & compliance

- Validate webhook signatures (Twilio) on every request
- Redact PII in logs; store retention policy per CRM
- Use short-lived session ids; no card data in prompts

## Deployment sketch

- **Dev:** ngrok + FastAPI + pipeline CLI
- **Prod:** container behind HTTPS load balancer; separate worker for async voice messages; secrets in vault