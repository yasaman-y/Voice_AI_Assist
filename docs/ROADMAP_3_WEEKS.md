# 3-week roadmap (project delivery)

Aligned with: voice answering + CRM read/write for booking & sales.

## Week 1 — Core voice loop + CRM mock

| Day | Deliverable | Notebooks / code |
|-----|-------------|------------------|
| 1–2 | STT + TTS working on sample audio | `01`, `02` |
| 3 | LLM dialog with Persian/English prompts + tool schemas | `03` |
| 4 | `MockCrmClient` + `BookingAgent` unit tests | `05`, `tests/` |
| 5 | Local pipeline demo (text or WAV) | `04`, `cli/demo_text_agent` |

**Exit criteria:** One scripted call flow: greet → ask intent → create reservation in mock CRM.

## Week 2 — Real CRM + telephony spike

| Day | Deliverable |
|-----|-------------|
| 1–2 | Replace mock with real CRM REST (auth, errors, retries) |
| 3 | Idempotent booking + customer upsert |
| 4 | Twilio: inbound webhook answers with `<Gather>` or Media Stream prototype |
| 5 | Record latency metrics; tune prompt + max tokens |

**Exit criteria:** Inbound test call completes a booking against staging CRM.

## Week 3 — Hardening + async voice messages

| Day | Deliverable |
|-----|-------------|
| 1 | Error handling, fallbacks (“متوجه نشدم”, handoff) |
| 2 | Voice message pipeline (download media → STT → reply TTS → upload) |
| 3 | Logging, monitoring, basic dashboard fields |
| 4 | Optional: OpenAI Realtime or Vapi for duplex |
| 5 | Documentation, handover, deployment checklist |

**Exit criteria:** Staging demo for stakeholder + runbook for API keys and webhooks.

## Risk buffer

- CRM API docs incomplete → keep adapter interface; fake server in `tests/fixtures`
- Persian STT quality → allow user to repeat; confirm numeric dates aloud
- Telephony blocked → ship Week 1–2 as “voice message + click-to-call” MVP