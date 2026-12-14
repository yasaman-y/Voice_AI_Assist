## چه چیزی ساخته شد

در پوشه پروژه یک **اسکلت ماژولار** و **۸ نوت‌بوک Jupyter** برای یادگیری مرحله‌به‌مرحله آماده است — منطبق با همان آگهی (Voice AI + CRM + تلفن، حدود ۳ هفته).

### ساختار ماژول‌ها (`src/voice_assist/`)

| ماژول | نقش |
|--------|-----|
| `stt/` | تبدیل گفتار به متن (OpenAI Whisper) |
| `tts/` | تبدیل متن به گفتار |
| `llm/` | عامل رزرو فارسی + **function calling** به CRM |
| `crm/` | `MockCrmClient` برای یادگیری + `HttpCrmClient` برای API واقعی |
| `agent/pipeline.py` | زنجیره **STT → LLM → TTS** |
| `telephony/` | webhook اولیه Twilio |
| `api/app.py` | FastAPI + health |
| `cli/demo_text_agent.py` | دمو متنی بدون تلفن |

### نوت‌بوک‌ها (`notebooks/`)

از `01_stt` تا `08_end_to_end` — ترتیب پیشنهادی در `README.md` و راهنمای فارسی `docs/LEARNING_FA.md`.

### برنامه ۳ هفته

`docs/ROADMAP_3_WEEKS.md` — هفته ۱ پایپ‌لاین + mock CRM، هفته ۲ CRM واقعی + Twilio، هفته ۳ سخت‌سازی + Realtime در صورت نیاز.

### مقایسه ابزارها

`docs/PROVIDERS_COMPARISON.md` (LiveKit، Vapi، Realtime، ElevenLabs، …)

---

## شروع سریع

```bash
cd "/home/yasaman/Documents/project/Voice AI assist"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt    # اولین بار ممکن است چند دقیقه طول بکشد (JupyterLab)
cp .env.example .env               # OPENAI_API_KEY را بگذارید
jupyter lab notebooks/
```

**دمو متنی (بعد از نوت‌بوک ۳):**

```bash
export PYTHONPATH=src
python -m voice_assist.cli.demo_text_agent
```

**سرور webhook (نوت‌بوک ۶):**

```bash
export PYTHONPATH=src
uvicorn voice_assist.api.app:app --reload --port 8000
```

---

## مسیر پیشنهادی برای «یاد بگیرم + پیاده کنم»

1. **هفته ۱:** نوت‌بوک‌های ۱→۴ + تست فارسی روی STT/TTS  
2. **هفته ۲:** `HttpCrmClient` را با endpointهای CRM واقعی پلتفرم بوکینگ هم‌خوان کنید (نوت‌بوک ۵)  
3. **هفته ۳:** Twilio + در صورت نیاز نوت‌بوک ۷ (Realtime / Vapi)

---

## قدم بعدی از طرف شما

اگر بگویید **CRM دقیقاً چیست** (API خودتان، Salesforce، یک پنل ایرانی، …) و **فارسی/انگلیسی**، می‌توانم:

- endpointهای واقعی را در `http_client.py` مپ کنم،  
- سناریوهای تماس (رزرو تور، بلیط، پیگیری سفارش) را در prompt و tools اضافه کنم،  
- یا یک نوت‌بوک جدا برای **Twilio Media Streams** / **Vapi** بنویسم.

نصب `pip` ممکن است هنوز در پس‌زمینه در حال اجرا باشد؛ بعد از اتمام، `pytest tests` را برای تست idempotency رزرو اجرا کنید.


----------------------------------------------------------------------------------------------
## عامل کامل اپلیکیشن

کلاس اصلی **`VoiceAssistant`** است؛ با **`ApplicationFactory`** همه لایه‌ها به هم وصل می‌شوند:

| لایه | فایل |
|------|------|
| STT / TTS / LLM + ابزار CRM | همان ماژول‌های قبلی |
| **سشن** (هر تماس/چت) | `agent/session.py` |
| **عامل یکپارچه** | `agent/voice_assistant.py` |
| **ساخت و تزریق وابستگی** | `agent/factory.py` |
| **API** | `POST /v1/chat`, `/v1/voice`, `/v1/voice-message` |
| **Twilio** | تماس ورودی، `Gather` گفتار، پیام صوتی |
| **پخش TTS روی تماس** | `GET /media/{session}/{key}.mp3` |

### اجرا

```bash
export PYTHONPATH=src
python -m voice_assist.cli.run_agent chat    # چت متنی + TTS
python -m voice_assist.cli.run_agent serve   # سرور کامل روی :8000
```

در `.env`: `OPENAI_API_KEY`، `CRM_MODE=mock|http`، برای تلفن `PUBLIC_BASE_URL` و در صورت نیاز `TWILIO_AUTH_TOKEN`.

### مستندات

- `docs/APPLICATION_AGENT.md` — معماری عامل، Twilio، و نمونه کد  
- `README.md` — جدول endpointها  

**۳ تست** پاس می‌شوند. اگر CRM واقعی دارید، endpointها را در `crm/http_client.py` مپ کنید و `CRM_MODE=http` بگذارید.