# راهنمای یادگیری گام‌به‌گام (فارسی)

این پروژه برای **یادگیری + تحویل ۳ هفته‌ای** طراحی شده است.

## مفاهیم کلیدی

| اصطلاح | معنی در این پروژه |
|--------|-------------------|
| STT | تبدیل گفتار مشتری به متن |
| LLM | تصمیم‌گیری، جواب طبیعی، فراخوانی ابزار CRM |
| TTS | تبدیل جواب متنی به صدا |
| SIP / Twilio | ورود تماس تلفنی به سرور شما |
| Pipeline | STT → LLM → TTS (ساده‌تر برای MVP) |
| Realtime | مدل تمام‌دوطرفه با تأخیر کم (هفته ۳، در صورت نیاز) |

## مسیر پیشنهادی

1. نوت‌بوک **01** و **02**: صدا را بشنوی و بساز؛ کیفیت فارسی را زود تست کن.
2. نوت‌بوک **03**: بدون تلفن، منطق رزرو + ابزارهای CRM را با `MockCrmClient` تثبیت کن.
3. نوت‌بوک **04**: یک دور کامل صوتی (فایل WAV) یا متنی.
4. فایل `crm/http_client.py` را با API واقعی پلتفرم بوکینگ هم‌خوان کن؛ نوت‌بوک **05**.
5. نوت‌بوک **06**: Twilio + `uvicorn` + ngrok.
6. اگر مشتری «قطع کردن صحبت» خواست → نوت‌بوک **07**.

## دمو سریع (فقط متن)

```bash
cd "/home/yasaman/Documents/project/Voice AI assist"
source .venv/bin/activate
cp .env.example .env   # OPENAI_API_KEY را بگذار
export PYTHONPATH=src
python -m voice_assist.cli.demo_text_agent
```

## چک‌لیست تحویل پروژه استخدام

- [ ] پاسخ به تماس یا پیام صوتی با سناریوی رزرو/استعلام سفارش
- [ ] خواندن مشتری از CRM و ثبت رزرو با کلید idempotency
- [ ] خطا و انتقال به اپراتور (`handoff_to_human`)
- [ ] مستندات راه‌اندازی webhook و کلیدها

## منابع برای مطالعه بیشتر

- Twilio Voice + Media Streams
- OpenAI:function calling و Realtime API
- ElevenLabs برای صدای برند
- LiveKit Agents / Vapi برای سرعت تحویل telephony

جزئیات مقایسه در `docs/PROVIDERS_COMPARISON.md`.