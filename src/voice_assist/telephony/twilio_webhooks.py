import hashlib
import hmac
from base64 import b64encode
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from voice_assist.agent.voice_assistant import VoiceAssistant
from voice_assist.api.deps import get_assistant
from voice_assist.config.settings import get_settings

router = APIRouter(prefix="/twilio", tags=["twilio"])


def _validate_twilio_signature(request: Request, form: dict[str, str]) -> None:
    settings = get_settings()
    token = settings.twilio_auth_token
    if not token:
        return

    signature = request.headers.get("X-Twilio-Signature", "")
    url = str(request.url)
    sorted_items = sorted(form.items())
    data = url + urlencode(sorted_items, doseq=True)
    digest = hmac.new(token.encode(), data.encode(), hashlib.sha1).digest()
    expected = b64encode(digest).decode()
    if not hmac.compare_digest(expected, signature):
        raise HTTPException(status_code=403, detail="invalid Twilio signature")


async def _parse_form(request: Request) -> dict[str, str]:
    raw = await request.form()
    return {k: str(v) for k, v in raw.items()}


@router.post("/voice/inbound")
async def inbound_voice(
    request: Request,
    assistant: VoiceAssistant = Depends(get_assistant),
) -> Response:
    form = await _parse_form(request)
    _validate_twilio_signature(request, form)
    call_sid = form.get("CallSid", "unknown-call")
    from_number = form.get("From")
    twiml = await assistant.twiml_inbound(call_sid, from_number)
    return Response(content=twiml, media_type="application/xml")


@router.post("/voice/gather")
async def voice_gather(
    request: Request,
    assistant: VoiceAssistant = Depends(get_assistant),
) -> Response:
    form = await _parse_form(request)
    _validate_twilio_signature(request, form)
    call_sid = form.get("CallSid", "unknown-call")
    from_number = form.get("From")
    speech = form.get("SpeechResult") or form.get("UnstableSpeechResult")
    twiml = await assistant.twiml_after_speech(call_sid, from_number, speech)
    return Response(content=twiml, media_type="application/xml")


@router.post("/messaging/inbound")
async def inbound_voice_message(
    request: Request,
    assistant: VoiceAssistant = Depends(get_assistant),
) -> Response:
    """WhatsApp/SMS voice note: NumMedia + MediaUrl0 from Twilio."""
    form = await _parse_form(request)
    _validate_twilio_signature(request, form)
    from_number = form.get("From")
    sid = form.get("MessageSid") or form.get("SmsSid") or "msg-unknown"
    media_url = form.get("MediaUrl0")
    if media_url:
        await assistant.handle_voice_message_url(
            media_url,
            session_id=sid,
            caller_phone=from_number,
        )
    twiml = '<?xml version="1.0" encoding="UTF-8"?><Response></Response>'
    return Response(content=twiml, media_type="application/xml")