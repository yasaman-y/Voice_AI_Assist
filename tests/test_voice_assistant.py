import pytest

from voice_assist.agent.factory import ApplicationFactory
from voice_assist.agent.pipeline import compose_user_message
from voice_assist.config.settings import Settings


def test_compose_user_message_mixes_text_and_speech():
    mixed = compose_user_message("فردا ساعت پنج", "نام من علی است")
    assert mixed == "نام من علی است\n\nمتن گفتار: فردا ساعت پنج"
    assert compose_user_message("فقط صدا", "  ") == "فقط صدا"
    assert compose_user_message("", "فقط متن") == "فقط متن"


def test_compose_user_message_requires_some_content():
    with pytest.raises(ValueError):
        compose_user_message("  ", None)


@pytest.mark.asyncio
async def test_twiml_inbound_contains_gather():
    settings = Settings(openai_api_key="", crm_mode="mock", public_base_url="http://test")
    assistant = ApplicationFactory(settings).build_voice_assistant()
    twiml = await assistant.twiml_inbound("CA123", "+989120000000")
    assert "<Gather" in twiml
    assert "voice/gather" in twiml


@pytest.mark.asyncio
async def test_twiml_retry_when_no_speech():
    settings = Settings(openai_api_key="", crm_mode="mock", public_base_url="http://test")
    assistant = ApplicationFactory(settings).build_voice_assistant()
    twiml = await assistant.twiml_after_speech("CA123", "+989120000000", None)
    assert "متوجه نشدم" in twiml