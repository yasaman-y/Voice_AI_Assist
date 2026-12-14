import pytest

from voice_assist.agent.factory import ApplicationFactory
from voice_assist.config.settings import Settings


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