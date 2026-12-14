from types import SimpleNamespace

from voice_assist.llm.token_usage import TokenUsage, chat_total_tokens, usage_total


def test_usage_total_reads_chat_and_gemini_shapes():
    assert usage_total(SimpleNamespace(total_tokens=42)) == 42
    assert usage_total({"prompt_token_count": 8, "candidates_token_count": 3}) == 11
    assert usage_total(None) == 0


def test_chat_total_tokens_reads_the_response_usage():
    response = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4, total_tokens=14))
    assert chat_total_tokens(response) == 14


def test_token_usage_adds_each_stage_into_the_session_total():
    usage = TokenUsage()
    usage.add(stt=12, correct=30)
    usage.add(agent=80)
    assert usage.snapshot().total == 122
    usage.add(agent=10)
    assert (usage.stt, usage.correct, usage.agent, usage.total) == (12, 30, 90, 132)
