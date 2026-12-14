"""Token counts reported by chat and speech models."""

from dataclasses import dataclass


@dataclass
class TokenUsage:
    stt: int = 0
    correct: int = 0
    agent: int = 0

    @property
    def total(self) -> int:
        return self.stt + self.correct + self.agent

    def add(self, *, stt: int = 0, correct: int = 0, agent: int = 0) -> "TokenUsage":
        self.stt += max(0, int(stt or 0))
        self.correct += max(0, int(correct or 0))
        self.agent += max(0, int(agent or 0))
        return self

    def snapshot(self) -> "TokenUsage":
        return TokenUsage(self.stt, self.correct, self.agent)


def chat_total_tokens(response) -> int:
    """Read total tokens from an OpenAI-compatible chat or transcription response."""
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    return usage_total(usage)


def usage_total(usage) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        total = usage.get("total_tokens") or usage.get("total_token_count")
        if total:
            return int(total)
        prompt = int(
            usage.get("prompt_tokens")
            or usage.get("input_tokens")
            or usage.get("prompt_token_count")
            or 0
        )
        completion = int(
            usage.get("completion_tokens")
            or usage.get("output_tokens")
            or usage.get("candidates_token_count")
            or 0
        )
        return prompt + completion
    total = getattr(usage, "total_tokens", None) or getattr(usage, "total_token_count", None)
    if total:
        return int(total)
    prompt = int(
        getattr(usage, "prompt_tokens", 0)
        or getattr(usage, "input_tokens", 0)
        or getattr(usage, "prompt_token_count", 0)
        or 0
    )
    completion = int(
        getattr(usage, "completion_tokens", 0)
        or getattr(usage, "output_tokens", 0)
        or getattr(usage, "candidates_token_count", 0)
        or 0
    )
    return prompt + completion
