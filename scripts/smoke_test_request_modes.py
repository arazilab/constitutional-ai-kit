"""Smoke-test LiteLLM request routing without making network calls."""

from __future__ import annotations

from types import SimpleNamespace

from constitutional_ai import client
from constitutional_ai.client import LiteLLMAPIError, chat_completion
from constitutional_ai.config import ModelSettings, ProviderCredentials


def _chat_response() -> dict:
    return {
        "choices": [{"message": {"content": "chat ok"}}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
    }


def _responses_response() -> dict:
    return {
        "output_text": "responses ok",
        "usage": {"input_tokens": 4, "output_tokens": 5},
    }


def main() -> None:
    """Run request-routing assertions."""
    captured_chat: dict = {}
    captured_responses: dict = {}
    original_completion = client.completion
    original_responses = getattr(client.litellm, "responses", None)

    def fake_completion(**kwargs):
        captured_chat.update(kwargs)
        return _chat_response()

    def fake_responses(**kwargs):
        captured_responses.update(kwargs)
        return SimpleNamespace(model_dump=lambda: _responses_response())

    try:
        client.completion = fake_completion
        client.litellm.responses = fake_responses

        chat_result = chat_completion(
            endpoint=ModelSettings(provider="openai", model="gpt-4o-mini"),
            credentials=ProviderCredentials(),
            messages=[{"role": "user", "content": "hello"}],
            temperature=0.4,
            max_tokens=12,
            timeout_ms=1000,
        )
        assert chat_result.content == "chat ok"
        assert captured_chat["model"] == "openai/gpt-4o-mini"
        assert captured_chat["messages"] == [{"role": "user", "content": "hello"}]
        assert captured_chat["temperature"] == 0.4
        assert captured_chat["max_tokens"] == 12
        assert "max_output_tokens" not in captured_chat

        responses_result = chat_completion(
            endpoint=ModelSettings(
                provider="openai",
                model="gpt-5.5",
                api_mode="responses",
                reasoning_effort="low",
                verbosity="low",
            ),
            credentials=ProviderCredentials(),
            messages=[{"role": "user", "content": "hello"}],
            temperature=0.4,
            max_tokens=13,
            timeout_ms=1000,
        )
        assert responses_result.content == "responses ok"
        assert responses_result.usage.prompt_tokens == 4
        assert responses_result.usage.completion_tokens == 5
        assert responses_result.usage.total_tokens == 9
        assert captured_responses["model"] == "openai/gpt-5.5"
        assert captured_responses["input"] == [{"role": "user", "content": "hello"}]
        assert captured_responses["max_output_tokens"] == 13
        assert captured_responses["reasoning"] == {"effort": "low"}
        assert captured_responses["text"] == {"verbosity": "low"}
        assert "max_tokens" not in captured_responses
        assert "temperature" not in captured_responses

        captured_responses.clear()
        chatty_responses_result = chat_completion(
            endpoint=ModelSettings(
                provider="openai",
                model="gpt-4.1",
                api_mode="responses",
                supports_temperature=True,
            ),
            credentials=ProviderCredentials(),
            messages=[{"role": "user", "content": "hello"}],
            temperature=0.2,
            max_tokens=14,
            timeout_ms=1000,
        )
        assert chatty_responses_result.content == "responses ok"
        assert captured_responses["model"] == "openai/gpt-4.1"
        assert captured_responses["temperature"] == 0.2

        captured_responses.clear()
        no_temp_result = chat_completion(
            endpoint=ModelSettings(
                provider="openai",
                model="custom-responses-model",
                api_mode="responses",
                supports_temperature=False,
            ),
            credentials=ProviderCredentials(),
            messages=[{"role": "user", "content": "hello"}],
            temperature=0.7,
            max_tokens=15,
            timeout_ms=1000,
        )
        assert no_temp_result.content == "responses ok"
        assert captured_responses["model"] == "openai/custom-responses-model"
        assert "temperature" not in captured_responses

        def failing_responses(**kwargs):
            raise RuntimeError("Unsupported parameter: reasoning")

        client.litellm.responses = failing_responses
        try:
            chat_completion(
                endpoint=ModelSettings(
                    provider="openai",
                    model="gpt-5.5",
                    api_mode="responses",
                    reasoning_effort="low",
                ),
                credentials=ProviderCredentials(),
                messages=[{"role": "user", "content": "hello"}],
                temperature=0.4,
                max_tokens=13,
                timeout_ms=1000,
            )
        except LiteLLMAPIError as exc:
            message = str(exc)
            assert "openai/gpt-5.5" in message
            assert "api_mode 'responses'" in message
            assert "reasoning_effort" in message
        else:
            raise AssertionError("Expected LiteLLMAPIError for unsupported Responses parameter")
    finally:
        client.completion = original_completion
        if original_responses is None:
            delattr(client.litellm, "responses")
        else:
            client.litellm.responses = original_responses

    print("Request mode smoke test passed.")


if __name__ == "__main__":
    main()
