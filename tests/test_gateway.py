from types import SimpleNamespace

import httpx
import pytest
from groq import APIConnectionError, AuthenticationError, InternalServerError, RateLimitError

from app import main


def connection_error():
    request = httpx.Request("POST", "https://example.invalid")
    return APIConnectionError(request=request)


def fake_response(text="test answer"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


class FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.models_called = []

    def create(self, model, messages):
        self.models_called.append(model)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeClient:
    def __init__(self, outcomes):
        self.completions = FakeCompletions(outcomes)
        self.chat = SimpleNamespace(completions=self.completions)


def test_short_and_code_requests_choose_expected_models():
    assert main.choose_model("Hello!")[0] == main.MODEL_CHEAP
    assert main.choose_model("```python\nprint(1)\n```")[0] == main.MODEL_STRONG


def test_retry_succeeds_after_temporary_connection_error(monkeypatch):
    fake_client = FakeClient([connection_error(), fake_response()])
    monkeypatch.setattr(main, "client", fake_client)
    monkeypatch.setattr(main.time, "sleep", lambda seconds: None)

    response, attempts = main.call_model_with_retry(main.MODEL_CHEAP, "Hello!")

    assert response.choices[0].message.content == "test answer"
    assert attempts == 2
    assert fake_client.completions.models_called == [main.MODEL_CHEAP] * 2


def test_fallback_uses_other_model_after_primary_retries_fail(monkeypatch):
    fake_client = FakeClient(
        [connection_error(), connection_error(), fake_response("fallback answer")]
    )
    monkeypatch.setattr(main, "client", fake_client)
    monkeypatch.setattr(main.time, "sleep", lambda seconds: None)

    response, model, fallback_used, attempts = main.call_with_fallback(
        main.MODEL_CHEAP, "Hello!"
    )

    assert response.choices[0].message.content == "fallback answer"
    assert model == main.MODEL_STRONG
    assert fallback_used is True
    assert attempts == 3
    assert fake_client.completions.models_called == [
        main.MODEL_CHEAP,
        main.MODEL_CHEAP,
        main.MODEL_STRONG,
    ]


def test_retryable_status_codes_and_authentication_error():
    request = httpx.Request("POST", "https://example.invalid")
    rate_limit = RateLimitError(
        "rate limited",
        response=httpx.Response(429, request=request),
        body={},
    )
    server_error = InternalServerError(
        "server error",
        response=httpx.Response(503, request=request),
        body={},
    )
    auth_error = AuthenticationError(
        "bad key",
        response=httpx.Response(401, request=request),
        body={},
    )

    assert main.is_retryable(rate_limit) is True
    assert main.is_retryable(server_error) is True
    assert main.is_retryable(auth_error) is False
