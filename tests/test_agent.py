from types import SimpleNamespace

from app.agent import run_agent
from app.main import MODEL_CHEAP
from app.tools import TOOLS


def response_with_tool_call():
    tool_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(
            name="calculate",
            arguments='{"a": 17, "operation": "multiply", "b": 23}',
        ),
    )
    message = SimpleNamespace(content=None, tool_calls=[tool_call])
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=usage,
    )


def response_with_final_answer():
    message = SimpleNamespace(content="17 multiplied by 23 is 391.", tool_calls=None)
    usage = SimpleNamespace(prompt_tokens=15, completion_tokens=8)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=usage,
    )


def test_agent_executes_calculator_then_returns_final_answer():
    responses = [response_with_tool_call(), response_with_final_answer()]
    calls = []

    def fake_gateway_call(model, messages=None, tools=None):
        calls.append((model, messages, tools))
        return responses.pop(0), model, False, 1

    result = run_agent(
        prompt="Use the calculator to multiply 17 by 23.",
        primary_model=MODEL_CHEAP,
        route_reason="short general request",
        call_with_fallback=fake_gateway_call,
        calculate_cost=lambda model, input_tokens, output_tokens: 0.00001,
    )

    assert result["answer"] == "17 multiplied by 23 is 391."
    assert result["tools_used"] == ["calculate"]
    assert result["tool_steps"] == 1
    assert result["input_tokens"] == 25
    assert result["output_tokens"] == 13
    assert result["attempts"] == 2
    assert result["success"] is True
    assert len(calls) == 2
    assert calls[0][2] == TOOLS
    assert calls[1][1][-1]["content"] == "391"
