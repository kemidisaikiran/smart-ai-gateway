"""Tool-calling agent used by the gateway's evaluation endpoint."""

import json

from app.tools import TOOLS, execute_tool

MAX_TOOL_STEPS = 3
SYSTEM_PROMPT = (
    "You are a careful assistant. Use the calculator for arithmetic and the lookup "
    "tool for facts in its small reference table. Do not invent lookup results. "
    "After using a tool, answer the user clearly and briefly."
)


def run_agent(prompt, primary_model, route_reason, call_with_fallback, calculate_cost):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    tools_used = []
    total_input_tokens = 0
    total_output_tokens = 0
    total_cost_usd = 0.0
    total_attempts = 0
    fallback_used = False
    model_used = primary_model

    # Up to three tool executions, plus one final model turn to answer.
    for turn in range(MAX_TOOL_STEPS + 1):
        response, model_used, used_fallback, attempts = call_with_fallback(
            primary_model,
            messages=messages,
            tools=TOOLS,
        )
        total_attempts += attempts
        fallback_used = fallback_used or used_fallback

        usage = response.usage
        input_tokens = usage.prompt_tokens if usage else 0
        output_tokens = usage.completion_tokens if usage else 0
        total_input_tokens += input_tokens
        total_output_tokens += output_tokens
        total_cost_usd += calculate_cost(model_used, input_tokens, output_tokens)

        assistant_message = response.choices[0].message
        tool_calls = assistant_message.tool_calls or []

        if not tool_calls:
            return {
                "answer": assistant_message.content or "",
                "model": model_used,
                "route_reason": route_reason + ("; fallback model used" if fallback_used else ""),
                "tools_used": tools_used,
                "tool_steps": len(tools_used),
                "fallback_used": fallback_used,
                "attempts": total_attempts,
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "cost_usd": round(total_cost_usd, 10),
                "success": True,
            }

        if turn == MAX_TOOL_STEPS or len(tools_used) + len(tool_calls) > MAX_TOOL_STEPS:
            return {
                "answer": "The agent reached its tool-call limit before producing a final answer.",
                "model": model_used,
                "route_reason": route_reason + ("; fallback model used" if fallback_used else ""),
                "tools_used": tools_used,
                "tool_steps": len(tools_used),
                "fallback_used": fallback_used,
                "attempts": total_attempts,
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "cost_usd": round(total_cost_usd, 10),
                "success": False,
            }

        # Send the model's requested tool calls back as part of the conversation.
        messages.append(
            {
                "role": "assistant",
                "content": assistant_message.content,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in tool_calls
                ],
            }
        )

        for tool_call in tool_calls:
            name = tool_call.function.name
            try:
                arguments = json.loads(tool_call.function.arguments)
                result = execute_tool(name, arguments)
            except (json.JSONDecodeError, TypeError, ValueError) as error:
                result = f"Tool error: {error}"

            tools_used.append(name)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": name,
                    "content": result,
                }
            )

    raise RuntimeError("Agent loop ended unexpectedly")
