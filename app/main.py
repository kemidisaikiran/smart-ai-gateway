import os
import sqlite3
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from groq import APIConnectionError, APIStatusError, Groq
from pydantic import BaseModel
from typing import Literal
from app.agent import run_agent

load_dotenv()

app = FastAPI(title="Smart AI Gateway")
DATABASE = "gateway_reliability.db"
CACHE = {}

MODEL_CHEAP = "openai/gpt-oss-20b"
MODEL_STRONG = "openai/gpt-oss-120b"

# USD per one million tokens, from Groq's published model pricing.
# Check the provider's current pricing before relying on these values.
PRICE_PER_MILLION = {
    MODEL_CHEAP: {"input": 0.17, "output": 0.36},
    MODEL_STRONG: {"input": 0.33, "output": 0.71},
}

api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key, max_retries=0, timeout=20.0) if api_key else None


class ChatRequest(BaseModel):
    message: str


class AgentRequest(BaseModel):
    prompt: str
    policy: Literal["router", "always_cheap", "always_strong"] = "router"


def create_database():
    with sqlite3.connect(DATABASE) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS request_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                message TEXT,
                model TEXT,
                route_reason TEXT,
                cache_hit INTEGER,
                fallback_used INTEGER,
                attempts INTEGER,
                error_type TEXT,
                input_tokens INTEGER,
                output_tokens INTEGER,
                latency_ms REAL,
                cost_usd REAL,
                success INTEGER
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS agent_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                prompt TEXT,
                model TEXT,
                route_reason TEXT,
                tools_used TEXT,
                tool_steps INTEGER,
                fallback_used INTEGER,
                attempts INTEGER,
                input_tokens INTEGER,
                output_tokens INTEGER,
                latency_ms REAL,
                cost_usd REAL,
                success INTEGER,
                error_type TEXT
            )
        """)


def choose_model(message: str):
    """Choose a model using simple, explainable rules."""
    lower_message = message.lower()
    word_count = len(message.split())
    looks_like_code = any(
        marker in lower_message
        for marker in ["```", "def ", "class ", "function ", "import "]
    )

    if word_count > 20 or looks_like_code:
        return MODEL_STRONG, "long or code-related request"

    return MODEL_CHEAP, "short general request"


def choose_agent_model(prompt: str, policy: str):
    if policy == "always_cheap":
        return MODEL_CHEAP, "evaluation policy: always cheap"
    if policy == "always_strong":
        return MODEL_STRONG, "evaluation policy: always strong"
    return choose_model(prompt)


def calculate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    prices = PRICE_PER_MILLION[model]
    cost = (
        input_tokens * prices["input"] + output_tokens * prices["output"]
    ) / 1_000_000
    return round(cost, 10)


class ProviderFailure(Exception):
    def __init__(self, cause: Exception, attempts: int, retryable: bool):
        super().__init__(str(cause))
        self.cause = cause
        self.attempts = attempts
        self.retryable = retryable


def is_retryable(error: Exception) -> bool:
    if isinstance(error, APIConnectionError):
        return True
    if isinstance(error, APIStatusError):
        return error.status_code == 429 or error.status_code >= 500
    return False


def call_model_with_retry(
    model: str,
    message: str | None = None,
    messages: list | None = None,
    tools: list | None = None,
):
    """Make at most two attempts for temporary provider errors."""
    if messages is None:
        messages = [{"role": "user", "content": message or ""}]

    request_options = {"model": model, "messages": messages}
    if tools is not None:
        request_options["tools"] = tools
        request_options["tool_choice"] = "auto"

    for attempt in range(2):
        try:
            response = client.chat.completions.create(**request_options)
            return response, attempt + 1
        except Exception as error:
            retryable = is_retryable(error)
            if not retryable or attempt == 1:
                raise ProviderFailure(error, attempt + 1, retryable) from error
            time.sleep(0.5 * (2 ** attempt))


def call_with_fallback(
    primary_model: str,
    message: str | None = None,
    messages: list | None = None,
    tools: list | None = None,
):
    """Retry the selected model, then try the other model if needed."""
    try:
        response, attempts = call_model_with_retry(
            primary_model, message, messages, tools
        )
        return response, primary_model, False, attempts
    except ProviderFailure as primary_error:
        if not primary_error.retryable:
            raise

        fallback_model = (
            MODEL_STRONG if primary_model == MODEL_CHEAP else MODEL_CHEAP
        )
        try:
            response, fallback_attempts = call_model_with_retry(
                fallback_model, message, messages, tools
            )
        except ProviderFailure as fallback_error:
            raise ProviderFailure(
                fallback_error.cause,
                primary_error.attempts + fallback_error.attempts,
                fallback_error.retryable,
            ) from fallback_error

        return (
            response,
            fallback_model,
            True,
            primary_error.attempts + fallback_attempts,
        )


def save_log(
    message: str,
    model: str,
    route_reason: str,
    cache_hit: bool,
    fallback_used: bool,
    attempts: int,
    error_type: str | None,
    input_tokens: int,
    output_tokens: int,
    latency_ms: float,
    cost_usd: float,
    success: bool,
):
    with sqlite3.connect(DATABASE) as connection:
        connection.execute(
            """
            INSERT INTO request_logs (
                message, model, route_reason, cache_hit, fallback_used,
                attempts, error_type, input_tokens,
                output_tokens, latency_ms, cost_usd, success
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                message,
                model,
                route_reason,
                int(cache_hit),
                int(fallback_used),
                attempts,
                error_type,
                input_tokens,
                output_tokens,
                latency_ms,
                cost_usd,
                int(success),
            ),
        )


create_database()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/chat")
def chat(request: ChatRequest):
    start_time = time.perf_counter()
    cache_hit = request.message in CACHE

    if cache_hit:
        cached_result = CACHE[request.message]
        answer = cached_result["answer"]
        model = cached_result["model"]
        route_reason = cached_result["route_reason"]
        input_tokens = 0
        output_tokens = 0
        cost_usd = 0.0
        fallback_used = False
        attempts = 0
        error_type = None
    else:
        if client is None:
            raise HTTPException(
                status_code=503,
                detail="GROQ_API_KEY is missing. Add it to the local .env file and restart the server.",
            )

        model, route_reason = choose_model(request.message)

        try:
            provider_response, model, fallback_used, attempts = call_with_fallback(
                model, request.message
            )
            if fallback_used:
                route_reason += "; used fallback model"
        except ProviderFailure as error:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            save_log(
                request.message,
                model,
                route_reason,
                False,
                False,
                error.attempts,
                type(error.cause).__name__,
                0,
                0,
                latency_ms,
                0.0,
                False,
            )
            raise HTTPException(
                status_code=502,
                detail=f"Provider request failed after {error.attempts} attempt(s) ({type(error.cause).__name__}). Check the API key, model access, and server terminal.",
            ) from error

        answer = provider_response.choices[0].message.content or ""
        usage = provider_response.usage
        input_tokens = usage.prompt_tokens if usage else 0
        output_tokens = usage.completion_tokens if usage else 0
        cost_usd = calculate_cost(model, input_tokens, output_tokens)
        error_type = None

        CACHE[request.message] = {
            "answer": answer,
            "model": model,
            "route_reason": route_reason,
        }

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    save_log(
        request.message,
        model,
        route_reason,
        cache_hit,
        fallback_used,
        attempts,
        error_type,
        input_tokens,
        output_tokens,
        latency_ms,
        cost_usd,
        True,
    )

    return {
        "answer": answer,
        "model": model,
        "route_reason": route_reason,
        "cache_hit": cache_hit,
        "fallback_used": fallback_used,
        "attempts": attempts,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_ms": latency_ms,
        "cost_usd": cost_usd,
    }


@app.post("/v1/agent")
def agent(request: AgentRequest):
    if client is None:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is missing. Add it to the local .env file and restart the server.",
        )

    primary_model, route_reason = choose_agent_model(request.prompt, request.policy)
    start_time = time.perf_counter()

    try:
        result = run_agent(
            prompt=request.prompt,
            primary_model=primary_model,
            route_reason=route_reason,
            call_with_fallback=call_with_fallback,
            calculate_cost=calculate_cost,
        )
    except ProviderFailure as error:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        with sqlite3.connect(DATABASE) as connection:
            connection.execute(
                """
                INSERT INTO agent_runs (
                    prompt, model, route_reason, tools_used, tool_steps,
                    fallback_used, attempts, input_tokens, output_tokens,
                    latency_ms, cost_usd, success, error_type
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request.prompt,
                    primary_model,
                    route_reason,
                    "",
                    0,
                    0,
                    error.attempts,
                    0,
                    0,
                    latency_ms,
                    0.0,
                    0,
                    type(error.cause).__name__,
                ),
            )
        raise HTTPException(
            status_code=502,
            detail=f"Agent provider request failed after {error.attempts} attempt(s) ({type(error.cause).__name__}).",
        ) from error

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    with sqlite3.connect(DATABASE) as connection:
        connection.execute(
            """
            INSERT INTO agent_runs (
                prompt, model, route_reason, tools_used, tool_steps,
                fallback_used, attempts, input_tokens, output_tokens,
                latency_ms, cost_usd, success, error_type
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request.prompt,
                result["model"],
                result["route_reason"],
                ", ".join(result["tools_used"]),
                result["tool_steps"],
                int(result["fallback_used"]),
                result["attempts"],
                result["input_tokens"],
                result["output_tokens"],
                latency_ms,
                result["cost_usd"],
                int(result["success"]),
                None,
            ),
        )

    result["latency_ms"] = latency_ms
    result["policy"] = request.policy
    return result


@app.get("/v1/logs")
def get_logs():
    with sqlite3.connect(DATABASE) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT * FROM request_logs ORDER BY id DESC LIMIT 20"
        ).fetchall()

    return [dict(row) for row in rows]


@app.get("/v1/agent/logs")
def get_agent_logs():
    with sqlite3.connect(DATABASE) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT * FROM agent_runs ORDER BY id DESC LIMIT 20"
        ).fetchall()

    return [dict(row) for row in rows]
