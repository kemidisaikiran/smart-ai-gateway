# Smart AI Gateway

An in-progress learning project for an AI gateway with model routing, request logging, response caching, provider fallback, and agent evaluations.

## Current status

The local service now calls Groq for uncached requests. It currently demonstrates:

- A FastAPI `POST /v1/chat` endpoint and a `/health` endpoint.
- Simple routing rules: short general messages use `openai/gpt-oss-20b`; long or code-related messages use `openai/gpt-oss-120b`.
- An in-memory cache for exact repeated messages.
- Bounded retries for temporary provider errors, followed by a fallback to the other model.
- SQLite request logs with model, routing reason, cache-hit status, retry attempts, fallback status, provider token counts, latency, calculated cost, and success or error status.
- Local calculator and fixed-table lookup tools, plus a 30-task evaluation set with single-tool and multi-step tasks.
- A `/v1/agent` endpoint that can call the local tools and records tool names and step counts.
- Interactive API documentation at `/docs`.

## Evaluation results

Measured on December 3, 2026, using the same 30 tasks under each policy:

| Policy | Passed | Pass rate | Total estimated cost (USD) | Average latency |
|---|---:|---:|---:|---:|
| Router (20 cheap, 10 strong) | 30/30 | 100% | $0.00633679 | 1,217.98 ms |
| Always cheap | 30/30 | 100% | $0.00486714 | 1,179.71 ms |
| Always strong | 30/30 | 100% | $0.00862897 | 1,382.72 ms |

On this task set, the router cost 26.6% less than always using the strong model, with the same pass rate. Always using the cheap model also passed every task and cost 30.2% less than the router, so these results do not show that routing is more economical than always using the cheap model. The benchmark needs harder tasks that reveal when the strong model is actually needed. Results depend on the task set and the model prices configured in `app/main.py`; check current provider prices before relying on cost estimates.

## Run locally

You need Python installed. From the project folder, open PowerShell and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Create a Groq API key and save it in a local `.env` file in the project folder:

```text
GROQ_API_KEY=your-key
```

Do not commit `.env` or share your key. `.gitignore` excludes it. Then open <http://127.0.0.1:8000/docs> to try the endpoints. Keep the terminal open while using the service. Press `Ctrl+C` in the terminal to stop it.

## Run mocked reliability checks

From the project folder, run:

```powershell
python -m pytest
```

These checks simulate provider failures locally; they do not send requests to Groq.

## Run one live agent evaluation

The first evaluation run is limited to one task by default. It makes real model calls and records answer/tool scores, token usage, latency, and estimated cost:

```powershell
python -m evals.run_eval --policy router --limit 1
```

Task results and a summary are saved under `evals/results/`. Increase `--limit` only after reviewing the cost and behavior of the one-task run.

## Project layout

- `app/` — gateway service code
- `tests/` — mocked routing, reliability, and local-tool checks
- `evals/` — 30 evaluation tasks, the runner, and generated CSV/JSON results

## Planned work

1. Improve the evaluation set with tasks that distinguish model quality, not only request length.
2. Add deployment and continuous integration after local behavior is validated.
