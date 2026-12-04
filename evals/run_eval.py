"""Run a small, cost-controlled agent evaluation against the local gateway."""

import argparse
import csv
import json
import re
import time
import unicodedata
from pathlib import Path

from app.main import app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASKS_FILE = PROJECT_ROOT / "evals" / "tasks.json"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    without_accents = "".join(
        character for character in decomposed
        if not unicodedata.combining(character)
    )
    # Treat standard thousands separators as formatting, so "3,996" matches "3996".
    without_grouping_commas = re.sub(
        r"(?<=\d),(?=\d{3}(?:\b|$))", "", without_accents
    )
    return re.sub(r"\s+", " ", without_grouping_commas).strip()


def score_task(task: dict, result: dict) -> dict:
    answer = result.get("answer", "")
    tools_used = result.get("tools_used", [])
    expected_answers = task.get("expected_answers", [task.get("expected_answer", "")])
    expected_tools = task.get("expected_tools", [task.get("expected_tool", "")])
    normalized_answer = normalize(answer)
    answer_correct = all(
        normalize(expected) in normalized_answer for expected in expected_answers
    )
    expected_tool_used = all(tool in tools_used for tool in expected_tools)
    passed = bool(result.get("success")) and answer_correct and expected_tool_used

    return {
        "task_id": task["id"],
        "expected_answer": "; ".join(expected_answers),
        "answer": answer,
        "expected_tool": ", ".join(expected_tools),
        "tools_used": ", ".join(tools_used),
        "tool_steps": result.get("tool_steps", 0),
        "answer_correct": answer_correct,
        "expected_tool_used": expected_tool_used,
        "passed": passed,
        "model": result.get("model", ""),
        "input_tokens": result.get("input_tokens", 0),
        "output_tokens": result.get("output_tokens", 0),
        "latency_ms": result.get("latency_ms", 0),
        "cost_usd": result.get("cost_usd", 0),
        "error": result.get("error", ""),
    }


def main():
    from fastapi.testclient import TestClient

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policy",
        choices=["router", "always_cheap", "always_strong"],
        default="router",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Number of tasks to run; defaults to 1 to keep the first run small.",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=3.0,
        help="Pause between tasks to avoid sending a burst of requests.",
    )
    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.delay_seconds < 0:
        parser.error("--delay-seconds cannot be negative")

    with TASKS_FILE.open(encoding="utf-8") as file:
        tasks = json.load(file)[: args.limit]

    rows = []
    with TestClient(app) as client:
        for index, task in enumerate(tasks):
            response = client.post(
                "/v1/agent",
                json={"prompt": task["prompt"], "policy": args.policy},
            )
            if response.status_code == 200:
                result = response.json()
            else:
                result = {
                    "success": False,
                    "answer": "",
                    "tools_used": [],
                    "error": f"HTTP {response.status_code}: {response.text}",
                }

            row = score_task(task, result)
            row["policy"] = args.policy
            rows.append(row)
            print(
                f"{row['task_id']}: pass={row['passed']} "
                f"tools={row['tools_used']} cost_usd={row['cost_usd']}"
            )
            if index < len(tasks) - 1 and args.delay_seconds:
                time.sleep(args.delay_seconds)

    passed = sum(row["passed"] for row in rows)
    total_cost = sum(float(row["cost_usd"] or 0) for row in rows)
    average_latency = (
        sum(float(row["latency_ms"] or 0) for row in rows) / len(rows)
        if rows
        else 0
    )
    summary = {
        "policy": args.policy,
        "tasks_run": len(rows),
        "passed": passed,
        "pass_rate": passed / len(rows) if rows else 0,
        "total_cost_usd": round(total_cost, 10),
        "average_latency_ms": round(average_latency, 2),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / f"{args.policy}_latest.csv"
    summary_path = RESULTS_DIR / f"{args.policy}_summary.json"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Summary:", json.dumps(summary, indent=2))
    print(f"Saved task results to {csv_path}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
