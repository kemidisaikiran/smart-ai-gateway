from evals.run_eval import score_task


def test_eval_score_requires_answer_and_expected_tool():
    task = {
        "id": "calc_1",
        "expected_answer": "391",
        "expected_tool": "calculate",
    }
    result = {
        "success": True,
        "answer": "17 times 23 is 391.",
        "tools_used": ["calculate"],
    }

    scored = score_task(task, result)

    assert scored["answer_correct"] is True
    assert scored["expected_tool_used"] is True
    assert scored["passed"] is True


def test_eval_score_fails_when_expected_tool_was_not_used():
    task = {
        "id": "calc_1",
        "expected_answer": "391",
        "expected_tool": "calculate",
    }
    result = {
        "success": True,
        "answer": "17 times 23 is 391.",
        "tools_used": [],
    }

    assert score_task(task, result)["passed"] is False


def test_eval_score_ignores_accents_in_answer():
    task = {
        "id": "lookup_brazil",
        "expected_answer": "Brasilia",
        "expected_tool": "lookup",
    }
    result = {
        "success": True,
        "answer": "The capital of Brazil is Brasília.",
        "tools_used": ["lookup"],
    }

    assert score_task(task, result)["passed"] is True
