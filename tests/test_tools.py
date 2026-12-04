import pytest

from app.tools import calculate, execute_tool, lookup


def test_calculator_multiplies_numbers():
    assert calculate(17, "multiply", 23) == 391


def test_calculator_divides_numbers():
    assert calculate(125, "divide", 5) == 25


def test_calculator_rejects_division_by_zero():
    with pytest.raises(ValueError, match="divide by zero"):
        calculate(1, "divide", 0)


def test_lookup_returns_known_fact():
    assert lookup("Capital of Japan") == "Tokyo"


def test_lookup_accepts_uk_abbreviation():
    assert lookup("capital of the UK") == "London"


def test_unknown_tool_is_rejected():
    with pytest.raises(ValueError, match="Unknown tool"):
        execute_tool("delete_everything", {})
