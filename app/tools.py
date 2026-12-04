"""Small local tools available to the evaluation agent."""


def calculate(a: float, operation: str, b: float):
    """Calculate a +, -, *, or / operation without evaluating code."""
    if operation == "add":
        result = a + b
    elif operation == "subtract":
        result = a - b
    elif operation == "multiply":
        result = a * b
    elif operation == "divide":
        if b == 0:
            raise ValueError("Cannot divide by zero")
        result = a / b
    else:
        raise ValueError(f"Unsupported operation: {operation}")

    if isinstance(result, float) and result.is_integer():
        return int(result)
    return result


FACTS = {
    "capital of france": "Paris",
    "capital of japan": "Tokyo",
    "capital of canada": "Ottawa",
    "largest planet": "Jupiter",
    "author of pride and prejudice": "Jane Austen",
}
FACTS.update({
    "capital of united kingdom": "London",
    "capital of the united kingdom": "London",
    "capital of uk": "London",
    "capital of the uk": "London",
    "capital of india": "New Delhi",
    "capital of italy": "Rome",
    "capital of australia": "Canberra",
    "capital of brazil": "Brasilia",
    "red planet": "Mars",
})


def lookup(query: str) -> str:
    """Look up a fact in the tiny, fixed project knowledge table."""
    normalized_query = " ".join(query.lower().strip().rstrip("?").split())
    if normalized_query in FACTS:
        return FACTS[normalized_query]

    for known_query, answer in FACTS.items():
        if known_query in normalized_query:
            return answer

    return f"No fact found for: {query}"


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Calculate two numbers using add, subtract, multiply, or divide.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "First number"},
                    "operation": {
                        "type": "string",
                        "enum": ["add", "subtract", "multiply", "divide"],
                    },
                    "b": {"type": "number", "description": "Second number"},
                },
                "required": ["a", "operation", "b"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a known fact, such as a country's capital or the largest planet.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The fact to look up, such as 'capital of Japan'",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]


def execute_tool(name: str, arguments: dict) -> str:
    """Run one of the explicitly allowed local tools."""
    if name == "calculate":
        result = calculate(**arguments)
    elif name == "lookup":
        result = lookup(**arguments)
    else:
        raise ValueError(f"Unknown tool: {name}")
    return str(result)
