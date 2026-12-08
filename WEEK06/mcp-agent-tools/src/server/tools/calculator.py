"""Safe arithmetic evaluator built on ``ast`` — never calls eval() or exec()."""
import ast
import math
import operator
from typing import Callable

MAX_EXPRESSION_LENGTH = 200
MAX_EXPONENT = 1000
MAX_RESULT_BITS = 4096  # ~1,233 digits; also stays under Python's 4,300-digit str() limit

BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

FUNCTIONS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "min": min,
    "max": max,
}

CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e}

Number = int | float


def safe_eval(expression: str) -> Number:
    """Evaluate an arithmetic expression using a whitelist of AST nodes.

    Raises:
        ValueError: if the expression is too long, malformed, or uses anything
            outside the allowed operators, functions and constants.
        ZeroDivisionError: on division or modulo by zero.
    """
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression longer than {MAX_EXPRESSION_LENGTH} characters")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid syntax: {exc.msg}") from None
    return _eval(tree.body)


def _eval(node: ast.AST) -> Number:
    """Recursively evaluate a whitelisted AST node."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant: {node.value!r}")
        return node.value

    if isinstance(node, ast.BinOp):
        op = BINARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise ValueError(f"Exponent too large (limit {MAX_EXPONENT})")
            # Audit fix #1: estimate the result size BEFORE computing it
            if isinstance(left, int) and isinstance(right, int) and right > 0:
                if abs(left).bit_length() * right > MAX_RESULT_BITS:
                    raise ValueError(f"Result too large (limit {MAX_RESULT_BITS} bits)")
        return op(left, right)

    if isinstance(node, ast.UnaryOp):
        op = UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op(_eval(node.operand))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            raise ValueError(f"Unsupported function: {ast.unparse(node.func)}")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported")
        return FUNCTIONS[node.func.id](*(_eval(arg) for arg in node.args))

    if isinstance(node, ast.Name):
        if node.id not in CONSTANTS:
            raise ValueError(f"Unknown name: {node.id}")
        return CONSTANTS[node.id]

    raise ValueError(f"Unsupported expression element: {type(node).__name__}")
