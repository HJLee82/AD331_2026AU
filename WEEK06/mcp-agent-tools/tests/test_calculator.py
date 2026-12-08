import math

import pytest

from src.server.tools.calculator import safe_eval


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", 14),
        ("(2 + 3) * 4", 20),
        ("10 / 4", 2.5),
        ("10 // 4", 2),
        ("10 % 4", 2),
        ("2 ** 10", 1024),
        ("-5 + +3", -2),
        ("sqrt(16)", 4.0),
        ("max(3, 7, 5)", 7),
        ("round(3.14159, 2)", 3.14),
        ("12 * 1850 * 1.085", 12 * 1850 * 1.085),
    ],
)
def test_valid_expressions(expression: str, expected: float) -> None:
    assert safe_eval(expression) == pytest.approx(expected)


def test_constants() -> None:
    assert safe_eval("pi") == math.pi
    assert safe_eval("cos(pi)") == pytest.approx(-1.0)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('ls')",
        "().__class__.__bases__",
        "math.sqrt(4)",
        "lambda: 1",
        "'abc' * 3",
        "[1, 2, 3]",
        "x + 1",
        "open('secrets')",
        "sqrt(x=4)",
        "True + 1",
        "1 < 2",
        "9 ** 9 ** 9",
        "1 +",
        "1" * 201,
    ],
)
def test_rejects_unsafe_or_invalid(expression: str) -> None:
    with pytest.raises(ValueError):
        safe_eval(expression)


def test_division_by_zero() -> None:
    with pytest.raises(ZeroDivisionError):
        safe_eval("1 / 0")
