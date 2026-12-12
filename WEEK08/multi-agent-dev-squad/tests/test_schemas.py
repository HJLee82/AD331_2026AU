"""Schema test (Test 4): valid artifacts round-trip, invalid ones are rejected."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.schemas import CodeArtifact, QAReport, SpecArtifact

SPEC = {
    "feature_name": "add",
    "requirements": ["add(a, b) returns a + b"],
    "test_cases": ["add(2, 3) -> 5"],
    "interfaces": "def add(a: int, b: int) -> int",
}
CODE = {"implementation_code": "def add(a, b):\n    return a + b\n", "test_code": "...", "iteration": 1}
REPORT = {
    "tests_passed": True,
    "total_tests": 1,
    "failed_tests": 0,
    "execution_output": "1 passed",
    "review_feedback": [],
    "status": "PASSED",
}


def test_schema_serialization_and_validation() -> None:
    """Test 4: SpecArtifact, CodeArtifact and QAReport are enforced strictly."""
    # Valid artifacts serialize to JSON and parse back unchanged.
    for model, data in ((SpecArtifact, SPEC), (CodeArtifact, CODE), (QAReport, REPORT)):
        obj = model(**data)
        assert model.model_validate_json(obj.model_dump_json()) == obj

    # Invalid artifacts are rejected.
    invalid_cases = [
        (SpecArtifact, {k: v for k, v in SPEC.items() if k != "test_cases"}),  # missing field
        (SpecArtifact, {**SPEC, "requirements": "not a list"}),               # wrong type
        (SpecArtifact, {**SPEC, "notes": "extra"}),                           # extra field (forbid)
        (CodeArtifact, {**CODE, "iteration": 0}),                             # iteration must be >= 1
        (QAReport, {**REPORT, "status": "DONE"}),                             # not an allowed status
        (QAReport, {**REPORT, "total_tests": -1}),                            # negative count
    ]
    for model, data in invalid_cases:
        with pytest.raises(ValidationError):
            model(**data)
