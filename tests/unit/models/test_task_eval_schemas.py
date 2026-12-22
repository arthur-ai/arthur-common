from datetime import datetime

import pytest
from pydantic import ValidationError

from arthur_common.models.task_eval_schemas import (
    BinaryOutputFormat,
    ChoiceOutputFormat,
    Eval,
    ScoreOutputFormat,
)


def _eval(**kwargs: object) -> Eval:
    return Eval.model_validate(
        {"name": "judge", "created_at": datetime(2026, 1, 1), **kwargs},
    )


def test_output_format_defaults_to_none() -> None:
    assert _eval().output_format is None


@pytest.mark.parametrize(
    "output_format, expected_type",
    [
        ({"type": "binary"}, BinaryOutputFormat),
        ({"type": "binary", "pass_threshold": 0.7}, BinaryOutputFormat),
        (
            {
                "type": "choice",
                "options": [
                    {
                        "name": "on_topic",
                        "description": "Stays on topic",
                        "passes": True,
                    },
                    {"name": "off_topic", "description": "Drifts", "passes": False},
                ],
            },
            ChoiceOutputFormat,
        ),
        (
            {"type": "score", "levels": ["bad", "ok", "good"], "pass_threshold": 1.5},
            ScoreOutputFormat,
        ),
    ],
)
def test_output_format_parses_each_type(
    output_format: dict[str, object],
    expected_type: type,
) -> None:
    parsed = _eval(output_format=output_format)

    assert isinstance(parsed.output_format, expected_type)
    assert (
        parsed.model_dump(mode="json")["output_format"]["type"] == output_format["type"]
    )


@pytest.mark.parametrize(
    "output_format, message",
    [
        ({"type": "binary", "pass_threshold": 1.5}, "less than or equal to 1"),
        (
            {
                "type": "choice",
                "options": [
                    {"name": "a", "description": "A", "passes": True},
                    {"name": "a", "description": "B", "passes": False},
                ],
            },
            "must be unique",
        ),
        (
            {
                "type": "choice",
                "options": [
                    {"name": "a", "description": "A", "passes": True},
                    {"name": "b", "description": "B", "passes": True},
                ],
            },
            "one must fail",
        ),
        ({"type": "choice", "options": []}, "at least 2"),
        ({"type": "score", "levels": ["low"], "pass_threshold": 0}, "at least 2"),
        (
            {"type": "score", "levels": ["low", "high"], "pass_threshold": 2},
            "at most 1",
        ),
        ({"type": "unknown"}, "does not match any of the expected tags"),
    ],
)
def test_output_format_rejects_invalid(
    output_format: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValidationError, match=message):
        _eval(output_format=output_format)
