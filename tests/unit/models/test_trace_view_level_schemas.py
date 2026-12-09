from typing import Any

import pytest

from arthur_common.models.enums import TraceViewLevel
from arthur_common.models.schema_definitions import (
    AGENTIC_SESSION_SCHEMA,
    AGENTIC_SPAN_SCHEMA,
    AGENTIC_TRACE_SCHEMA,
    AGENTIC_USER_SCHEMA,
    DatasetListType,
    DatasetScalarType,
    DatasetSchema,
    DType,
    agentic_schema_for_level,
)
from arthur_common.tools.duckdb_data_loader import DuckDBOperator

TOKEN_COLUMNS = [
    "prompt_token_count",
    "completion_token_count",
    "total_token_count",
    "prompt_token_cost",
    "completion_token_cost",
    "total_token_cost",
    "unpriced_span_count",
]

SPAN_COLUMNS = TOKEN_COLUMNS + [
    "id",
    "trace_id",
    "span_id",
    "parent_span_id",
    "span_kind",
    "span_name",
    "start_time",
    "end_time",
    "duration_ms",
    "task_id",
    "user_id",
    "session_id",
    "status_code",
    "created_at",
    "updated_at",
    "input_content",
    "output_content",
]

SESSION_COLUMNS = TOKEN_COLUMNS + [
    "session_id",
    "task_id",
    "user_id",
    "trace_ids",
    "trace_count",
    "span_count",
    "earliest_start_time",
    "latest_end_time",
    "duration_ms",
]

USER_COLUMNS = TOKEN_COLUMNS + [
    "user_id",
    "task_id",
    "session_ids",
    "session_count",
    "trace_ids",
    "trace_count",
    "span_count",
    "earliest_start_time",
    "latest_end_time",
]

TOKENS = {
    "prompt_token_count": 10,
    "completion_token_count": 5,
    "total_token_count": 15,
    "prompt_token_cost": 0.001,
    "completion_token_cost": 0.002,
    "total_token_cost": 0.003,
    "unpriced_span_count": 0,
}

TASK_ID = "6f1a4a8e-6c4e-4a4e-9a3b-2a3f0c7f1d11"

ENGINE_ROWS: dict[TraceViewLevel, dict[str, Any]] = {
    TraceViewLevel.SPAN: {
        **TOKENS,
        "id": "0d6c2a35-2f5a-4e4b-8a51-0b1fd2b2d6f0",
        "trace_id": "b09c8f0ff84afd7e0",
        "span_id": "a1b2c3",
        "parent_span_id": None,
        "span_kind": "LLM",
        "span_name": "claude/claude-opus-5-5",
        "start_time": "2026-12-07T15:46:48.000000",
        "end_time": "2026-12-07T15:46:55.900000",
        "duration_ms": 7900.0,
        "task_id": TASK_ID,
        "user_id": "user-a",
        "session_id": "sess-01",
        "status_code": "Unset",
        "created_at": "2026-12-07T15:46:56.000000",
        "updated_at": "2026-12-07T15:46:56.000000",
        "input_content": "hello",
        "output_content": "hi",
    },
    TraceViewLevel.SESSION: {
        **TOKENS,
        "session_id": "sess-01",
        "task_id": TASK_ID,
        "user_id": "user-a",
        "trace_ids": ["t1", "t2"],
        "trace_count": 2,
        "span_count": 4,
        "earliest_start_time": "2026-12-06T19:51:29.000000",
        "latest_end_time": "2026-12-06T21:46:24.000000",
        "duration_ms": 6895000.0,
    },
    TraceViewLevel.USER: {
        **TOKENS,
        "user_id": "user-a",
        "task_id": TASK_ID,
        "session_ids": ["sess-01", "sess-02"],
        "session_count": 2,
        "trace_ids": ["t1", "t2", "t3"],
        "trace_count": 3,
        "span_count": 7,
        "earliest_start_time": "2026-12-05T18:05:40.000000",
        "latest_end_time": "2026-12-07T11:24:36.000000",
    },
}


def _column_names(schema: DatasetSchema) -> list[str]:
    return [column.source_name for column in schema.columns]


@pytest.mark.parametrize(
    ("factory", "expected"),
    [
        (AGENTIC_SPAN_SCHEMA, SPAN_COLUMNS),
        (AGENTIC_SESSION_SCHEMA, SESSION_COLUMNS),
        (AGENTIC_USER_SCHEMA, USER_COLUMNS),
    ],
)
def test_level_schema_columns(factory: Any, expected: list[str]) -> None:
    assert _column_names(factory()) == expected


def test_level_schema_id_lists_hold_strings() -> None:
    for schema, column_name in [
        (AGENTIC_SESSION_SCHEMA(), "trace_ids"),
        (AGENTIC_USER_SCHEMA(), "session_ids"),
        (AGENTIC_USER_SCHEMA(), "trace_ids"),
    ]:
        definition = next(
            c.definition for c in schema.columns if c.source_name == column_name
        )
        assert isinstance(definition, DatasetListType)
        assert isinstance(definition.items, DatasetScalarType)
        assert definition.items.dtype == DType.STRING


def test_agentic_schema_for_level_covers_every_level() -> None:
    expected = {
        TraceViewLevel.TRACE: _column_names(AGENTIC_TRACE_SCHEMA()),
        TraceViewLevel.SPAN: SPAN_COLUMNS,
        TraceViewLevel.SESSION: SESSION_COLUMNS,
        TraceViewLevel.USER: USER_COLUMNS,
    }
    for level in TraceViewLevel:
        assert _column_names(agentic_schema_for_level(level)) == expected[level]


def test_trace_view_level_values() -> None:
    assert TraceViewLevel.values() == ["trace", "span", "session", "user"]


@pytest.mark.parametrize(
    "level",
    [TraceViewLevel.SPAN, TraceViewLevel.SESSION, TraceViewLevel.USER],
)
def test_level_schemas_load_engine_rows_into_duckdb(level: TraceViewLevel) -> None:
    schema = agentic_schema_for_level(level)
    row = ENGINE_ROWS[level]

    conn = DuckDBOperator.load_data_to_duckdb(
        [row],
        table_name="rows",
        schema=schema,
    )
    DuckDBOperator.apply_alias_mask("rows", conn, schema)
    loaded = conn.sql("select * from rows").df().to_dict(orient="records")

    assert len(loaded) == 1
    assert set(loaded[0].keys()) == set(_column_names(schema))
    assert loaded[0]["total_token_count"] == 15
    for list_column in ("trace_ids", "session_ids"):
        if list_column in row:
            assert list(loaded[0][list_column]) == row[list_column]
    if level == TraceViewLevel.SPAN:
        assert loaded[0]["span_name"] == "claude/claude-opus-5-5"
        assert loaded[0]["duration_ms"] == 7900.0
    else:
        assert loaded[0]["trace_count"] == row["trace_count"]
