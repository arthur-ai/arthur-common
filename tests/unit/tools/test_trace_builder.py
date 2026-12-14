import json
import threading
from datetime import datetime, timedelta, timezone

import pytest
from litellm import cost_per_token

from arthur_common.tools.trace_builder import ProviderSpan, TraceBuilder
from arthur_common.tools.trace_utils import extract_token_cost_from_span

START = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)


def make_span(
    span_id: str,
    attributes: dict,
    parent_span_id: str | None = None,
    trace_id: str = "trace-1",
    offset_seconds: float = 0,
    duration_seconds: float = 1,
) -> ProviderSpan:
    return ProviderSpan(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        name=f"span-{span_id}",
        start_time=START + timedelta(seconds=offset_seconds),
        end_time=START + timedelta(seconds=offset_seconds + duration_seconds),
        status_code="STATUS_CODE_OK",
        attributes=attributes,
    )


def test_builds_one_row_per_trace_with_rollup():
    spans = [
        make_span(
            "root",
            {
                "openinference.span.kind": "AGENT",
                "input.value": "where is order 1042?",
                "output.value": "shipped",
                "session.id": "session-1",
                "user.id": "user-1",
            },
            duration_seconds=3,
        ),
        make_span(
            "llm-1",
            {
                "openinference.span.kind": "LLM",
                "llm.model_name": "gpt-4o",
                "llm.token_count.prompt": 100,
                "llm.token_count.completion": 20,
            },
            parent_span_id="root",
            offset_seconds=1,
        ),
        make_span(
            "llm-2",
            {
                "openinference.span.kind": "LLM",
                "llm.model_name": "gpt-4o",
                "llm.token_count.prompt": 50,
                "llm.token_count.completion": 10,
            },
            parent_span_id="root",
            offset_seconds=2,
        ),
        make_span("other-root", {}, trace_id="trace-2", offset_seconds=5),
    ]

    rows = TraceBuilder().build_trace_rows(spans, task_id="task-1")

    assert [row["trace_id"] for row in rows] == ["trace-1", "trace-2"]
    trace = rows[0]
    assert trace["task_id"] == "task-1"
    assert trace["span_count"] == 3
    assert trace["duration_ms"] == 3000.0
    assert trace["session_id"] == "session-1"
    assert trace["user_id"] == "user-1"
    assert trace["input_content"] == "where is order 1042?"
    assert trace["output_content"] == "shipped"
    assert trace["annotations"] == []
    assert trace["ingest_bytes"] is None
    assert trace["prompt_token_count"] == 150
    assert trace["completion_token_count"] == 30
    assert trace["total_token_count"] == 180
    prompt_cost, completion_cost = cost_per_token(
        model="gpt-4o",
        prompt_tokens=150,
        completion_tokens=30,
    )
    assert trace["total_token_cost"] == pytest.approx(prompt_cost + completion_cost)
    assert trace["unpriced_span_count"] == 0
    assert {span["status_code"] for span in trace["spans"]} == {"Ok"}


def test_converts_gen_ai_attributes_to_openinference():
    span = make_span(
        "llm",
        {
            "gen_ai.request.model": "gpt-4o",
            "gen_ai.system": "openai",
            "gen_ai.usage.input_tokens": "100",
            "gen_ai.usage.output_tokens": "20",
            "gen_ai.input.messages": json.dumps(
                [
                    {
                        "role": "user",
                        "parts": [{"type": "text", "content": "Where is order 1042?"}],
                    },
                    {
                        "role": "assistant",
                        "parts": [{"type": "tool_call", "name": "get_order_status"}],
                    },
                    {
                        "role": "user",
                        "parts": [{"type": "tool_call_response", "response": {}}],
                    },
                ],
            ),
            "gen_ai.output.messages": json.dumps(
                [
                    {
                        "role": "assistant",
                        "parts": [{"type": "text", "content": "It shipped."}],
                    }
                ],
            ),
        },
    )

    [row] = TraceBuilder().build_trace_rows([span])
    [built] = row["spans"]

    assert built["span_kind"] == "LLM"
    assert built["input_content"] == "Where is order 1042?"
    assert built["output_content"] == "It shipped."
    assert built["prompt_token_count"] == 100
    assert built["completion_token_count"] == 20
    assert built["total_token_count"] == 120
    assert built["raw_data"]["attributes"]["llm"]["model_name"] == "gpt-4o"


def test_reads_span_kinds_from_the_gen_ai_operation():
    # As ADK records a request: the agent's name is on every span, model calls included
    agent = {"gen_ai.agent.name": "order_helper"}
    spans = [
        make_span(
            "agent",
            {**agent, "gen_ai.operation.name": "invoke_agent"},
            duration_seconds=3,
        ),
        make_span(
            "llm",
            {
                **agent,
                "gen_ai.operation.name": "generate_content",
                "gen_ai.request.model": "gpt-4o",
                "gen_ai.usage.input_tokens": "183",
                "gen_ai.usage.output_tokens": "62",
            },
            parent_span_id="agent",
        ),
        make_span(
            "tool",
            {
                **agent,
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "lookup_product",
            },
            parent_span_id="agent",
        ),
    ]

    [row] = TraceBuilder().build_trace_rows(spans)

    assert [span["span_kind"] for span in row["spans"]] == ["AGENT", "LLM", "TOOL"]
    assert row["prompt_token_count"] == 183
    assert row["completion_token_count"] == 62


def test_agent_span_takes_its_first_model_calls_input_and_last_model_calls_output():
    # As ADK records a request: the first model call only asks for a tool
    agent = {"gen_ai.agent.name": "order_helper"}
    question = [
        {
            "role": "user",
            "parts": [{"type": "text", "content": "When will order 1043 ship?"}],
        }
    ]
    tool_call = {
        "type": "tool_call",
        "id": "get_order_status_0",
        "name": "get_order_status",
        "arguments": {"order_id": "1043"},
    }
    spans = [
        make_span(
            "agent",
            {**agent, "gen_ai.operation.name": "invoke_agent"},
            duration_seconds=3,
        ),
        make_span(
            "first",
            {
                **agent,
                "gen_ai.operation.name": "generate_content",
                "gen_ai.input.messages": json.dumps(question),
                "gen_ai.output.messages": json.dumps(
                    [{"role": "assistant", "parts": [tool_call]}]
                ),
            },
            parent_span_id="agent",
        ),
        make_span(
            "tool",
            {
                **agent,
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "get_order_status",
            },
            parent_span_id="agent",
            offset_seconds=1,
        ),
        make_span(
            "last",
            {
                **agent,
                "gen_ai.operation.name": "generate_content",
                "gen_ai.input.messages": json.dumps(question),
                "gen_ai.output.messages": json.dumps(
                    [
                        {
                            "role": "assistant",
                            "parts": [
                                {"type": "text", "content": "It hasn't shipped yet."}
                            ],
                        }
                    ],
                ),
            },
            parent_span_id="agent",
            offset_seconds=2,
        ),
    ]

    [row] = TraceBuilder().build_trace_rows(spans)
    built = {span["span_id"]: span for span in row["spans"]}

    assert json.loads(built["first"]["output_content"]) == [tool_call]
    assert built["agent"]["input_content"] == "When will order 1043 ship?"
    assert built["agent"]["output_content"] == "It hasn't shipped yet."
    assert (
        built["agent"]["raw_data"]["attributes"]["input"]["value"]
        == "When will order 1043 ship?"
    )
    assert built["tool"]["input_content"] is None
    assert built["tool"]["output_content"] is None


def test_keeps_openinference_span_kind_over_gen_ai_attributes():
    span = make_span(
        "agent",
        {"openinference.span.kind": "AGENT", "gen_ai.agent.name": "concierge"},
    )

    [row] = TraceBuilder().build_trace_rows([span])

    assert row["spans"][0]["span_kind"] == "AGENT"


def test_missing_token_counts_are_not_available():
    span = make_span(
        "llm",
        {"openinference.span.kind": "LLM", "llm.model_name": "gpt-4o"},
    )

    [row] = TraceBuilder().build_trace_rows([span])

    for field in (
        "prompt_token_count",
        "completion_token_count",
        "total_token_count",
        "total_token_cost",
    ):
        assert row[field] is None
        assert row["spans"][0][field] is None


def test_span_ids_are_stable_across_reads():
    span = make_span("llm", {"openinference.span.kind": "LLM"})

    first = TraceBuilder().build_trace_rows([span])
    second = TraceBuilder().build_trace_rows([span])

    assert first[0]["spans"][0]["id"] == second[0]["spans"][0]["id"]


def test_unknown_model_is_unpriced():
    token_data = extract_token_cost_from_span(
        {
            "attributes": {
                "llm": {
                    "model_name": "not-a-real-model",
                    "token_count": {"prompt": 10, "completion": 5},
                },
            },
        },
        "LLM",
    )

    assert token_data.total_token_count == 15
    assert token_data.total_token_cost is None
    assert token_data.unpriced_span_count == 1


def test_non_llm_span_has_no_tokens():
    token_data = extract_token_cost_from_span(
        {"attributes": {"llm": {"token_count": {"prompt": 10}}}},
        "TOOL",
    )

    assert token_data.prompt_token_count is None
    assert token_data.unpriced_span_count is None


def test_tool_span_takes_its_call_arguments_and_result_as_input_and_output():
    # As ADK records a tool call: the arguments and result are JSON strings
    span = make_span(
        "tool",
        {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": "get_order_status",
            "gen_ai.tool.call.arguments": '{"order_id": "NW-1077"}',
            "gen_ai.tool.call.result": '{"status": "in transit"}',
        },
    )

    [row] = TraceBuilder().build_trace_rows([span])
    [built] = row["spans"]

    assert built["span_kind"] == "TOOL"
    assert built["input_content"] == '{"order_id": "NW-1077"}'
    assert built["output_content"] == '{"status": "in transit"}'
    attributes = built["raw_data"]["attributes"]
    assert attributes["input"]["mime_type"] == "application/json"
    assert attributes["output"]["mime_type"] == "application/json"
    assert "call" not in attributes["gen_ai"].get("tool", {})


def test_tool_call_arguments_given_as_objects_are_json():
    span = make_span(
        "tool",
        {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.call.arguments": {"order_id": "NW-1077"},
            "gen_ai.tool.call.result": "in transit",
        },
    )

    [row] = TraceBuilder().build_trace_rows([span])
    [built] = row["spans"]

    assert json.loads(built["input_content"]) == {"order_id": "NW-1077"}
    assert built["output_content"] == "in transit"


def test_tool_span_keeps_its_openinference_input_and_output():
    span = make_span(
        "tool",
        {
            "gen_ai.operation.name": "execute_tool",
            "input.value": "order NW-1077",
            "gen_ai.tool.call.arguments": '{"order_id": "NW-1077"}',
            "gen_ai.tool.call.result": '{"status": "in transit"}',
        },
    )

    [row] = TraceBuilder().build_trace_rows([span])
    [built] = row["spans"]

    assert built["input_content"] == "order NW-1077"
    assert built["output_content"] == '{"status": "in transit"}'


def test_session_comes_from_the_gen_ai_conversation():
    # As ADK records a request: the conversation id is on the agent and model spans
    spans = [
        make_span(
            "agent",
            {
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.conversation.id": "conv-7",
            },
            duration_seconds=3,
        ),
        make_span(
            "tool",
            {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "lookup"},
            parent_span_id="agent",
        ),
    ]

    [row] = TraceBuilder().build_trace_rows(spans)

    assert row["session_id"] == "conv-7"
    assert [span["session_id"] for span in row["spans"]] == ["conv-7", None]


def test_openinference_session_wins_over_the_gen_ai_conversation():
    span = make_span(
        "agent",
        {
            "gen_ai.operation.name": "invoke_agent",
            "session.id": "session-1",
            "gen_ai.conversation.id": "conv-7",
        },
    )

    [row] = TraceBuilder().build_trace_rows([span])

    assert row["session_id"] == "session-1"


def test_system_instructions_are_the_model_calls_first_input_message():
    span = make_span(
        "llm",
        {
            "gen_ai.operation.name": "generate_content",
            "gen_ai.system_instructions": json.dumps(
                [{"type": "text", "content": "You are the returns desk assistant."}],
            ),
            "gen_ai.input.messages": json.dumps(
                [
                    {
                        "role": "user",
                        "parts": [{"type": "text", "content": "Where is NW-1077?"}],
                    }
                ],
            ),
        },
    )

    [row] = TraceBuilder().build_trace_rows([span])
    [built] = row["spans"]

    messages = built["raw_data"]["attributes"]["llm"]["input_messages"]
    assert [m["message"]["role"] for m in messages] == ["system", "user"]
    system_text = messages[0]["message"]["contents"][0]["message_content"]["text"]
    assert system_text == "You are the returns desk assistant."
    assert built["input_content"] == "Where is NW-1077?"
    assert "system_instructions" not in built["raw_data"]["attributes"].get(
        "gen_ai", {}
    )


def test_bare_text_system_instructions_become_a_system_message():
    span = make_span(
        "llm",
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.system_instructions": "Be brief.",
        },
    )

    [row] = TraceBuilder().build_trace_rows([span])
    [built] = row["spans"]

    [message] = built["raw_data"]["attributes"]["llm"]["input_messages"]
    assert message["message"]["role"] == "system"
    assert message["message"]["contents"][0]["message_content"]["text"] == "Be brief."


def test_system_instructions_are_not_added_beside_a_system_message():
    span = make_span(
        "llm",
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.system_instructions": "Be brief.",
            "gen_ai.input.messages": json.dumps(
                [
                    {
                        "role": "system",
                        "parts": [{"type": "text", "content": "Be kind."}],
                    },
                    {"role": "user", "parts": [{"type": "text", "content": "Hi"}]},
                ],
            ),
        },
    )

    [row] = TraceBuilder().build_trace_rows([span])
    [built] = row["spans"]

    messages = built["raw_data"]["attributes"]["llm"]["input_messages"]
    assert [m["message"]["role"] for m in messages] == ["system", "user"]
    assert (
        messages[0]["message"]["contents"][0]["message_content"]["text"] == "Be kind."
    )


def test_system_instructions_are_not_added_over_an_openinference_system_message():
    span = make_span(
        "llm",
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.system_instructions": "Be brief.",
            "llm.input_messages.0.message.role": "system",
            "llm.input_messages.0.message.content": "Be kind.",
        },
    )

    [row] = TraceBuilder().build_trace_rows([span])
    [built] = row["spans"]

    messages = built["raw_data"]["attributes"]["llm"]["input_messages"]
    assert [m["message"]["role"] for m in messages] == ["system"]
    assert messages[0]["message"] == {"role": "system", "content": "Be kind."}


def test_tool_span_keeps_its_call_arguments_and_result_beside_messages():
    span = make_span(
        "lookup_order",
        {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": "lookup_order",
            "gen_ai.tool.call.arguments": json.dumps({"order_id": "NW-1077"}),
            "gen_ai.tool.call.result": json.dumps({"status": "shipped"}),
            "gen_ai.input.messages": json.dumps(
                [
                    {
                        "role": "user",
                        "parts": [{"type": "text", "content": "Where is NW-1077?"}],
                    }
                ],
            ),
            "gen_ai.output.messages": json.dumps(
                [
                    {
                        "role": "assistant",
                        "parts": [{"type": "text", "content": "It shipped."}],
                    }
                ],
            ),
        },
    )

    [row] = TraceBuilder().build_trace_rows([span])
    [built] = row["spans"]

    assert json.loads(built["input_content"]) == {"order_id": "NW-1077"}
    assert json.loads(built["output_content"]) == {"status": "shipped"}


def test_system_instructions_leave_openinference_input_messages_as_they_are():
    span = make_span(
        "llm",
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.system_instructions": "Be brief.",
            "llm.input_messages.0.message.role": "user",
            "llm.input_messages.0.message.content": "Where is NW-1077?",
        },
    )

    [row] = TraceBuilder().build_trace_rows([span])
    [built] = row["spans"]

    messages = built["raw_data"]["attributes"]["llm"]["input_messages"]
    assert [m["message"] for m in messages] == [
        {"role": "user", "content": "Where is NW-1077?"},
    ]


def test_tool_span_keeps_an_empty_call_result():
    span = make_span(
        "cancel_order",
        {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": "cancel_order",
            "gen_ai.tool.call.result": "",
            "gen_ai.output.messages": json.dumps(
                [
                    {
                        "role": "assistant",
                        "parts": [{"type": "text", "content": "Cancelled."}],
                    }
                ],
            ),
        },
    )

    [row] = TraceBuilder().build_trace_rows([span])
    [built] = row["spans"]

    assert built["output_content"] == ""


def test_openinference_input_messages_win_over_gen_ai_input_messages():
    span = make_span(
        "llm",
        {
            "gen_ai.operation.name": "chat",
            "llm.input_messages.0.message.role": "user",
            "llm.input_messages.0.message.content": "Where is NW-1077?",
            "gen_ai.input.messages": json.dumps(
                [
                    {
                        "role": "system",
                        "parts": [{"type": "text", "content": "Be brief."}],
                    }
                ],
            ),
        },
    )

    [row] = TraceBuilder().build_trace_rows([span])
    [built] = row["spans"]

    messages = built["raw_data"]["attributes"]["llm"]["input_messages"]
    assert [m["message"] for m in messages] == [
        {"role": "user", "content": "Where is NW-1077?"},
    ]


def _build_within(spans: list[ProviderSpan], seconds: float = 5) -> list[dict]:
    """Builds rows on a daemon thread, so a builder that never returns fails the
    test instead of hanging the run."""
    result: list[list[dict]] = []
    worker = threading.Thread(
        target=lambda: result.append(TraceBuilder().build_trace_rows(spans)),
        daemon=True,
    )
    worker.start()
    worker.join(seconds)
    assert result, "build_trace_rows did not return"
    return result[0]


def test_parent_cycle_does_not_stop_the_build():
    spans = [
        make_span("agent", {"openinference.span.kind": "AGENT"}, parent_span_id="llm"),
        make_span(
            "llm",
            {"openinference.span.kind": "LLM", "input.value": "hi"},
            parent_span_id="agent",
            offset_seconds=1,
        ),
    ]

    [row] = _build_within(spans)

    assert row["span_count"] == 2


def test_span_that_is_its_own_parent_does_not_stop_the_build():
    span = make_span(
        "agent",
        {"openinference.span.kind": "AGENT"},
        parent_span_id="agent",
    )

    [row] = _build_within([span])

    assert row["span_count"] == 1


def test_traces_are_ordered_by_start_instant_across_utc_offsets():
    # 12:00 at UTC-5 is 17:00 UTC, later than 13:00 UTC, though it sorts first as text
    later = make_span("later", {}, trace_id="later")
    utc_minus_5 = timezone(timedelta(hours=-5))
    later["start_time"] = datetime(2026, 12, 1, 12, tzinfo=utc_minus_5)
    later["end_time"] = later["start_time"] + timedelta(seconds=1)
    earlier = make_span("earlier", {}, trace_id="earlier")
    earlier["start_time"] = datetime(2026, 12, 1, 13, tzinfo=timezone.utc)
    earlier["end_time"] = earlier["start_time"] + timedelta(seconds=1)

    rows = TraceBuilder().build_trace_rows([later, earlier])

    assert [row["trace_id"] for row in rows] == ["earlier", "later"]


def test_agent_span_keeps_an_empty_input_and_output():
    spans = [
        make_span(
            "agent",
            {
                "openinference.span.kind": "AGENT",
                "input.value": "",
                "output.value": "",
            },
        ),
        make_span(
            "llm",
            {
                "openinference.span.kind": "LLM",
                "input.value": "question",
                "output.value": "answer",
            },
            parent_span_id="agent",
            offset_seconds=1,
        ),
    ]

    [row] = TraceBuilder().build_trace_rows(spans)
    [agent] = [span for span in row["spans"] if span["span_id"] == "agent"]

    assert agent["input_content"] == ""
    assert agent["output_content"] == ""


def test_openinference_input_and_output_win_over_their_aliases():
    span = make_span(
        "llm",
        {
            "gen_ai.operation.name": "chat",
            "input.value": "openinference input",
            "gen_ai.prompt": "alias input",
            "output.value": "openinference output",
            "output": "alias output",
        },
    )

    [row] = TraceBuilder().build_trace_rows([span])
    [built] = row["spans"]

    assert built["input_content"] == "openinference input"
    assert built["output_content"] == "openinference output"


def test_agent_span_takes_an_empty_input_and_output_from_its_model_call():
    spans = [
        make_span("agent", {"openinference.span.kind": "AGENT"}),
        make_span(
            "llm",
            {
                "openinference.span.kind": "LLM",
                "input.value": "",
                "output.value": "",
            },
            parent_span_id="agent",
            offset_seconds=1,
        ),
    ]

    [row] = TraceBuilder().build_trace_rows(spans)
    [agent] = [span for span in row["spans"] if span["span_id"] == "agent"]

    assert agent["input_content"] == ""
    assert agent["output_content"] == ""


def test_attribute_without_a_value_is_skipped():
    span = make_span(
        "llm",
        {"openinference.span.kind": "LLM", "input.value": "question", "user.id": None},
    )

    [row] = TraceBuilder().build_trace_rows([span])
    [built] = row["spans"]

    assert built["input_content"] == "question"
    assert "user" not in built["raw_data"]["attributes"]
