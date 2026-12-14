import json

from arthur_common.tools.otel_conversion import OtelConversionService


def convert(attributes: dict) -> dict:
    return OtelConversionService().convert_otel_span_to_openinference(
        {"attributes": attributes},
    )["attributes"]


IMAGE_ONLY_MESSAGES = json.dumps(
    [
        {
            "role": "user",
            "parts": [{"type": "uri", "uri": "https://example.com/cat.png"}],
        },
    ],
)


def test_input_messages_with_a_part_not_converted_are_kept():
    attributes = convert(
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.system_instructions": "Be brief.",
            "gen_ai.input.messages": IMAGE_ONLY_MESSAGES,
        },
    )

    assert attributes["gen_ai.input.messages"] == IMAGE_ONLY_MESSAGES
    assert attributes["gen_ai.system_instructions"] == "Be brief."
    assert attributes["llm.input_messages.1.message.role"] == "user"


def test_output_messages_with_a_part_not_converted_are_kept():
    attributes = convert(
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.output.messages": IMAGE_ONLY_MESSAGES,
        },
    )

    assert attributes["gen_ai.output.messages"] == IMAGE_ONLY_MESSAGES
    assert attributes["llm.output_messages.0.message.role"] == "user"


def test_fully_converted_messages_are_consumed():
    attributes = convert(
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.system_instructions": "Be brief.",
            "gen_ai.input.messages": json.dumps(
                [{"role": "user", "parts": [{"type": "text", "content": "Hi"}]}],
            ),
            "gen_ai.output.messages": json.dumps(
                [{"role": "assistant", "parts": [{"type": "text", "content": "Hey"}]}],
            ),
        },
    )

    assert "gen_ai.input.messages" not in attributes
    assert "gen_ai.system_instructions" not in attributes
    assert "gen_ai.output.messages" not in attributes
    assert (
        attributes["llm.input_messages.1.message.contents.0.message_content.text"]
        == "Hi"
    )


def test_each_tool_call_response_is_its_own_message():
    attributes = convert(
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.input.messages": json.dumps(
                [
                    {
                        "role": "tool",
                        "parts": [
                            {"type": "tool_call_response", "id": "a", "response": "1"},
                            {"type": "tool_call_response", "id": "b", "response": "2"},
                        ],
                    },
                    {"role": "user", "parts": [{"type": "text", "content": "Next"}]},
                ],
            ),
        },
    )

    messages = [
        {
            "role": attributes.get(f"llm.input_messages.{index}.message.role"),
            "id": attributes.get(f"llm.input_messages.{index}.message.tool_call_id"),
            "text": attributes.get(
                f"llm.input_messages.{index}.message.contents.0.message_content.text",
            ),
        }
        for index in range(3)
    ]
    assert messages == [
        {"role": "tool", "id": "a", "text": "1"},
        {"role": "tool", "id": "b", "text": "2"},
        {"role": "user", "id": None, "text": "Next"},
    ]
    assert "llm.input_messages.0.message.contents.1.message_content.text" not in (
        attributes
    )
