import json

from arthur_common.tools.span_normalization import SpanNormalizationService
from arthur_common.tools.span_semantic_conventions import SpanSemanticConventions


def normalize(attributes) -> dict:
    span = {"name": "span", "attributes": attributes}
    return SpanNormalizationService().normalize_span_to_nested_dict(span)["attributes"]


def test_attribute_key_with_a_slash_is_kept():
    attributes = normalize({"/http/method": "GET", "llm.model_name": "gpt-4o"})

    assert attributes["/http/method"] == "GET"
    assert attributes["llm"] == {"model_name": "gpt-4o"}


def test_dotted_keys_inside_a_json_value_are_kept():
    attributes = normalize({"metadata": json.dumps({"user.tier": "gold"})})

    assert attributes["metadata"] == {"user.tier": "gold"}


def test_numeric_keys_inside_a_json_value_stay_a_dict():
    attributes = normalize({"metadata": json.dumps({"2025": "value"})})

    assert attributes["metadata"] == {"2025": "value"}


def test_empty_json_object_stays_a_dict():
    attributes = normalize({"metadata": json.dumps({"filters": {}})})

    assert attributes["metadata"] == {"filters": {}}


def test_indexed_attributes_become_lists():
    attributes = normalize(
        {
            "llm.input_messages.1.message.content": "second",
            "llm.input_messages.0.message.content": "first",
        },
    )

    assert attributes["llm"]["input_messages"] == [
        {"message": {"content": "first"}},
        {"message": {"content": "second"}},
    ]


def test_otel_array_and_key_value_list_values_are_decoded():
    attributes = normalize(
        [
            {
                "key": "tags",
                "value": {
                    "arrayValue": {
                        "values": [{"stringValue": "a"}, {"intValue": "2"}],
                    },
                },
            },
            {
                "key": "labels",
                "value": {
                    "kvlistValue": {
                        "values": [
                            {"key": "team", "value": {"stringValue": "search"}},
                            {
                                "key": "ids",
                                "value": {
                                    "arrayValue": {"values": [{"intValue": "7"}]},
                                },
                            },
                        ],
                    },
                },
            },
        ],
    )

    assert attributes["tags"] == ["a", 2]
    assert attributes["labels"] == {"team": "search", "ids": [7]}


def test_key_merely_ending_in_arguments_is_not_json():
    assert not SpanSemanticConventions.should_deserialize_as_json("request.arguments")
    assert SpanSemanticConventions.get_expected_type("request.arguments") == "unknown"


def test_a_decoded_json_payload_is_kept_as_it_is():
    attributes = normalize(
        {
            "metadata": json.dumps({"metadata": "123"}),
            "llm.invocation_parameters": json.dumps({"metadata": '{"x": 1}'}),
        },
    )

    assert attributes["metadata"] == {"metadata": "123"}
    assert attributes["llm"]["invocation_parameters"] == {"metadata": '{"x": 1}'}


def test_dotted_keys_inside_an_otel_json_value_are_kept():
    attributes = normalize(
        [
            {
                "key": "metadata",
                "value": {"stringValue": json.dumps({"user.tier": "gold"})},
            },
        ],
    )

    assert attributes["metadata"] == {"user.tier": "gold"}


def test_a_decoded_json_string_is_kept_as_it_is():
    attributes = normalize({"metadata": json.dumps("123")})

    assert attributes["metadata"] == "123"


def test_an_otel_json_value_is_decoded_once():
    attributes = normalize(
        [
            {"key": "metadata", "value": {"stringValue": json.dumps("123")}},
            {
                "key": "llm.invocation_parameters",
                "value": {"stringValue": json.dumps({"temperature": 0.5})},
            },
        ],
    )

    assert attributes["metadata"] == "123"
    assert attributes["llm"]["invocation_parameters"] == {"temperature": 0.5}
