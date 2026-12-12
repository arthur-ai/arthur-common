"""
Trace utility functions.

Pure helpers for span processing, shared by every component that turns spans into
trace rows. Token and cost logic matches the GenAI Engine's, except that a count
the span does not report and that cannot be computed is None (not available),
never 0.
"""

import json
from typing import Any, Optional

from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes

from arthur_common.models.response_schemas import TokenCountCostSchema
from arthur_common.tools.llm_cost import compute_cost_from_tokens
from arthur_common.tools.token_count import count_tokens_from_messages

SPAN_KIND_LLM = OpenInferenceSpanKindValues.LLM.value


def value_dict_to_value(value: dict[str, Any]) -> str | int | float | bool | Any:
    """
    Convert a OpenTelemetry-standard value dictionary from string to a value
    """
    if "stringValue" in value:
        return value["stringValue"]
    elif "intValue" in value:
        return int(value["intValue"])
    elif "doubleValue" in value:
        return float(value["doubleValue"])
    elif "boolValue" in value:
        return bool(value["boolValue"])
    else:
        return value


def clean_status_code(status_code: str) -> str:
    """
    Clean a status code string by converting to OTEL Semantic Conventions format.
    """
    if status_code == "STATUS_CODE_OK":
        return "Ok"
    elif status_code == "STATUS_CODE_ERROR":
        return "Error"
    elif status_code == "STATUS_CODE_UNSET":
        return "Unset"
    else:
        return status_code


def get_nested_value(
    obj: dict[str, Any],
    path: str,
    default: Optional[Any] = None,
) -> Any:
    """
    Safely navigate nested dictionary structure using dot-separated path.

    Examples:
        get_nested_value({"a": {"b": 1}}, "a.b") -> 1
        get_nested_value({"a": {"b": 1}}, "a.c", default=0) -> 0
        get_nested_value({"a": [{"b": 1}, {"b": 2}]}, "a.0.b") -> 1
    """
    if not isinstance(obj, dict):
        return default

    keys = path.split(".")
    current: Any = obj

    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        elif isinstance(current, list):
            # Try to parse key as integer index
            try:
                index = int(key)
            except ValueError:
                return default

            if -len(current) <= index < len(current):
                current = current[index]
            else:
                return default
        else:
            return default

    return current


def value_to_string(value: Any) -> Optional[str]:
    """Convert a value to string, handling dicts/lists by JSON serialization."""
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def extract_token_cost_from_span(
    span_raw_data: dict[str, Any],
    span_kind: str | None = None,
) -> TokenCountCostSchema:
    """
    Extract token counts and costs from the attributes of a normalized span.
    Calculates missing token counts and costs from message content when needed.
    A count that is neither reported nor computable is None, never 0.
    """
    if span_kind != SPAN_KIND_LLM:
        return TokenCountCostSchema()

    attributes = span_raw_data.get("attributes", {})

    prompt_tokens = get_nested_value(attributes, SpanAttributes.LLM_TOKEN_COUNT_PROMPT)
    completion_tokens = get_nested_value(
        attributes,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION,
    )
    total_tokens = get_nested_value(attributes, SpanAttributes.LLM_TOKEN_COUNT_TOTAL)

    # Cache token counts (subset of prompt tokens) for discounted pricing
    cache_read_tokens = get_nested_value(
        attributes,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ,
    )
    cache_creation_tokens = get_nested_value(
        attributes,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE,
    )

    prompt_cost = get_nested_value(attributes, SpanAttributes.LLM_COST_PROMPT)
    completion_cost = get_nested_value(attributes, SpanAttributes.LLM_COST_COMPLETION)
    total_cost = get_nested_value(attributes, SpanAttributes.LLM_COST_TOTAL)

    model_name = get_nested_value(attributes, SpanAttributes.LLM_MODEL_NAME)

    # Track if we computed any token counts (to ensure total is recalculated)
    computed_tokens = False

    if prompt_tokens is None:
        input_messages = get_nested_value(
            attributes,
            SpanAttributes.LLM_INPUT_MESSAGES,
            default=[],
        )
        if input_messages:
            prompt_tokens = count_tokens_from_messages(input_messages, model_name)
            computed_tokens = True

    if completion_tokens is None:
        output_messages = get_nested_value(
            attributes,
            SpanAttributes.LLM_OUTPUT_MESSAGES,
            default=[],
        )
        if output_messages:
            completion_tokens = count_tokens_from_messages(output_messages, model_name)
            computed_tokens = True

    has_tokens = bool(prompt_tokens) or bool(completion_tokens)

    # Calculate a missing side's cost. Zero tokens cost nothing whatever the model,
    # so a call that produced no completion still gets a total; pricing tokens needs
    # the model.
    if prompt_cost is None and prompt_tokens is not None and has_tokens:
        if not prompt_tokens:
            prompt_cost = 0.0
        elif model_name:
            prompt_cost = compute_cost_from_tokens(
                model_name,
                input_tokens=prompt_tokens,
                cache_read_input_tokens=cache_read_tokens or 0,
                cache_creation_input_tokens=cache_creation_tokens or 0,
            )

    if completion_cost is None and completion_tokens is not None and has_tokens:
        if not completion_tokens:
            completion_cost = 0.0
        elif model_name:
            completion_cost = compute_cost_from_tokens(
                model_name,
                output_tokens=completion_tokens,
            )

    # Recalculate the total if we computed any tokens, or if it is missing
    if computed_tokens or total_tokens is None:
        if prompt_tokens is not None and completion_tokens is not None:
            total_tokens = prompt_tokens + completion_tokens

    if total_cost is None and prompt_cost is not None and completion_cost is not None:
        total_cost = prompt_cost + completion_cost

    # Tokens with no price: the model is missing or unknown to litellm, so the
    # cost is unknown rather than a real $0.
    is_unpriced = (has_tokens or bool(total_tokens)) and total_cost is None

    return TokenCountCostSchema(
        prompt_token_count=prompt_tokens,
        completion_token_count=completion_tokens,
        total_token_count=total_tokens,
        prompt_token_cost=prompt_cost,
        completion_token_cost=completion_cost,
        total_token_cost=total_cost,
        unpriced_span_count=int(is_unpriced),
    )
