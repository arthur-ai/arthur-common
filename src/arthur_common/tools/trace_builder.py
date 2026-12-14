"""
Builds AGENTIC_TRACE_SCHEMA rows from spans read from a trace provider.

Each span goes through the same steps the GenAI Engine applies at ingest: OTel GenAI
attributes are converted to OpenInference, attributes are normalized to a nested
structure, and token counts and costs are extracted. Spans are then rolled up into
one row per trace, the way the GenAI Engine builds its trace metadata. Rows have the
JSON shape the GenAI Engine's trace API returns, so connectors that read a provider
return the same rows as the engine-internal connector.
"""

import uuid
from collections import defaultdict
from datetime import datetime
from typing import Any, Optional, TypedDict

from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GEN_AI_CONVERSATION_ID,
)

from arthur_common.models.response_schemas import SpanWithMetricsResponse
from arthur_common.tools.otel_conversion import OtelConversionService
from arthur_common.tools.span_normalization import SpanNormalizationService
from arthur_common.tools.token_count import TOKEN_COST_FIELDS, safe_add
from arthur_common.tools.trace_utils import (
    clean_status_code,
    extract_token_cost_from_span,
    get_nested_value,
    value_to_string,
)

GEN_AI_ATTRIBUTE_PREFIX = "gen_ai."


class ProviderSpan(TypedDict):
    """A span as read from a trace provider, before normalization.

    attributes is a flat dict keyed by dotted attribute names, in OpenInference or
    OTel GenAI semantic conventions.
    """

    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    name: Optional[str]
    start_time: datetime
    end_time: datetime
    status_code: str
    attributes: dict[str, Any]


class TraceBuilder:
    """Turns provider spans into AGENTIC_TRACE_SCHEMA rows."""

    def __init__(self) -> None:
        self.otel_converter = OtelConversionService()
        self.normalizer = SpanNormalizationService()

    def build_trace_rows(
        self,
        spans: list[ProviderSpan],
        task_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Returns one row per trace, ordered by trace start time."""
        converted = [
            ProviderSpan(**{**span, "attributes": self._to_openinference(span)})
            for span in spans
        ]
        self._fill_agent_content(converted)
        spans_by_trace: dict[str, list[SpanWithMetricsResponse]] = defaultdict(list)
        for span in converted:
            built = self._build_span(span, task_id)
            spans_by_trace[built.trace_id].append(built)

        rows = [
            self._build_trace(trace_id, trace_spans, task_id)
            for trace_id, trace_spans in spans_by_trace.items()
        ]
        # By instant, not by the ISO text, which orders differently across UTC offsets
        return sorted(rows, key=lambda row: datetime.fromisoformat(row["start_time"]))

    def _build_span(
        self,
        span: ProviderSpan,
        task_id: Optional[str],
    ) -> SpanWithMetricsResponse:
        attributes = span["attributes"]
        raw_data = self.normalizer.normalize_span_to_nested_dict(
            {
                "trace_id": span["trace_id"],
                "span_id": span["span_id"],
                "parent_span_id": span["parent_span_id"],
                "name": span["name"],
                "start_time": span["start_time"].isoformat(),
                "end_time": span["end_time"].isoformat(),
                "status": {"code": span["status_code"]},
                "attributes": self._to_otel_attributes(attributes),
            },
        )
        nested_attributes = raw_data.get("attributes", {})

        span_kind = value_to_string(
            get_nested_value(
                nested_attributes,
                SpanAttributes.OPENINFERENCE_SPAN_KIND,
            ),
        )
        token_data = extract_token_cost_from_span(raw_data, span_kind)

        return SpanWithMetricsResponse(
            id=str(
                uuid.uuid5(uuid.NAMESPACE_URL, f"{span['trace_id']}/{span['span_id']}"),
            ),
            trace_id=span["trace_id"],
            span_id=span["span_id"],
            parent_span_id=span["parent_span_id"],
            span_kind=span_kind,
            span_name=span["name"],
            start_time=span["start_time"],
            end_time=span["end_time"],
            task_id=task_id,
            # OpenInference's session, else the OTel GenAI conversation
            session_id=value_to_string(
                get_nested_value(nested_attributes, SpanAttributes.SESSION_ID),
            )
            or value_to_string(
                get_nested_value(nested_attributes, GEN_AI_CONVERSATION_ID),
            ),
            user_id=value_to_string(
                get_nested_value(nested_attributes, SpanAttributes.USER_ID),
            ),
            status_code=clean_status_code(span["status_code"]),
            created_at=span["start_time"],
            updated_at=span["end_time"],
            raw_data=raw_data,
            input_content=value_to_string(
                get_nested_value(nested_attributes, SpanAttributes.INPUT_VALUE),
            ),
            output_content=value_to_string(
                get_nested_value(nested_attributes, SpanAttributes.OUTPUT_VALUE),
            ),
            **token_data.model_dump(),
        )

    def _to_openinference(self, span: ProviderSpan) -> dict[str, Any]:
        attributes = dict(span["attributes"])
        if SpanAttributes.OPENINFERENCE_SPAN_KIND not in attributes and any(
            key.startswith(GEN_AI_ATTRIBUTE_PREFIX) for key in attributes
        ):
            attributes = self.otel_converter.convert_otel_span_to_openinference(
                {"attributes": attributes},
            )["attributes"]
        return attributes

    def _fill_agent_content(self, spans: list[ProviderSpan]) -> None:
        """Gives an agent span without input or output its first model call's input
        and its last model call's output."""
        children: dict[tuple[str, Optional[str]], list[ProviderSpan]] = defaultdict(
            list,
        )
        for span in spans:
            children[(span["trace_id"], span["parent_span_id"])].append(span)

        for span in spans:
            attributes = span["attributes"]
            if (
                attributes.get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
                != OpenInferenceSpanKindValues.AGENT.value
            ):
                continue
            descendants = []
            # Spans already walked, so a parent cycle or a span that is its own
            # parent ends the walk
            seen = {span["span_id"]}
            pending = list(children[(span["trace_id"], span["span_id"])])
            while pending:
                child = pending.pop()
                if child["span_id"] in seen:
                    continue
                seen.add(child["span_id"])
                descendants.append(child)
                pending += children[(child["trace_id"], child["span_id"])]
            model_calls = sorted(
                (
                    child
                    for child in descendants
                    if child["attributes"].get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
                    == OpenInferenceSpanKindValues.LLM.value
                ),
                key=lambda child: child["start_time"],
            )
            if not model_calls:
                continue
            for value_key, mime_key, model_call in (
                (
                    SpanAttributes.INPUT_VALUE,
                    SpanAttributes.INPUT_MIME_TYPE,
                    model_calls[0],
                ),
                (
                    SpanAttributes.OUTPUT_VALUE,
                    SpanAttributes.OUTPUT_MIME_TYPE,
                    model_calls[-1],
                ),
            ):
                value = model_call["attributes"].get(value_key)
                # An empty value the span supplied is kept; only a missing one is
                # filled, with the model call's value even when it is empty
                if value is not None and attributes.get(value_key) is None:
                    attributes[value_key] = value
                    if model_call["attributes"].get(mime_key):
                        attributes[mime_key] = model_call["attributes"][mime_key]

    def _build_trace(
        self,
        trace_id: str,
        spans: list[SpanWithMetricsResponse],
        task_id: Optional[str],
    ) -> dict[str, Any]:
        start_time = min(span.start_time for span in spans)
        end_time = max(span.end_time for span in spans)

        # Input and output come from the earliest root span, as in the GenAI Engine
        root_spans = [span for span in spans if not span.parent_span_id]
        earliest_root = min(root_spans, key=lambda span: span.start_time, default=None)

        totals: dict[str, Any] = {field: None for field in TOKEN_COST_FIELDS}
        for span in spans:
            for field in TOKEN_COST_FIELDS:
                totals[field] = safe_add(totals[field], getattr(span, field))

        trace = {
            "trace_id": trace_id,
            "task_id": task_id,
            "user_id": next((span.user_id for span in spans if span.user_id), None),
            "session_id": next(
                (span.session_id for span in spans if span.session_id),
                None,
            ),
            "start_time": start_time,
            "end_time": end_time,
            "span_count": len(spans),
            # Bytes are counted on the GenAI Engine's ingest endpoints only
            "ingest_bytes": None,
            "duration_ms": (end_time - start_time).total_seconds() * 1000,
            "created_at": start_time,
            "updated_at": end_time,
            "input_content": earliest_root.input_content if earliest_root else None,
            "output_content": earliest_root.output_content if earliest_root else None,
            "annotations": [],
            "spans": [span.model_dump(mode="json") for span in spans],
            **totals,
        }
        for field in ("start_time", "end_time", "created_at", "updated_at"):
            trace[field] = trace[field].isoformat()
        return trace

    def _to_otel_attributes(self, attributes: dict[str, Any]) -> list[dict[str, Any]]:
        """Wraps flat attributes in the OTel key/value format, so the normalizer
        coerces each value to the type its semantic convention expects."""
        otel_attributes = []
        for key, value in attributes.items():
            # An attribute without a value has nothing to convert
            if value is None:
                continue
            if isinstance(value, bool):
                otel_value: Any = {"boolValue": value}
            elif isinstance(value, int):
                otel_value = {"intValue": value}
            elif isinstance(value, float):
                otel_value = {"doubleValue": value}
            elif isinstance(value, str):
                otel_value = {"stringValue": value}
            elif isinstance(value, list):
                otel_value = {"arrayValue": value}
            else:
                otel_value = value
            otel_attributes.append({"key": key, "value": otel_value})
        return otel_attributes
