import json
from pathlib import Path
from uuid import uuid4

import pytest
from datasketches import kll_floats_sketch
from duckdb import connect

from arthur_common.aggregations.functions.agentic_aggregations import (
    AgenticAnnotationCostDistributionAggregation,
    AgenticAnnotationCostSumAggregation,
    AgenticAnnotationCountAggregation,
    AgenticGuardrailSpanRuleCountAggregation,
    AgenticLLMSpanLatencyAggregation,
    AgenticLLMSpanTokenCostSumAggregation,
    AgenticSpanCountAggregation,
    AgenticSpanLatencyAggregation,
    AgenticSpanTokenCostDistributionAggregation,
    AgenticSpanTokenCostSumAggregation,
    AgenticSpanTokenCountDistributionAggregation,
    AgenticSpanTokenCountSumAggregation,
    AgenticTokenCostDistributionAggregation,
    AgenticTokenCostSumAggregation,
    AgenticTokenCountDistributionAggregation,
    AgenticTokenCountSumAggregation,
    AgenticToolSpanCountAggregation,
    AgenticTraceCountAggregation,
    AgenticTraceLatencyAggregation,
)
from arthur_common.models.metrics import DatasetReference


@pytest.fixture
def inferences_data():
    """Load test data from inferences.json"""
    test_data_path = (
        Path(__file__).parent.parent.parent
        / "test_data"
        / "agentic_trace_metadata"
        / "inferences.json"
    )
    with open(test_data_path) as f:
        data = json.load(f)
    return data["traces"]


@pytest.fixture
def agentic_metadata_conn(inferences_data):
    """Create a DuckDB connection with agentic metadata test data"""
    conn = connect(":memory:")
    dataset_ref = DatasetReference(
        dataset_name="test_agentic_metadata",
        dataset_table_name="test_metadata",
        dataset_id=uuid4(),
    )

    # Create table with the new schema
    conn.sql(
        f"""
        CREATE TABLE {dataset_ref.dataset_table_name} (
            prompt_token_count BIGINT,
            completion_token_count BIGINT,
            total_token_count BIGINT,
            prompt_token_cost DOUBLE,
            completion_token_cost DOUBLE,
            total_token_cost DOUBLE,
            trace_id VARCHAR,
            task_id UUID,
            user_id VARCHAR,
            session_id VARCHAR,
            start_time TIMESTAMP,
            end_time TIMESTAMP,
            span_count BIGINT,
            duration_ms DOUBLE,
            created_at TIMESTAMP,
            updated_at TIMESTAMP,
            input_content VARCHAR,
            output_content VARCHAR,
            annotations STRUCT(
                id UUID,
                annotation_type VARCHAR,
                trace_id VARCHAR,
                continuous_eval_id UUID,
                continuous_eval_name VARCHAR,
                eval_name VARCHAR,
                eval_version BIGINT,
                annotation_score BIGINT,
                annotation_description VARCHAR,
                input_variables STRUCT(name VARCHAR, value VARCHAR)[],
                run_status VARCHAR,
                cost DOUBLE,
                created_at TIMESTAMP,
                updated_at TIMESTAMP
            )[],
            spans STRUCT(
                prompt_token_count BIGINT,
                completion_token_count BIGINT,
                total_token_count BIGINT,
                prompt_token_cost DOUBLE,
                completion_token_cost DOUBLE,
                total_token_cost DOUBLE,
                id UUID,
                trace_id VARCHAR,
                span_id VARCHAR,
                parent_span_id VARCHAR,
                span_kind VARCHAR,
                span_name VARCHAR,
                start_time TIMESTAMP,
                end_time TIMESTAMP,
                task_id UUID,
                session_id VARCHAR,
                status_code VARCHAR,
                created_at TIMESTAMP,
                updated_at TIMESTAMP,
                raw_data JSON,
                input_content VARCHAR,
                output_content VARCHAR,
                metric_results STRUCT(
                    id UUID,
                    metric_type VARCHAR,
                    details VARCHAR,
                    prompt_tokens BIGINT,
                    completion_tokens BIGINT,
                    latency_ms BIGINT,
                    span_id UUID,
                    metric_id UUID,
                    created_at TIMESTAMP,
                    updated_at TIMESTAMP
                )[]
            )[]
        )
        """,
    )

    # Insert test data
    for trace in inferences_data:
        # Normalize annotations to ensure all fields exist
        annotations = trace.get("annotations", [])
        normalized_annotations = []
        for ann in annotations:
            normalized_ann = {
                "id": ann.get("id"),
                "annotation_type": ann.get("annotation_type"),
                "trace_id": ann.get("trace_id"),
                "continuous_eval_id": ann.get("continuous_eval_id"),
                "continuous_eval_name": ann.get("continuous_eval_name"),
                "eval_name": ann.get("eval_name"),
                "eval_version": ann.get("eval_version"),
                "annotation_score": ann.get("annotation_score"),
                "annotation_description": ann.get("annotation_description"),
                "input_variables": ann.get("input_variables", []),
                "run_status": ann.get("run_status"),
                "cost": ann.get("cost"),
                "created_at": ann.get("created_at"),
                "updated_at": ann.get("updated_at"),
            }
            normalized_annotations.append(normalized_ann)

        annotations_json = json.dumps(normalized_annotations).replace("'", "''")

        # Normalize spans to ensure all fields exist
        spans = trace.get("spans", [])
        normalized_spans = []
        for span in spans:
            # Normalize metric_results for each span
            metric_results = span.get("metric_results", [])
            normalized_metric_results = []
            for mr in metric_results:
                normalized_mr = {
                    "id": mr.get("id"),
                    "metric_type": mr.get("metric_type"),
                    "details": mr.get("details"),
                    "prompt_tokens": mr.get("prompt_tokens"),
                    "completion_tokens": mr.get("completion_tokens"),
                    "latency_ms": mr.get("latency_ms"),
                    "span_id": mr.get("span_id"),
                    "metric_id": mr.get("metric_id"),
                    "created_at": mr.get("created_at"),
                    "updated_at": mr.get("updated_at"),
                }
                normalized_metric_results.append(normalized_mr)

            normalized_span = {
                "prompt_token_count": span.get("prompt_token_count"),
                "completion_token_count": span.get("completion_token_count"),
                "total_token_count": span.get("total_token_count"),
                "prompt_token_cost": span.get("prompt_token_cost"),
                "completion_token_cost": span.get("completion_token_cost"),
                "total_token_cost": span.get("total_token_cost"),
                "id": span.get("id"),
                "trace_id": span.get("trace_id"),
                "span_id": span.get("span_id"),
                "parent_span_id": span.get("parent_span_id"),
                "span_kind": span.get("span_kind"),
                "span_name": span.get("span_name"),
                "start_time": span.get("start_time"),
                "end_time": span.get("end_time"),
                "task_id": span.get("task_id"),
                "session_id": span.get("session_id"),
                "status_code": span.get("status_code"),
                "created_at": span.get("created_at"),
                "updated_at": span.get("updated_at"),
                "raw_data": span.get("raw_data"),
                "input_content": span.get("input_content"),
                "output_content": span.get("output_content"),
                "metric_results": normalized_metric_results,
            }
            normalized_spans.append(normalized_span)

        spans_json = json.dumps(normalized_spans).replace("'", "''")

        conn.sql(
            f"""
            INSERT INTO {dataset_ref.dataset_table_name} VALUES (
                {trace.get('prompt_token_count')},
                {trace.get('completion_token_count')},
                {trace.get('total_token_count')},
                {trace.get('prompt_token_cost')},
                {trace.get('completion_token_cost')},
                {trace.get('total_token_cost')},
                '{trace.get('trace_id')}',
                '{trace.get('task_id')}',
                '{trace.get('user_id')}',
                '{trace.get('session_id')}',
                '{trace.get('start_time')}',
                '{trace.get('end_time')}',
                {trace.get('span_count')},
                {trace.get('duration_ms')},
                '{trace.get('created_at')}',
                '{trace.get('updated_at')}',
                '{trace.get('input_content', '').replace("'", "''")}',
                '{trace.get('output_content', '').replace("'", "''")}',
                '{annotations_json}'::JSON,
                '{spans_json}'::JSON
            )
            """,
        )

    return conn, dataset_ref


# Trace Count Tests
def test_trace_count(agentic_metadata_conn):
    """Test trace counting functionality"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticTraceCountAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    # Check basic structure
    assert len(metrics) == 1
    assert metrics[0].name == "trace_count"
    assert hasattr(metrics[0], "numeric_series")
    assert len(metrics[0].numeric_series) > 0

    # Sum all counts across time buckets and verify total
    total_count = 0
    for series in metrics[0].numeric_series:
        for point in series.values:
            total_count += point.value

    # Should equal the number of traces in the test data (18)
    assert total_count == 10


# Annotation Count Tests
def test_annotation_count(agentic_metadata_conn):
    """Test annotation counting functionality and dimensions"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticAnnotationCountAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    assert len(metrics) == 1
    assert metrics[0].name == "annotation_count"
    assert hasattr(metrics[0], "numeric_series")

    # Check dimensions
    metric = metrics[0]
    for series in metric.numeric_series:
        dim_names = {dim.name for dim in series.dimensions}
        expected_dims = {
            "annotation_score",
            "run_status",
            "continuous_eval_name",
            "eval_name",
            "eval_version",
            "annotation_type",
        }
        assert expected_dims.issubset(dim_names)


# Trace Latency Tests
def test_trace_latency(agentic_metadata_conn):
    """Test trace latency functionality and sketch values"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticTraceLatencyAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    # Check basic structure
    assert len(metrics) == 1
    assert metrics[0].name == "trace_latency"
    assert hasattr(metrics[0], "sketch_series")
    # Has user_id dimension, so may have multiple series
    assert len(metrics[0].sketch_series) >= 1

    # Verify sketch data is valid
    from base64 import b64decode

    for series in metrics[0].sketch_series:
        # Check that user_id dimension is present
        dim_names = {dim.name for dim in series.dimensions}
        assert "user_id" in dim_names

        assert len(series.values) > 0
        for sketch_value in series.values:
            sketch = kll_floats_sketch.deserialize(b64decode(sketch_value.value))
            # Should have data points (we have 22 traces)
            assert sketch.n > 0
            # Latencies should be positive (test data has ~1621ms to ~25104ms)
            assert sketch.get_min_value() > 0
            # Max latency should be reasonable (test data has max ~25 seconds)
            assert sketch.get_max_value() < 60000  # Less than 60 seconds


# Token Cost Sum Tests
def test_token_cost_sum(agentic_metadata_conn):
    """Test token cost sum functionality and values"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticTokenCostSumAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    # Should return 3 metrics
    assert len(metrics) == 3
    metric_names = {m.name for m in metrics}
    assert metric_names == {
        "total_token_cost_sum",
        "prompt_token_cost_sum",
        "completion_token_cost_sum",
    }

    # Verify all values are non-negative
    for metric in metrics:
        for series in metric.numeric_series:
            for point in series.values:
                # Costs should be non-negative
                assert point.value >= 0


# Token Cost Distribution Tests
def test_token_cost_distribution(agentic_metadata_conn):
    """Test token cost distribution functionality"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticTokenCostDistributionAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    # Should return 3 metrics
    assert len(metrics) == 3
    metric_names = {m.name for m in metrics}
    assert metric_names == {
        "total_token_cost_distribution",
        "prompt_token_cost_distribution",
        "completion_token_cost_distribution",
    }

    # Verify sketch contents for each metric
    from base64 import b64decode

    for metric in metrics:
        # Has user_id dimension, so may have multiple series
        assert len(metric.sketch_series) >= 1
        for series in metric.sketch_series:
            # Check that user_id dimension is present
            dim_names = {dim.name for dim in series.dimensions}
            assert "user_id" in dim_names

            assert len(series.values) > 0
            for sketch_value in series.values:
                sketch = kll_floats_sketch.deserialize(b64decode(sketch_value.value))
                # Should have data points (we have 22 traces)
                assert sketch.n > 0
                # Costs should be non-negative
                assert sketch.get_min_value() >= 0
                # Max cost should be reasonable (test data has costs < 0.02)
                assert sketch.get_max_value() < 1.0


# Token Count Sum Tests
def test_token_count_sum(agentic_metadata_conn):
    """Test token count sum functionality and values"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticTokenCountSumAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    # Should return 3 metrics
    assert len(metrics) == 3
    metric_names = {m.name for m in metrics}
    assert metric_names == {
        "total_token_count_sum",
        "prompt_token_count_sum",
        "completion_token_count_sum",
    }

    # Verify all values are non-negative
    for metric in metrics:
        for series in metric.numeric_series:
            for point in series.values:
                # Counts should be non-negative
                assert point.value >= 0


# Token Count Distribution Tests
def test_token_count_distribution(agentic_metadata_conn):
    """Test token count distribution functionality"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticTokenCountDistributionAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    # Should return 3 metrics
    assert len(metrics) == 3
    metric_names = {m.name for m in metrics}
    assert metric_names == {
        "total_token_count_distribution",
        "prompt_token_count_distribution",
        "completion_token_count_distribution",
    }

    # Verify sketch contents for each metric
    from base64 import b64decode

    for metric in metrics:
        # Has user_id dimension, so may have multiple series
        assert len(metric.sketch_series) >= 1
        for series in metric.sketch_series:
            # Check that user_id dimension is present
            dim_names = {dim.name for dim in series.dimensions}
            assert "user_id" in dim_names

            assert len(series.values) > 0
            for sketch_value in series.values:
                sketch = kll_floats_sketch.deserialize(b64decode(sketch_value.value))
                # Should have data points (we have 22 traces)
                assert sketch.n > 0
                # Token counts should be positive
                assert sketch.get_min_value() > 0
                # Max token count should be reasonable (test data has counts < 4000)
                assert sketch.get_max_value() < 10000


# Annotation Cost Sum Tests
def test_annotation_cost_sum(agentic_metadata_conn):
    """Test annotation cost sum functionality and values"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticAnnotationCostSumAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    assert len(metrics) == 1
    assert metrics[0].name == "annotation_cost_sum"
    assert hasattr(metrics[0], "numeric_series")
    # Test data has 8 annotations with cost across 2 unique dimension combinations
    # Each combination should have at least one time series
    assert len(metrics[0].numeric_series) >= 2

    # Check dimensions
    metric = metrics[0]
    for series in metric.numeric_series:
        dim_names = {dim.name for dim in series.dimensions}
        expected_dims = {
            "continuous_eval_name",
            "eval_name",
            "eval_version",
        }
        assert expected_dims.issubset(dim_names)

        # Verify all values are non-negative
        for point in series.values:
            # Costs should be non-negative
            assert point.value >= 0


# Annotation Cost Distribution Tests
def test_annotation_cost_distribution(agentic_metadata_conn):
    """Test annotation cost distribution functionality and sketch values"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticAnnotationCostDistributionAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    assert len(metrics) == 1
    assert metrics[0].name == "annotation_cost_distribution"
    assert hasattr(metrics[0], "sketch_series")
    # Test data has 8 annotations with cost across 2 unique dimension combinations:
    # 1. SQL Dialect Matcher / Postgres SQL Dialect Detector v1 (5 annotations)
    # 2. Always fail / Always Fails v1 (3 annotations)
    # So we expect exactly 2 series
    assert len(metrics[0].sketch_series) == 2

    # Verify sketches are valid
    from base64 import b64decode

    for series in metrics[0].sketch_series:
        # Check dimensions
        dim_names = {dim.name for dim in series.dimensions}
        expected_dims = {
            "continuous_eval_name",
            "eval_name",
            "eval_version",
        }
        assert expected_dims.issubset(dim_names)

        assert len(series.values) > 0
        for sketch_value in series.values:
            sketch = kll_floats_sketch.deserialize(b64decode(sketch_value.value))
            # Should have data points (annotations with cost field)
            assert sketch.n > 0
            # Costs should be non-negative (test data has small costs ~0.001)
            assert sketch.get_min_value() >= 0
            # Max annotation cost should be reasonable (test data has costs < 0.002)
            assert sketch.get_max_value() < 1.0


# Span Count Tests
def test_span_count(agentic_metadata_conn):
    """Test span counting functionality and dimensions"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticSpanCountAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    assert len(metrics) == 1
    assert metrics[0].name == "span_count"
    assert hasattr(metrics[0], "numeric_series")
    assert len(metrics[0].numeric_series) > 0

    # Check dimensions
    metric = metrics[0]
    for series in metric.numeric_series:
        dim_names = {dim.name for dim in series.dimensions}
        expected_dims = {"span_kind", "status_code"}
        assert expected_dims.issubset(dim_names)

        # Verify all counts are positive
        for point in series.values:
            assert point.value > 0


# Span Token Cost Sum Tests
def test_span_token_cost_sum(agentic_metadata_conn):
    """Test span token cost sum functionality and values"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticSpanTokenCostSumAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    # Should return 3 metrics
    assert len(metrics) == 3
    metric_names = {m.name for m in metrics}
    assert metric_names == {
        "span_total_token_cost_sum",
        "span_prompt_token_cost_sum",
        "span_completion_token_cost_sum",
    }

    # Verify all values are non-negative and check dimensions
    for metric in metrics:
        for series in metric.numeric_series:
            # Check that span_kind dimension is present
            dim_names = {dim.name for dim in series.dimensions}
            assert "span_kind" in dim_names

            for point in series.values:
                # Costs should be non-negative
                assert point.value >= 0


# Span Token Cost Distribution Tests
def test_span_token_cost_distribution(agentic_metadata_conn):
    """Test span token cost distribution functionality"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticSpanTokenCostDistributionAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    # Should return 3 metrics
    assert len(metrics) == 3
    metric_names = {m.name for m in metrics}
    assert metric_names == {
        "span_total_token_cost_distribution",
        "span_prompt_token_cost_distribution",
        "span_completion_token_cost_distribution",
    }

    # Verify sketch contents for each metric
    from base64 import b64decode

    for metric in metrics:
        # Has span_kind dimension, so may have multiple series
        assert len(metric.sketch_series) >= 1
        for series in metric.sketch_series:
            # Check that span_kind dimension is present
            dim_names = {dim.name for dim in series.dimensions}
            assert "span_kind" in dim_names

            assert len(series.values) > 0
            for sketch_value in series.values:
                sketch = kll_floats_sketch.deserialize(b64decode(sketch_value.value))
                # Should have data points
                assert sketch.n > 0
                # Costs should be non-negative
                assert sketch.get_min_value() >= 0


# Span Token Count Sum Tests
def test_span_token_count_sum(agentic_metadata_conn):
    """Test span token count sum functionality and values"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticSpanTokenCountSumAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    # Should return 3 metrics
    assert len(metrics) == 3
    metric_names = {m.name for m in metrics}
    assert metric_names == {
        "span_total_token_count_sum",
        "span_prompt_token_count_sum",
        "span_completion_token_count_sum",
    }

    # Verify all values are non-negative and check dimensions
    for metric in metrics:
        for series in metric.numeric_series:
            # Check that span_kind dimension is present
            dim_names = {dim.name for dim in series.dimensions}
            assert "span_kind" in dim_names

            for point in series.values:
                # Counts should be non-negative
                assert point.value >= 0


# Span Token Count Distribution Tests
def test_span_token_count_distribution(agentic_metadata_conn):
    """Test span token count distribution functionality"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticSpanTokenCountDistributionAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    # Should return 3 metrics
    assert len(metrics) == 3
    metric_names = {m.name for m in metrics}
    assert metric_names == {
        "span_total_token_count_distribution",
        "span_prompt_token_count_distribution",
        "span_completion_token_count_distribution",
    }

    # Verify sketch contents for each metric
    from base64 import b64decode

    for metric in metrics:
        # Has span_kind dimension, so may have multiple series
        assert len(metric.sketch_series) >= 1
        for series in metric.sketch_series:
            # Check that span_kind dimension is present
            dim_names = {dim.name for dim in series.dimensions}
            assert "span_kind" in dim_names

            assert len(series.values) > 0
            for sketch_value in series.values:
                sketch = kll_floats_sketch.deserialize(b64decode(sketch_value.value))
                # Should have data points
                assert sketch.n > 0
                # Token counts should be positive
                assert sketch.get_min_value() > 0


# Span Latency Tests
def test_span_latency(agentic_metadata_conn):
    """Test span latency functionality and sketch values"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticSpanLatencyAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    # Check basic structure
    assert len(metrics) == 1
    assert metrics[0].name == "span_latency"
    assert hasattr(metrics[0], "sketch_series")
    # Has span_kind dimension, so may have multiple series
    assert len(metrics[0].sketch_series) >= 1

    # Verify sketch data is valid
    from base64 import b64decode

    for series in metrics[0].sketch_series:
        # Check that span_kind dimension is present
        dim_names = {dim.name for dim in series.dimensions}
        assert "span_kind" in dim_names

        assert len(series.values) > 0
        for sketch_value in series.values:
            sketch = kll_floats_sketch.deserialize(b64decode(sketch_value.value))
            # Should have data points
            assert sketch.n > 0
            # Latencies should be positive
            assert sketch.get_min_value() >= 0
            # Max latency should be reasonable (spans should be shorter than traces)
            assert sketch.get_max_value() < 60000  # Less than 60 seconds


# Tool Span Count Tests
def test_tool_span_count(agentic_metadata_conn):
    """Test tool span counting functionality and dimensions"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticToolSpanCountAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    # If no tool spans in test data, function should return empty list
    if len(metrics) == 0:
        return

    assert len(metrics) == 1
    assert metrics[0].name == "tool_span_count"
    assert hasattr(metrics[0], "numeric_series")

    # Check dimensions
    metric = metrics[0]
    for series in metric.numeric_series:
        dim_names = {dim.name for dim in series.dimensions}
        expected_dims = {"status_code", "span_name"}
        assert expected_dims.issubset(dim_names)

        # Verify all counts are positive
        for point in series.values:
            assert point.value > 0


def test_guardrail_span_counts_counts_rule_results_by_side():
    conn = connect(":memory:")
    dataset_ref = DatasetReference(
        dataset_name="guardrail_traces",
        dataset_table_name="guardrail_traces",
        dataset_id=uuid4(),
    )
    conn.sql(
        f"""
        CREATE TABLE {dataset_ref.dataset_table_name} (
            user_id VARCHAR,
            start_time TIMESTAMP,
            spans STRUCT(span_kind VARCHAR, span_name VARCHAR, output_content VARCHAR)[]
        )
        """,
    )

    def guardrail(name: str, *results: tuple[str, str, str]) -> dict:
        rule_results = [
            {"name": rule_name, "rule_type": rule_type, "result": result}
            for rule_name, rule_type, result in results
        ]
        return {
            "span_kind": "GUARDRAIL",
            "span_name": name,
            "output_content": json.dumps({"blocked": True, "rule_results": rule_results}),
        }

    spans = [
        guardrail(
            "guardrail.validate_prompt",
            ("Prompt Injection", "PromptInjectionRule", "Fail"),
            ("PII", "PIIDataRule", "Pass"),
        ),
        guardrail("guardrail.validate_response", ("Toxicity", "ToxicityRule", "Fail")),
        {"span_kind": "LLM", "span_name": "call_llm", "output_content": "It shipped."},
    ]
    conn.execute(
        f"INSERT INTO {dataset_ref.dataset_table_name} VALUES (?, ?, ?)",
        ["user-1", "2026-12-14 12:01:00", spans],
    )

    metrics = AgenticGuardrailSpanRuleCountAggregation().aggregate(conn, dataset_ref)

    assert len(metrics) == 1
    assert metrics[0].name == "guardrail_span_counts"
    counts = {}
    for series in metrics[0].numeric_series:
        dims = {d.name: d.value for d in series.dimensions}
        key = (dims["location"], dims["rule_type"], dims["result"], dims["name"])
        counts[key] = sum(point.value for point in series.values)
    assert counts == {
        ("prompt", "PromptInjectionRule", "Fail", "Prompt Injection"): 1,
        ("prompt", "PIIDataRule", "Pass", "PII"): 1,
        ("response", "ToxicityRule", "Fail", "Toxicity"): 1,
    }


# LLM Span Latency Tests
def test_llm_span_latency(agentic_metadata_conn):
    """Test LLM span latency functionality and sketch values"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticLLMSpanLatencyAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    # If no LLM spans in test data, function should return empty list
    if len(metrics) == 0:
        return

    # Check basic structure
    assert len(metrics) == 1
    assert metrics[0].name == "llm_span_latency"
    assert hasattr(metrics[0], "sketch_series")
    assert len(metrics[0].sketch_series) >= 1

    # Verify sketch data is valid
    from base64 import b64decode

    for series in metrics[0].sketch_series:
        # Check that provider and model_name dimensions are present
        dim_names = {dim.name for dim in series.dimensions}
        expected_dims = {"provider", "model_name"}
        assert expected_dims.issubset(dim_names)

        assert len(series.values) > 0
        for sketch_value in series.values:
            sketch = kll_floats_sketch.deserialize(b64decode(sketch_value.value))
            # Should have data points
            assert sketch.n > 0
            # Latencies should be non-negative
            assert sketch.get_min_value() >= 0
            # Max latency should be reasonable
            assert sketch.get_max_value() < 60000  # Less than 60 seconds


# LLM Span Token Cost Sum Tests
def test_llm_span_token_cost_sum(agentic_metadata_conn):
    """Test LLM span token cost sum functionality and values"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticLLMSpanTokenCostSumAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    # If no LLM spans in test data, function should return empty list
    if len(metrics) == 0:
        return

    # Should return 3 metrics
    assert len(metrics) == 3
    metric_names = {m.name for m in metrics}
    assert metric_names == {
        "llm_span_total_token_cost_sum",
        "llm_span_prompt_token_cost_sum",
        "llm_span_completion_token_cost_sum",
    }

    # Verify all values are non-negative and check dimensions
    for metric in metrics:
        for series in metric.numeric_series:
            # Check that provider and model_name dimensions are present
            dim_names = {dim.name for dim in series.dimensions}
            expected_dims = {"provider", "model_name"}
            assert expected_dims.issubset(dim_names)

            for point in series.values:
                # Costs should be non-negative
                assert point.value >= 0


# User ID Grouping Tests
def test_trace_count_user_id_grouping(agentic_metadata_conn):
    """Test that trace count is properly grouped by user_id"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticTraceCountAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    assert len(metrics) == 1
    metric = metrics[0]
    assert metric.name == "trace_count"

    # Verify user_id dimension is present in all series
    user_ids_found = set()
    total_count = 0
    for series in metric.numeric_series:
        dim_names = {dim.name for dim in series.dimensions}
        assert "user_id" in dim_names

        # Extract user_id value from dimensions
        user_id_dim = next(dim for dim in series.dimensions if dim.name == "user_id")
        user_ids_found.add(user_id_dim.value)

        # Sum counts for this user_id
        series_count = sum(point.value for point in series.values)
        total_count += series_count

    # Should have multiple user_ids (including None)
    assert len(user_ids_found) >= 1
    # Total count should equal number of traces (10)
    assert total_count == 10


def test_token_cost_sum_user_id_grouping(agentic_metadata_conn):
    """Test that token cost sum is properly grouped by user_id"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticTokenCostSumAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    assert len(metrics) == 3

    # Verify each metric has user_id dimension
    for metric in metrics:
        user_ids_found = set()
        for series in metric.numeric_series:
            dim_names = {dim.name for dim in series.dimensions}
            assert "user_id" in dim_names

            # Extract user_id value from dimensions
            user_id_dim = next(
                dim for dim in series.dimensions if dim.name == "user_id"
            )
            user_ids_found.add(user_id_dim.value)

            # Verify all values are non-negative
            for point in series.values:
                assert point.value >= 0

        # Should have at least one user_id
        assert len(user_ids_found) >= 1


def test_annotation_count_user_id_grouping(agentic_metadata_conn):
    """Test that annotation count is properly grouped by user_id"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticAnnotationCountAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    if len(metrics) == 0:
        return

    assert len(metrics) == 1
    metric = metrics[0]

    # Verify user_id dimension is present in all series
    user_ids_found = set()
    for series in metric.numeric_series:
        dim_names = {dim.name for dim in series.dimensions}
        assert "user_id" in dim_names

        # Extract user_id value from dimensions
        user_id_dim = next(dim for dim in series.dimensions if dim.name == "user_id")
        user_ids_found.add(user_id_dim.value)

        # Verify all counts are positive
        for point in series.values:
            assert point.value > 0

    # Should have at least one user_id
    assert len(user_ids_found) >= 1


def test_span_count_user_id_grouping(agentic_metadata_conn):
    """Test that span count is properly grouped by user_id"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticSpanCountAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    if len(metrics) == 0:
        return

    assert len(metrics) == 1
    metric = metrics[0]

    # Verify user_id dimension is present in all series
    user_ids_found = set()
    for series in metric.numeric_series:
        dim_names = {dim.name for dim in series.dimensions}
        assert "user_id" in dim_names

        # Extract user_id value from dimensions
        user_id_dim = next(dim for dim in series.dimensions if dim.name == "user_id")
        user_ids_found.add(user_id_dim.value)

        # Verify all counts are positive
        for point in series.values:
            assert point.value > 0

    # Should have at least one user_id
    assert len(user_ids_found) >= 1


def test_trace_latency_user_id_grouping(agentic_metadata_conn):
    """Test that trace latency is properly grouped by user_id"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticTraceLatencyAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    assert len(metrics) == 1
    metric = metrics[0]

    # Verify user_id dimension is present in all series
    user_ids_found = set()
    from base64 import b64decode

    for series in metric.sketch_series:
        dim_names = {dim.name for dim in series.dimensions}
        assert "user_id" in dim_names

        # Extract user_id value from dimensions
        user_id_dim = next(dim for dim in series.dimensions if dim.name == "user_id")
        user_ids_found.add(user_id_dim.value)

        # Verify sketch data is valid
        assert len(series.values) > 0
        for sketch_value in series.values:
            sketch = kll_floats_sketch.deserialize(b64decode(sketch_value.value))
            assert sketch.n > 0
            assert sketch.get_min_value() > 0

    # Should have at least one user_id
    assert len(user_ids_found) >= 1


def test_token_cost_distribution_user_id_grouping(agentic_metadata_conn):
    """Test that token cost distribution is properly grouped by user_id"""
    conn, dataset_ref = agentic_metadata_conn
    aggregation = AgenticTokenCostDistributionAggregation()
    metrics = aggregation.aggregate(conn, dataset_ref)

    assert len(metrics) == 3

    # Verify each metric has user_id dimension
    from base64 import b64decode

    for metric in metrics:
        user_ids_found = set()
        for series in metric.sketch_series:
            dim_names = {dim.name for dim in series.dimensions}
            assert "user_id" in dim_names

            # Extract user_id value from dimensions
            user_id_dim = next(
                dim for dim in series.dimensions if dim.name == "user_id"
            )
            user_ids_found.add(user_id_dim.value)

            # Verify sketch data is valid
            assert len(series.values) > 0
            for sketch_value in series.values:
                sketch = kll_floats_sketch.deserialize(b64decode(sketch_value.value))
                assert sketch.n > 0
                assert sketch.get_min_value() >= 0

        # Should have at least one user_id
        assert len(user_ids_found) >= 1
