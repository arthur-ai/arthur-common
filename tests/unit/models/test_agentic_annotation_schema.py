from arthur_common.models.response_schemas import AgenticAnnotationResponse
from arthur_common.models.schema_definitions import (
    AGENTIC_TRACE_SCHEMA,
    DatasetListType,
    DatasetObjectType,
    DatasetScalarType,
    DType,
)


def _annotation_fields() -> dict:
    columns = {column.source_name: column for column in AGENTIC_TRACE_SCHEMA().columns}
    annotations = columns["annotations"].definition
    assert isinstance(annotations, DatasetListType)
    assert isinstance(annotations.items, DatasetObjectType)
    return annotations.items.object


def test_agentic_trace_schema_stores_every_annotation_response_field():
    # The ML Engine only loads the fields a dataset's schema lists, so a response
    # field missing here never reaches the platform.
    assert set(_annotation_fields()) == set(AgenticAnnotationResponse.model_fields)


def test_annotation_eval_type_is_stored_as_a_string():
    eval_type = _annotation_fields()["eval_type"]
    assert isinstance(eval_type, DatasetScalarType)
    assert eval_type.dtype == DType.STRING
