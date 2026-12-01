from typing import Optional

from arthur_common.models.enums import DatasetKind, MLTaskType, ModelProblemType

# Datasets backed by a genai engine task rather than a customer connector.
TASK_DATASET_KINDS = frozenset({DatasetKind.TRACES, DatasetKind.GUARDRAILS})

_SPLIT_BY_PROBLEM_TYPE: dict[
    ModelProblemType,
    tuple[DatasetKind, Optional[MLTaskType]],
] = {
    ModelProblemType.REGRESSION: (DatasetKind.TABULAR, MLTaskType.REGRESSION),
    ModelProblemType.BINARY_CLASSIFICATION: (
        DatasetKind.TABULAR,
        MLTaskType.BINARY_CLASSIFICATION,
    ),
    ModelProblemType.MULTICLASS_CLASSIFICATION: (
        DatasetKind.TABULAR,
        MLTaskType.MULTICLASS_CLASSIFICATION,
    ),
    ModelProblemType.CUSTOM: (DatasetKind.TABULAR, None),
    ModelProblemType.AGENTIC_TRACE: (DatasetKind.TRACES, None),
    ModelProblemType.ARTHUR_SHIELD: (DatasetKind.GUARDRAILS, None),
}

_PROBLEM_TYPE_BY_SPLIT = {
    split: problem_type for problem_type, split in _SPLIT_BY_PROBLEM_TYPE.items()
}


def split_model_problem_type(
    model_problem_type: ModelProblemType,
) -> tuple[DatasetKind, Optional[MLTaskType]]:
    return _SPLIT_BY_PROBLEM_TYPE[ModelProblemType(model_problem_type)]


def to_model_problem_type(
    kind: DatasetKind,
    ml_task_type: Optional[MLTaskType],
) -> ModelProblemType:
    validate_kind_and_task(kind, ml_task_type)
    return _PROBLEM_TYPE_BY_SPLIT[(DatasetKind(kind), ml_task_type)]


def validate_kind_and_task(
    kind: DatasetKind,
    ml_task_type: Optional[MLTaskType],
) -> None:
    if ml_task_type is not None and kind != DatasetKind.TABULAR:
        raise ValueError(
            f"ml_task_type applies only to {DatasetKind.TABULAR} datasets, "
            f"not {kind}.",
        )


def is_task_dataset_kind(kind: DatasetKind) -> bool:
    return kind in TASK_DATASET_KINDS


def resolve_dataset_parameter_constraint(
    model_problem_type: Optional[ModelProblemType],
    dataset_kind: Optional[DatasetKind],
    ml_task_type: Optional[MLTaskType],
) -> tuple[Optional[ModelProblemType], Optional[DatasetKind], Optional[MLTaskType]]:
    """Normalise an aggregation dataset parameter's constraint so the legacy
    `model_problem_type` and the `dataset_kind` / `ml_task_type` pair agree.

    Unlike on a dataset, an unset field here means "any". So a tabular
    constraint with no task has no legacy equivalent and leaves
    `model_problem_type` unset.
    """
    if model_problem_type is not None:
        kind, task = split_model_problem_type(model_problem_type)
        if (dataset_kind is not None and dataset_kind != kind) or (
            ml_task_type is not None and ml_task_type != task
        ):
            raise ValueError(
                f"model_problem_type {model_problem_type} conflicts with "
                f"dataset_kind {dataset_kind} and ml_task_type {ml_task_type}.",
            )
        return ModelProblemType(model_problem_type), kind, task

    if dataset_kind is None and ml_task_type is None:
        return None, None, None

    kind = (
        DatasetKind(dataset_kind) if dataset_kind is not None else DatasetKind.TABULAR
    )
    validate_kind_and_task(kind, ml_task_type)
    if kind == DatasetKind.TABULAR and ml_task_type is None:
        return None, kind, None
    return to_model_problem_type(kind, ml_task_type), kind, ml_task_type
