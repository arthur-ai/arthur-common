import pytest

from arthur_common.models import enums
from arthur_common.models.dataset_kind import (
    is_task_dataset_kind,
    resolve_dataset_parameter_constraint,
    split_model_problem_type,
    to_model_problem_type,
)
from arthur_common.models.enums import DatasetKind, MLTaskType, ModelProblemType
from arthur_common.models.metrics import BaseDatasetParameterSchema


class TestTaskTypeRemoved:
    """`TaskType` (TRADITIONAL / AGENTIC) was removed when traditional and
    agentic tasks were consolidated. Re-introducing it would reintroduce the
    branch this consolidation deleted.
    """

    def test_task_type_enum_is_gone(self):
        assert not hasattr(enums, "TaskType")


class TestModelProblemTypeMembersAreLoadBearing:
    """`ModelProblemType` is the DATASET-level problem type, which is a
    different axis from the retired task type. Both ARTHUR_SHIELD and
    AGENTIC_TRACE remain live dataset types: a consolidated application carries
    an AGENTIC_TRACE dataset and, when Shield is in use, an ARTHUR_SHIELD
    dataset alongside it.

    "Shield is deprecated" invites deleting ARTHUR_SHIELD as part of a
    pattern-matched cleanup. Released engines still send and read it, and
    stored custom aggregations still carry it, so it must stay until the whole
    enum is retired in favour of `DatasetKind` and `MLTaskType`.
    """

    def test_arthur_shield_still_exists(self):
        assert ModelProblemType.ARTHUR_SHIELD.value == "arthur_shield"

    def test_agentic_trace_still_exists(self):
        assert ModelProblemType.AGENTIC_TRACE.value == "agentic_trace"

    def test_both_are_members_of_the_enum(self):
        values = ModelProblemType.values()

        assert "arthur_shield" in values
        assert "agentic_trace" in values


class TestModelProblemTypeSplit:
    """`ModelProblemType` splits losslessly into a dataset kind and an optional
    ML task type. Scope stores the pair and derives the legacy value for
    clients that still read it, so the mapping must round-trip exactly.
    """

    @pytest.mark.parametrize(
        "problem_type,kind,task",
        [
            (
                ModelProblemType.REGRESSION,
                DatasetKind.TABULAR,
                MLTaskType.REGRESSION,
            ),
            (
                ModelProblemType.BINARY_CLASSIFICATION,
                DatasetKind.TABULAR,
                MLTaskType.BINARY_CLASSIFICATION,
            ),
            (
                ModelProblemType.MULTICLASS_CLASSIFICATION,
                DatasetKind.TABULAR,
                MLTaskType.MULTICLASS_CLASSIFICATION,
            ),
            (ModelProblemType.CUSTOM, DatasetKind.TABULAR, None),
            (ModelProblemType.AGENTIC_TRACE, DatasetKind.TRACES, None),
            (ModelProblemType.ARTHUR_SHIELD, DatasetKind.GUARDRAILS, None),
        ],
    )
    def test_round_trip(self, problem_type, kind, task):
        assert split_model_problem_type(problem_type) == (kind, task)
        assert to_model_problem_type(kind, task) == problem_type

    def test_every_problem_type_is_mapped(self):
        for problem_type in ModelProblemType:
            kind, task = split_model_problem_type(problem_type)
            assert to_model_problem_type(kind, task) == problem_type

    def test_task_type_requires_tabular(self):
        with pytest.raises(ValueError):
            to_model_problem_type(DatasetKind.TRACES, MLTaskType.REGRESSION)

    def test_task_dataset_kinds(self):
        assert is_task_dataset_kind(DatasetKind.TRACES)
        assert is_task_dataset_kind(DatasetKind.GUARDRAILS)
        assert not is_task_dataset_kind(DatasetKind.TABULAR)


class TestDatasetParameterConstraint:
    """Aggregation dataset parameters accept either the legacy
    `model_problem_type` or the new pair, and always carry both. Stored custom
    aggregations only have the legacy field.
    """

    def test_legacy_field_fills_the_new_pair(self):
        param = BaseDatasetParameterSchema(
            parameter_key="dataset",
            friendly_name="Dataset",
            description="d",
            model_problem_type=ModelProblemType.BINARY_CLASSIFICATION,
        )
        assert param.dataset_kind == DatasetKind.TABULAR
        assert param.ml_task_type == MLTaskType.BINARY_CLASSIFICATION

    def test_new_pair_fills_the_legacy_field(self):
        param = BaseDatasetParameterSchema(
            parameter_key="dataset",
            friendly_name="Dataset",
            description="d",
            dataset_kind=DatasetKind.GUARDRAILS,
        )
        assert param.model_problem_type == ModelProblemType.ARTHUR_SHIELD

    def test_task_type_alone_implies_tabular(self):
        assert resolve_dataset_parameter_constraint(
            None,
            None,
            MLTaskType.REGRESSION,
        ) == (ModelProblemType.REGRESSION, DatasetKind.TABULAR, MLTaskType.REGRESSION)

    def test_any_tabular_has_no_legacy_value(self):
        assert resolve_dataset_parameter_constraint(
            None,
            DatasetKind.TABULAR,
            None,
        ) == (None, DatasetKind.TABULAR, None)

    def test_unconstrained_stays_unconstrained(self):
        assert resolve_dataset_parameter_constraint(None, None, None) == (
            None,
            None,
            None,
        )

    def test_conflicting_fields_are_rejected(self):
        with pytest.raises(ValueError):
            BaseDatasetParameterSchema(
                parameter_key="dataset",
                friendly_name="Dataset",
                description="d",
                model_problem_type=ModelProblemType.ARTHUR_SHIELD,
                dataset_kind=DatasetKind.TRACES,
            )

    def test_round_trips_through_json(self):
        param = BaseDatasetParameterSchema(
            parameter_key="dataset",
            friendly_name="Dataset",
            description="d",
            model_problem_type=ModelProblemType.CUSTOM,
        )
        reloaded = BaseDatasetParameterSchema.model_validate(
            param.model_dump(mode="json"),
        )
        assert reloaded == param


class TestSupportedCurrency:
    """Costs are stored in USD, so USD is always offered and needs no rate."""

    def test_usd_is_supported(self):
        assert enums.SupportedCurrency.USD.value == "USD"

    def test_every_code_is_an_iso_4217_code(self):
        for code in enums.SupportedCurrency.values():
            assert len(code) == 3 and code.isalpha() and code.isupper()
