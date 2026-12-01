# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Arthur Common is a shared utility library for the Arthur platform services. It provides common data models, metric aggregation functions, and data processing tools used across Arthur's AI/ML monitoring and governance products.

This library is distributed as a PyPI package: `arthur-common`

## Technologies

- **Language**: Python 3.12+
- **Package Manager**: uv
- **Key Dependencies**:
  - Data Processing: Pandas, DuckDB, fsspec
  - Probabilistic Data Structures: datasketches
  - Data Validation: Pydantic v2
  - API Framework: FastAPI
  - Token Cost Calculations: litellm
  - Observability: OpenInference semantic conventions

## Installation

```bash
# Via uv
uv add arthur-common

# Via pip
pip install arthur-common
```

## Common Commands

### Setup Development Environment

```bash
uv python pin 3.13
uv sync --all-groups
uv run pre-commit install
```

### Testing

```bash
uv run pytest                    # Run all tests
uv run pytest tests/unit/        # Run unit tests only
uv run pytest --cov             # Run with coverage
```

### Code Quality

```bash
uv run autoflake src/                           # Remove unused imports
uv run isort src/ --profile black               # Sort imports
uv run black src/                               # Format code
uv run mypy --config-file pyproject.toml src/   # Type checking
```

### Pre-commit Checks

```bash
pre-commit run --all-files    # Run all pre-commit hooks manually
```

### Release Process

Releases are automatic: merging to `main` publishes a patch version.

1. **Arthur Common CI** runs on the merge commit.
2. When it passes, **Arthur Common Version Bump** runs `bump2version patch` and pushes a "Bump version" commit to `main`.
3. The "Bump version" commit starts **Arthur Common Release**, which publishes to PyPI and creates the tag.

The green CI run does not bump in two cases:

- **Dependency updates.** Renovate merges, and any commit whose message starts with `Update dependency`, `Update python minor and patch`, `Lock file maintenance`, `chore(deps)` or `fix(deps)`, are on a denylist in the workflow's `if:`.
- **`main` moved on.** If another commit landed after the one CI validated, that run skips and leaves the bump to the newer commit's CI run.

Whatever a skipped run leaves unreleased ships with the next bump. A daily scheduled run (09:00 UTC) also bumps, but only if `pyproject.toml` or `src/` changed since the last "Bump version" commit and CI is green on the tip of `main`; changes outside those paths, such as docs or `uv.lock`, wait for the next regular bump. That file filter applies only to the daily run: a non-denylisted commit that changes only `uv.lock` still releases after green CI.

The daily run measures from the newest "Bump version" commit, not from the newest release tag, so it never retries a failed release; it only warns that the bump commit has no tag. Re-run **Arthur Common Release** yourself; the publish step uses `skip-existing`, so a re-run completes a partial upload or a missing tag without failing on files PyPI already holds.

Minor and major bumps are never automatic: run **Arthur Common Version Bump** manually (`workflow_dispatch`) with the bump type. Manual dispatch does not check CI: it bumps the tip of `main` as-is, and that bump publishes. Confirm CI on `main` is green before dispatching.

### CODEOWNERS

`.github/CODEOWNERS` is the human-review gate for sensitive paths. `maintain-codeowners` has the bar for gating a path and the audit procedure; use it before adding a line or when a comment there goes stale.

## Architecture

The library is organized into four main modules:

### 1. Models (`src/arthur_common/models/`)

Pydantic-based data models for API contracts and internal schemas.

**Key Files:**
- [enums.py](src/arthur_common/models/enums.py) - Core enumerations (API roles, metric types, dataset kinds, ML task types)
- [schema_definitions.py](src/arthur_common/models/schema_definitions.py) - DType enum, ScopeSchemaTag enum
- [metrics.py](src/arthur_common/models/metrics.py) - Base metric models (NumericMetric, SketchMetric)
- [datasets.py](src/arthur_common/models/datasets.py) - Dataset-related enums
- [constants.py](src/arthur_common/models/constants.py) - RBAC roles, password policies, thresholds
- [connectors.py](src/arthur_common/models/connectors.py) - Connector specifications
- [*_schemas.py](src/arthur_common/models/) - Request/response models

**Important Concepts:**
- **RBAC Roles**: ORG_ADMIN, TASK_ADMIN, DEFAULT_RULE_ADMIN, VALIDATION_USER, ORG_AUDITOR
- **Data Types**: INT, FLOAT, BOOL, STRING, UUID, TIMESTAMP, DATE, JSON, IMAGE
- **Schema Tags**: LLM_CONTEXT, LLM_PROMPT, LLM_RESPONSE, PRIMARY_TIMESTAMP, CATEGORICAL, CONTINUOUS, PREDICTION, GROUND_TRUTH
- **Dataset Kind + ML Task Type**: a dataset is described by `DatasetKind` (TABULAR, TRACES, GUARDRAILS: what it holds and how it is read) and, for tabular datasets only, `MLTaskType` (REGRESSION, BINARY_CLASSIFICATION, MULTICLASS_CLASSIFICATION). Aggregation dataset parameters declare `dataset_kind` / `ml_task_type`; unset means "any".
- **Deprecated `ModelProblemType`**: the old single enum (REGRESSION, BINARY_CLASSIFICATION, MULTICLASS_CLASSIFICATION, ARTHUR_SHIELD, CUSTOM, AGENTIC_TRACE) conflated the two axes. It maps losslessly to the pair via [dataset_kind.py](src/arthur_common/models/dataset_kind.py) (CUSTOM = tabular with no task). It stays on the parameter schemas, flagged deprecated, because released engines and stored custom aggregations still use it; a validator keeps both representations in sync. Do not add new behavior keyed off it.
- **Task Consolidation**: There is no longer a distinction between traditional and agentic tasks. The `TaskType` enum (`traditional`/`agentic`) has been removed from [enums.py](src/arthur_common/models/enums.py), and `CreateModelTaskJobSpec` in [task_job_specs.py](src/arthur_common/models/task_job_specs.py) no longer carries `task_type` — `initial_metrics` now defaults to an empty list and applies to every created task.
- **Deprecated `is_agentic`**: The `is_agentic` field is retained on `NewTaskRequest`, `SearchTasksRequest`, and `TaskResponse` only for API backward compatibility. It is optional, defaults to `None`, does nothing (the request fields no longer mark or filter anything; genai-engine returns `True` on responses), and is flagged with `json_schema_extra={"deprecated": True}` so it surfaces as deprecated in the OpenAPI schema. Do not add new behavior keyed off it, and do not remove it without a coordinated breaking-change release.

### 2. Aggregations (`src/arthur_common/aggregations/`)

Pluggable aggregation functions for computing metrics from datasets using a **plugin pattern**.

**Architecture:**
- [aggregator.py](src/arthur_common/aggregations/aggregator.py) - Abstract base class `AggregationFunction`
- [functions/\_\_init\_\_.py](src/arthur_common/aggregations/functions/__init__.py) - Auto-discovery and dynamic loading

**Available Aggregation Functions:**
- **Error Metrics**: mean_squared_error, mean_absolute_error
- **Counting**: inference_count, inference_count_by_class, categorical_count, inference_null_count
- **Matrices**: confusion_matrix, multiclass_confusion_matrix
- **Numeric Stats**: numeric_stats, numeric_sum
- **Shield-Specific**: shield_aggregations (toxicity, PII, hallucination)
- **Agentic Systems**: agentic_aggregations

**Dual-Dataset Model:**
Post-consolidation, a single application can carry both a `TRACES` dataset and a `GUARDRAILS` dataset at the same time. The aggregations for an application are the **union** of both dataset kinds' definition sets — nothing is deduped or dropped — and both sets' metrics land on the same application. Consequences when adding or renaming an aggregation:

- Metric names must not collide between the `TRACES` and `GUARDRAILS` sets; a collision silently corrupts the metric series. Enforced by `tests/unit/aggregation_functions/test_dual_dataset_aggregations.py`.
- One known, intentional overlap remains: the generic `InferenceCountAggregationFunction` (no declared dataset kind, so it binds to a dataset of any kind) and `ShieldInferencePassFailCountAggregation` both emit `inference_count`. They never run on the same dataset because the Shield-typed aggregation claims Shield datasets, so the collision check is scoped per co-occurring dataset-kind pair rather than applied globally. Do not globalize that assertion.

**Plugin Pattern:**
Each aggregation function implements:
- `id()` - UUID identifier
- `display_name()` - User-facing name
- `description()` - Description
- `aggregation_type()` - SketchMetric or NumericMetric
- `reported_aggregations()` - List of BaseReportedAggregation

Functions are automatically discovered via dynamic module loading.

### 3. Tools (`src/arthur_common/tools/`)

Utility functions and data processing tools.

**Key Components:**
- [duckdb_data_loader.py](src/arthur_common/tools/duckdb_data_loader.py) - `DuckDBOperator` class for loading data from various formats
- [schema_inferer.py](src/arthur_common/tools/schema_inferer.py) - `SchemaInferer` for automatic schema detection
- [functions.py](src/arthur_common/tools/functions.py) - Utilities like `uuid_to_base26()`, `hash_nonce()`
- [aggregation_analyzer.py](src/arthur_common/tools/aggregation_analyzer.py) - Aggregation analysis
- [aggregation_loader.py](src/arthur_common/tools/aggregation_loader.py) - Aggregation configuration loading

### 4. Config (`src/arthur_common/config/`)

Configuration management with YAML and environment variable support.

- [config.py](src/arthur_common/config/config.py) - Config class using simple-settings
- [settings.yaml](src/arthur_common/config/settings.yaml) - Default settings (e.g., SEGMENTATION_COL_UNIQUE_VALUE_LIMIT: 100)

## Development Workflow

### Adding New Aggregation Functions

The plugin architecture makes adding new metrics straightforward:

1. Create new file in `src/arthur_common/aggregations/functions/`
2. Implement class inheriting from `AggregationFunction`
3. Define required methods: `id()`, `display_name()`, `description()`, `aggregation_type()`, `reported_aggregations()`
4. The function is automatically discovered - no need to update imports

Example structure:
```python
from arthur_common.aggregations.aggregator import AggregationFunction

class MyNewMetric(AggregationFunction):
    @classmethod
    def id(cls) -> UUID:
        return UUID("your-unique-uuid")

    @classmethod
    def display_name(cls) -> str:
        return "My New Metric"

    # ... implement other required methods
```

### Modifying Schemas

When updating data models:
1. Edit appropriate file in `src/arthur_common/models/`
2. Update Pydantic models with proper type hints
3. Run tests to ensure backward compatibility: `uv run pytest`

### Data Processing

Use the provided utilities:
```python
from arthur_common.tools.duckdb_data_loader import DuckDBOperator
from arthur_common.tools.schema_inferer import SchemaInferer

# Load data into DuckDB
operator = DuckDBOperator(connection, schema)
operator.load_data(data, table_name)

# Infer schema from raw data
inferer = SchemaInferer()
schema = inferer.infer_schema(dataframe)
```

## Testing

**Test Organization:**
- Location: `tests/unit/` with subdirectories mirroring source structure (`aggregation_functions/`, `models/`, `tools/`)
- Test Data: `tests/test_data/` with sample datasets (balloons, electricity, emails, etc.)
- Fixtures: `conftest.py` provides shared utilities

**Key Test Utilities:**
- `_get_dataset()` - Load test datasets by name
- `create_duckdb_test_data()` - Create test DuckDB connections
- `make_agentic_test_data()` - Generate agentic trace test data

**Invariant Tests:**
- `tests/unit/aggregation_functions/test_dual_dataset_aggregations.py` - Guards the dual-dataset model: metric-name uniqueness across co-occurring dataset kinds and union loading of both aggregation sets
- `tests/unit/models/test_task_job_specs.py`, `test_task_request_schemas.py`, `test_task_response_schemas.py`, `test_enums.py` - Pin the task-consolidation contract: `TaskType` is gone, `is_agentic` is an optional deprecated no-op, and `initial_metrics` is accepted for any task

**Coverage Requirements:**
- Minimum 45% code coverage enforced by pre-commit hooks
- Run with: `uv run pytest --cov --cov=src/arthur_common --cov-report term`

## Pre-commit Hooks

Defined in [.pre-commit-config.yaml](.pre-commit-config.yaml):
- **Validation**: trailing-whitespace, end-of-file-fixer, check-yaml, debug-statements
- **Code Quality**: autoflake, isort, black, add-trailing-comma
- **Testing**: pytest with 45% coverage minimum
- **Type Checking**: mypy

Hooks run automatically on `git commit`. To run manually:
```bash
pre-commit run --all-files
```

## Key Configuration Files

| File | Purpose |
|------|---------|
| [pyproject.toml](pyproject.toml) | Project config, dependencies, tool settings (black, mypy, pytest, isort) |
| [.pre-commit-config.yaml](.pre-commit-config.yaml) | Pre-commit hooks for code quality |
| [.bumpversion.cfg](.bumpversion.cfg) | Semantic versioning configuration |
| [uv.lock](uv.lock) | Pinned dependency versions |
| [src/arthur_common/config/settings.yaml](src/arthur_common/config/settings.yaml) | Runtime settings |

## CI/CD

**GitHub Actions Workflows:**
- [arthur-common-workflow.yml](.github/workflows/arthur-common-workflow.yml) - Linting and unit tests on push/PR
- [arthur-common-release.yml](.github/workflows/arthur-common-release.yml) - PyPI build and publish
- [arthur-common-version-bump.yml](.github/workflows/arthur-common-version-bump.yml) - Patch bump after green CI on `main`, a daily run for unreleased dependency updates, or a manual minor/major bump

**Workflow Trigger:**
- Commits to `main` trigger CI; a green CI run on `main` triggers the version bump, except in the cases listed under Release Process
- "Bump version" commits trigger PyPI release

## Important Patterns

### Plugin Pattern
The aggregation system uses dynamic module discovery to automatically load all aggregation functions without manual registration.

### Data Loading
`DuckDBOperator` handles multiple formats with automatic schema application and column aliasing.

### Schema Inference
`SchemaInferer` automatically detects data types and structure from raw data.

### Type Safety
Extensive use of Pydantic models and Python type hints enforced by mypy.

## Quick Reference

**Most Important Modules:**
1. `aggregations/` - Metric computation (plugin architecture)
2. `models/` - Shared data contracts
3. `tools/` - DuckDB data loading and schema inference
4. `config/` - Settings management

**Common Tasks:**
- **Adding Metrics**: Create aggregation function in `aggregations/functions/`
- **Modifying Schemas**: Update Pydantic models in `models/`
- **Data Processing**: Use `DuckDBOperator` and `SchemaInferer` from `tools/`
- **Configuration**: Override settings via `.environ` file or environment variables

**Code Quality Standards:**
- Pre-commit hooks enforce 45% minimum coverage
- mypy strict mode enabled
- Black formatting enforced
- All imports at the top of the file — no function-local or inline imports
- All tests run in CI on every push

## Git Workflow

```bash
# Create feature branch
git checkout -b feature/your-feature

# Make changes
# ... edit files ...

# Run tests and formatting
uv run pytest
uv run black src/
uv run isort src/

# Commit (pre-commit hooks run automatically)
git commit -m "Description"

# Push and create PR
git push origin feature/your-feature
```

## Additional Resources

- **PyPI Package**: https://pypi.org/project/arthur-common/
- **Maintainer**: Arthur AI (<engineering@arthur.ai>)
- **License**: MIT
