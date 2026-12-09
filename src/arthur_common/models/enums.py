from enum import IntEnum, StrEnum

from arthur_common.models.constants import (
    DEFAULT_RULE_ADMIN,
    ORG_ADMIN,
    ORG_AUDITOR,
    TASK_ADMIN,
    TENANT_USER,
    VALIDATION_USER,
)


class BaseEnum(StrEnum):
    @classmethod
    def values(self) -> list[str]:
        values: list[str] = [e for e in self]
        return values

    def __str__(self) -> str:
        return str(self.value)


class APIKeysRolesEnum(BaseEnum):
    DEFAULT_RULE_ADMIN = DEFAULT_RULE_ADMIN
    TASK_ADMIN = TASK_ADMIN
    VALIDATION_USER = VALIDATION_USER
    ORG_AUDITOR = ORG_AUDITOR
    ORG_ADMIN = ORG_ADMIN
    TENANT_USER = TENANT_USER


class InferenceFeedbackTarget(BaseEnum):
    CONTEXT = "context"
    RESPONSE_RESULTS = "response_results"
    PROMPT_RESULTS = "prompt_results"


class MetricType(BaseEnum):
    QUERY_RELEVANCE = "QueryRelevance"
    RESPONSE_RELEVANCE = "ResponseRelevance"
    TOOL_SELECTION = "ToolSelection"


class ModelProblemType(BaseEnum):
    """Deprecated: conflates what a dataset holds with the ML task it serves.
    Use `DatasetKind` and `MLTaskType` instead; `arthur_common.models.dataset_kind`
    converts between them. Kept until every caller has moved off it.
    """

    REGRESSION = "regression"
    BINARY_CLASSIFICATION = "binary_classification"
    ARTHUR_SHIELD = "arthur_shield"
    CUSTOM = "custom"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    AGENTIC_TRACE = "agentic_trace"


class DatasetKind(BaseEnum):
    """What a dataset holds, which decides its schema and how it is read."""

    TABULAR = "tabular"
    TRACES = "traces"
    GUARDRAILS = "guardrails"


class TraceViewLevel(BaseEnum):
    """Which rows a read of a traces dataset returns: traces, or the spans, sessions or users behind them."""

    TRACE = "trace"
    SPAN = "span"
    SESSION = "session"
    USER = "user"


class MLTaskType(BaseEnum):
    """ML task a tabular dataset's predictions serve."""

    REGRESSION = "regression"
    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"


class SnowflakeConnectorAuthenticatorMethods(BaseEnum):
    SNOWFLAKE_KEY_PAIR = "snowflake_key_pair"
    SNOWFLAKE_PASSWORD = "snowflake_password"


class DatabricksConnectorAuthMethods(BaseEnum):
    PAT = "pat"
    OAUTH_M2M = "oauth_m2m"
    AWS_TOKEN_EXCHANGE_IDA = "aws_token_exchange_ida"


# Using version from arthur-engine, which has str and enum type inheritance.
# Note: These string values are not arbitrary and map to Presidio entity types: https://microsoft.github.io/presidio/supported_entities/
class PIIEntityTypes(BaseEnum):
    CREDIT_CARD = "CREDIT_CARD"
    CRYPTO = "CRYPTO"
    DATE_TIME = "DATE_TIME"
    EMAIL_ADDRESS = "EMAIL_ADDRESS"
    IBAN_CODE = "IBAN_CODE"
    IP_ADDRESS = "IP_ADDRESS"
    NRP = "NRP"
    LOCATION = "LOCATION"
    PERSON = "PERSON"
    PHONE_NUMBER = "PHONE_NUMBER"
    MEDICAL_LICENSE = "MEDICAL_LICENSE"
    URL = "URL"
    US_BANK_NUMBER = "US_BANK_NUMBER"
    US_DRIVER_LICENSE = "US_DRIVER_LICENSE"
    US_ITIN = "US_ITIN"
    US_PASSPORT = "US_PASSPORT"
    US_SSN = "US_SSN"

    @classmethod
    def to_string(cls) -> str:
        return ",".join(member.value for member in cls)


class PaginationSortMethod(BaseEnum):
    ASCENDING = "asc"
    DESCENDING = "desc"


class RuleResultEnum(BaseEnum):
    PASS = "Pass"
    FAIL = "Fail"
    SKIPPED = "Skipped"
    UNAVAILABLE = "Unavailable"
    PARTIALLY_UNAVAILABLE = "Partially Unavailable"
    MODEL_NOT_AVAILABLE = "Model Not Available"


class RuleScope(BaseEnum):
    DEFAULT = "default"
    TASK = "task"


class RuleType(BaseEnum):
    KEYWORD = "KeywordRule"
    MODEL_HALLUCINATION_V2 = "ModelHallucinationRuleV2"
    MODEL_SENSITIVE_DATA = "ModelSensitiveDataRule"
    PII_DATA = "PIIDataRule"
    PROMPT_INJECTION = "PromptInjectionRule"
    REGEX = "RegexRule"
    TOXICITY = "ToxicityRule"


class TokenUsageScope(BaseEnum):
    RULE_TYPE = "rule_type"
    TASK = "task"


class ToolClassEnum(IntEnum):
    INCORRECT = 0
    CORRECT = 1
    NA = 2

    def __str__(self) -> str:
        return str(self.value)


class ToxicityViolationType(BaseEnum):
    BENIGN = "benign"
    HARMFUL_REQUEST = "harmful_request"
    TOXIC_CONTENT = "toxic_content"
    PROFANITY = "profanity"
    UNKNOWN = "unknown"


# If you added values here, did you update permission_mappings.py in arthur-engine?
class UserPermissionAction(BaseEnum):
    CREATE = "create"
    READ = "read"


# If you added values here, did you update permission_mappings.py in arthur-engine?
class UserPermissionResource(BaseEnum):
    PROMPTS = "prompts"
    RESPONSES = "responses"
    RULES = "rules"
    TASKS = "tasks"


class ComparisonOperatorEnum(BaseEnum):
    EQUAL = "eq"
    GREATER_THAN = "gt"
    GREATER_THAN_OR_EQUAL = "gte"
    LESS_THAN = "lt"
    LESS_THAN_OR_EQUAL = "lte"


class StatusCodeEnum(BaseEnum):
    OK = "Ok"
    ERROR = "Error"
    UNSET = "Unset"


class ContinuousEvalRunStatus(BaseEnum):
    PENDING = "pending"
    PASSED = "passed"
    RUNNING = "running"
    FAILED = "failed"
    SKIPPED = "skipped"
    ERROR = "error"


class AgentPollingStatus(BaseEnum):
    PENDING = "pending"
    IDLE = "idle"
    RUNNING = "running"
    ERROR = "error"


class AgenticAnnotationType(BaseEnum):
    HUMAN = "human"
    CONTINUOUS_EVAL = "continuous_eval"


class EvalType(BaseEnum):
    LLM_EVAL = "llm_eval"
    ML_EVAL = "ml_eval"


class RegisteredAgentProvider(BaseEnum):
    GCP = "gcp"
    EXTERNAL = "external"


class HTTPRequestMethod(BaseEnum):
    GET = "get"
    POST = "post"
    PUT = "put"
    PATCH = "patch"
    DELETE = "delete"


class SupportedCurrency(BaseEnum):
    """Currencies costs can be shown in. Costs are stored in USD; every other currency
    needs an exchange rate from USD, fetched or set by the deployment."""

    USD = "USD"
    AUD = "AUD"
    BRL = "BRL"
    CAD = "CAD"
    CHF = "CHF"
    CNY = "CNY"
    CZK = "CZK"
    DKK = "DKK"
    EUR = "EUR"
    GBP = "GBP"
    HKD = "HKD"
    HUF = "HUF"
    IDR = "IDR"
    ILS = "ILS"
    INR = "INR"
    ISK = "ISK"
    JPY = "JPY"
    KRW = "KRW"
    MXN = "MXN"
    MYR = "MYR"
    NOK = "NOK"
    NZD = "NZD"
    PHP = "PHP"
    PLN = "PLN"
    RON = "RON"
    SEK = "SEK"
    SGD = "SGD"
    THB = "THB"
    TRY = "TRY"
    ZAR = "ZAR"


class RateStatus(BaseEnum):
    """Where the exchange rate for a display currency came from, and whether it is current."""

    NOT_NEEDED = "not_needed"
    CONFIGURED = "configured"
    CURRENT = "current"
    STALE = "stale"
    UNAVAILABLE = "unavailable"
