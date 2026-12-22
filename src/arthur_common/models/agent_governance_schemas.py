"""Schemas for agent task governance: what a task is and how it was found.

Tools and sub-agents, the creation-source union (how an agent came to be known --
self-instrumented, hand-created, or discovered by one of four source categories),
provenance (where it was found and what it runs on), and the enriched task responses
built from them.

Everything the *task* carries lives here. What the Platform computes on top -- the
per-source evidence record and the connector output contract -- is in
agent_discovery_schemas, which imports from this module and is never imported by it.

Shared across app_plane, ML Engine and GenAI Engine, and backing the
/api/v2/agent-tasks endpoint.
"""

import re
from datetime import datetime
from enum import Enum
from typing import (
    Annotated,
    ClassVar,
    List,
    Literal,
    Optional,
    TypedDict,
    Union,
    get_args,
)
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    computed_field,
    field_validator,
    model_validator,
)

from arthur_common.models.response_schemas import RuleResponse

MAX_NETWORK_DESTINATIONS = 100
"""Most destinations one network record carries. A connector caps and logs past it."""

MAX_OCCURRENCES = 100
"""Most occurrences one record's observations carry. A connector caps and logs past it."""

_HOME_DIRECTORY = re.compile(
    r"""
    ^(?:
        (?i:/Users/(?!Shared(?:/|$))[^/]+)                     # macOS
      | /home/(?!linuxbrew(?:/|$))[^/]+                         # Linux
      | (?i:[a-z]:[\\/]Users[\\/]
            (?!(?:Public|Default|Default\ User|All\ Users)(?:[\\/]|$))
            [^\\/]+)                                            # Windows
    )
    (?P<rest>[\\/].*)?$
    """,
    re.VERBOSE | re.DOTALL,
)


def home_relative_path(path: str) -> str:
    """``path`` with a person's home directory written as ``~``, so no username is in it.

    ``/Users/dana/.local/bin/claude`` becomes ``~/.local/bin/claude``, as do
    ``/home/dana/...`` and ``C:\\Users\\dana\\...`` (the separator after ``~`` is kept).
    Directories under the users folder that are not one person's home stay as they are:
    ``/Users/Shared``; ``/home/linuxbrew``, where Homebrew on Linux installs for every
    user on the machine; and ``Public``, ``Default`` and ``All Users`` on Windows. So
    does ``/root``: it names no person, and an agent installed as root is worth seeing.

    Idempotent, and a path outside any home directory comes back unchanged.
    """
    match = _HOME_DIRECTORY.match(path)
    if match is None:
        return path
    return "~" + (match.group("rest") or "")


RAW_CREDENTIAL_PREFIXES: tuple[str, ...] = (
    "sk-",
    "sk_",
    "rk_",
    "pk_",
    "xoxb-",
    "xoxp-",
    "ghp_",
    "github_pat_",
    "AKIA",
    "ASIA",
)
"""Prefixes of live secrets (provider API keys, Slack, GitHub, AWS access keys).

A gateway caller identified by a credential carries the gateway's id for it -- a hash,
a consumer id -- never the secret, because the address is stored, served and shown. A
value starting with one of these is refused as a likely leaked key.
"""

# Component schemas for agent tools and sub-agents


class ToolArgument(BaseModel):
    """Argument definition for a tool."""

    name: str = Field(description="Name of the tool argument.")
    type_: str = Field(
        alias="type",
        description="Type of the tool argument.",
    )

    model_config = ConfigDict(populate_by_name=True)


class Tool(BaseModel):
    """Tool definition with arguments."""

    name: str = Field(description="Name of the tool.")
    arguments: list[ToolArgument] = Field(
        default_factory=list,
        description="List of arguments for this tool.",
    )


class SubAgent(BaseModel):
    """Sub-agent definition."""

    name: str = Field(description="Name of the sub-agent.")


class LLMModel(BaseModel):
    """Model used by an agent."""

    name: str = Field(description="Name of the model.")


class DataSource(BaseModel):
    """Data source used by an agent."""

    url: str = Field(description="URL of the data source.")


# --- vocabulary ------------------------------------------------------------------


class RunsOn(str, Enum):
    """Where the machine hosting a discovered agent is. ONE AXIS: location.

    Lives on Provenance rather than being derived from the source type: a Jamf record
    runs on a laptop, not on the cloud hosting the engine that reported it.

    Deliberately NOT a place for `docker` or `kubernetes`. Those answer a different
    question -- how the agent is packaged on the machine -- and mixing the two makes
    the common case lossy: an agent in an EKS pod is both `aws` and orchestrated, and
    one field can only say one. They are also values nothing can currently fill. In the
    endpoint collector Docker is a detection ROUTE (`docker_images`, surfaced as
    ``resource_kind=image``), and in app_plane `Infrastructure.Docker` describes how
    the ENGINE was deployed. Neither is a statement about where a discovered agent
    runs. If the packaging axis starts mattering, it wants its own field.

    ``on_prem`` is the natural next member on this axis and is left out only because
    nothing in v1 can fill it: on-prem records arrive through a SIEM, which cannot see
    the machine, so UNKNOWN is already the honest answer there.
    """

    AWS = "aws"
    AZURE = "azure"
    GCP = "gcp"
    CLOUDFLARE = "cloudflare"
    ENDPOINT = "endpoint"
    """A managed endpoint -- a laptop or desktop rather than a hosted environment.

    Coherent here in a way it was not beside `docker`: this axis is location, and an
    endpoint is a location. Not implied by ``platform``, since a darwin machine can be
    an EC2 Mac instance, nor by ``source_class``, since a SIEM row could name a laptop.
    """

    UNKNOWN = "unknown"
    """The source cannot tell where the machine is.

    The default, because absence of evidence is the safe assumption. NOT a property of
    any source class: a SIEM query over proxy logs cannot say where the machine is, but
    one over host-enriched data can -- ECS carries ``cloud.provider`` and Sentinel's
    Heartbeat table carries ``ComputerEnvironment``. Which applies depends on what the
    customer indexes and projects, so this is per record rather than per vendor.

    An explicit member rather than a null, so consumers have something total to switch
    on instead of failing on an unmapped value.
    """


class Platform(str, Enum):
    """Which OS the agent runs on.

    A COMPANION TO RunsOn, not a widening of it. ``runs_on`` answers where the machine
    is, this answers which OS it runs. Neither implies the other: a darwin machine can
    be a managed laptop (``runs_on=ENDPOINT``) or an EC2 Mac instance
    (``runs_on=AWS``), and a linux machine can be either a laptop or a cloud VM.

    Enumerated, unlike ``vendor``: this set is bounded and stable, and a typo like
    "macos" for "darwin" would silently break a filter. Vendors are open and growing,
    which is why they are free text.
    """

    DARWIN = "darwin"
    LINUX = "linux"
    WINDOWS = "windows"


class SourceClass(str, Enum):
    """Where a source observes from. One name for this concept everywhere.

    The design docs' "source class"; earlier API drafts called it ``vantage_point``.
    Used on a configured discovery source and on a task's provenance alike, so the two
    are the same vocabulary rather than two that have to be reconciled.

    Consumers branch on this -- capability and evidence ceilings are declared per class
    -- which is why it is a closed enum while the vendor is not.
    """

    CLOUD = "cloud"
    SIEM = "siem"
    ENDPOINT = "endpoint"
    NETWORK = "network"
    OTEL = "otel"
    """Not a discovery source: the agent instrumented itself."""

    MANUAL = "manual"
    """Not a discovery source: someone created the task by hand."""

    @classmethod
    def for_creation_source(cls, source: "AgentCreationSource") -> "SourceClass":
        """Read the source class off the record itself."""
        return source.root.SOURCE_CLASS


DISCOVERY_SOURCE_CLASSES: frozenset[SourceClass] = frozenset(
    {SourceClass.CLOUD, SourceClass.SIEM, SourceClass.ENDPOINT, SourceClass.NETWORK},
)
"""The classes a configured discovery source can have.

OTEL and MANUAL are members of SourceClass because a task's provenance has to name
them, but neither is something anyone configures. Exported as a subset rather than a
second enum, so there is one vocabulary and app_plane validates against it instead of
redeclaring four of its six members.
"""


class Detection(str, Enum):
    """How a source came to know the agent is there.

    NOT RANKABLE AGAINST VISIBILITY, which is why they are two fields. An earlier
    single band ordered "traced, inferred, thin" strongest to weakest, which put an
    osquery-confirmed binary on disk *below* a name lifted from a log field --
    inverted, because it was sorting two different questions on one scale.
    """

    OBSERVED = "observed"
    """Seen directly: a process on a box, a row from a provider's list API, a span.

    Displayed as "Detected". The value says *directly*, since an inference is also a
    detection.
    """

    INFERRED = "inferred"
    """Deduced from indirect evidence -- a name lifted from a proxy log, say."""

    # UNKNOWN, for activity that cannot be tied to any agent, is deferred: those are
    # the ownerless records the epic puts out of scope for v1.


class Visibility(str, Enum):
    """How much of the agent the source can actually see.

    Independent of Detection: a certain detection can carry almost no depth, which is
    the normal case for an endpoint scan, and is exactly the pairing the old single
    band could not express.

    Staleness is NOT a member; it is a separate ``is_stale`` flag on the evidence
    record, so full visibility does not become limited when a credential expires.
    """

    FULL = "full"
    """Instrumented: spans, tools, sub-agents and models are all available."""

    LIMITED = "limited"
    """Identity and a little metadata, with no behavioural picture."""


class NetworkHostKind(str, Enum):
    """What a network host record's ``resource_id`` names. Strongest first.

    A network log names the source of a call in whatever terms it kept: the workload
    when the platform stamped one (a Cloud Run service or job, an ECS service), an
    instance id, a network interface when only that was logged, else an address.
    These are identities of very different strength -- an instance outlives
    its addresses, while containers and functions share and reuse them -- and the
    record's id is frozen once a task is minted from it, so a consumer has to be able
    to tell which one it is reading without parsing the string. A connector uses the
    strongest the line carries.
    """

    WORKLOAD = "workload"
    """A named workload: a Cloud Run service or job, a GKE workload, an ECS service.

    The name the workload keeps across restarts, never a task, pod or revision id,
    which change with each one. Strongest, since it outlives every instance and
    address it runs on.
    """

    INSTANCE = "instance"
    """A VM or instance id, e.g. ``i-0abc`` or a Compute Engine instance id."""

    ENI = "eni"
    """A network interface id, e.g. ``eni-0abc``, when the log names no instance."""

    IP = "ip"
    """Only an address. Weakest: a restart can give the host a new one, and a reused
    address can belong to a different workload. Meaningful only within its network."""


class NetworkCallerKind(str, Enum):
    """What a gateway caller record's ``resource_id`` names, in the gateway's terms.

    A gateway (an LLM proxy holding the provider keys) sees the CALLER of a model, not
    the host it runs on, so its records are a different shape from a network host
    record and are told apart by this kind.
    """

    AGENT_ID = "agent_id"
    """An agent id: issued by the gateway's registry, or sent by the caller."""

    VIRTUAL_KEY = "virtual_key"
    """A key the gateway issued, carried as the gateway's id or hash for it."""

    CONSUMER = "consumer"
    """A consumer or token subject the gateway authenticated."""

    CLIENT_ADDRESS = "client_address"
    """Only the address the calls came from."""


class IdentityBasis(str, Enum):
    """What a gateway caller record's identity rests on. Strongest first.

    Required on every caller record and implied by its kind, except that an agent id
    is either one the gateway's registry issued or one the caller merely sent. Also
    what the record's detection follows: a registry row or an issued credential is
    seen directly, the rest is inferred from traffic.
    """

    REGISTERED_AGENT = "registered_agent"
    """An agent id the gateway's own agent registry issued and still lists."""

    CREDENTIAL = "credential"
    """A credential the gateway issued: a virtual key, a consumer, a token subject.

    Authenticated, but a credential is not an agent. Several agents sharing one key are
    one record, and one agent rotating keys is several.
    """

    CLAIMED_AGENT = "claimed_agent"
    """An agent id the caller sent, not matched to the gateway's registry.

    The most specific identity a call can carry and the least verified: anything able
    to call the gateway can send any id.
    """

    CLIENT_ADDRESS = "client_address"
    """Only the address the calls came from: an unauthenticated gateway, or a log
    that kept nothing else. Weakest, since one address can front a whole subnet."""


_BASES_BY_CALLER_KIND: dict[str, frozenset[IdentityBasis]] = {
    NetworkCallerKind.AGENT_ID.value: frozenset(
        {IdentityBasis.REGISTERED_AGENT, IdentityBasis.CLAIMED_AGENT},
    ),
    NetworkCallerKind.VIRTUAL_KEY.value: frozenset({IdentityBasis.CREDENTIAL}),
    NetworkCallerKind.CONSUMER.value: frozenset({IdentityBasis.CREDENTIAL}),
    NetworkCallerKind.CLIENT_ADDRESS.value: frozenset({IdentityBasis.CLIENT_ADDRESS}),
}


# --- the two halves every record carries ----------------------------------------


class SourceAddress(BaseModel):
    """How to find a discovered agent again in the system that reported it.

    One shape for every source, widest to narrowest:

    ==============  ================  ==================  ==========  ============
    source          instance          scope               kind        resource_id
    ==============  ================  ==================  ==========  ============
    Bedrock         AWS account       region              --          agent id
    Vertex          GCP project       region              --          engine id
    Splunk          instance          index+sourcetype    --          record id
    Sentinel        LA workspace      table               --          record id
    Elastic         deployment        data stream         --          record id
    CloudWatch      host (VM, ENI,    account/region      instance,   VM, ENI or IP
                    else network)                         eni, ip
    Jamf / osquery  device key        --                  npm, app…   software key
    Compute Engine  VM instance id    project/zone        deb, npm…   software key
    ==============  ================  ==================  ==========  ============

    Only sources that read a machine's software inventory fill ``resource_kind``:
    endpoints, and cloud sources that read a VM's (Compute Engine, and EC2 after it).
    Their ids come from several namespaces at once. So do network host records, which
    name a VM, an interface or an address (see NetworkHostKind). Every other cloud
    vendor and every SIEM addresses exactly one kind of resource, so the kind is
    implied by the vendor and stays absent.

    A VM-hosted cloud record is addressed per (software, VM), like an endpoint: the VM
    in ``instance``, never the project. Records are told apart by ``instance``, so a
    project there would make every VM in it one agent.

    ``scope`` carries two readings this one name does not separate. For a cloud source
    it addresses the *agent*: us-east-1 and us-west-2 hold different agents, so
    ``CloudAgentCreationSource`` requires it -- a region, or for a VM where the machine
    is (project and zone; account and region on EC2). For a SIEM it addresses the
    *sighting*, and one agent may surface under two indexes, so it stays optional
    there. A network host record reads it like a VM does -- where the host is, its
    account and region or its project -- and requires it. Code comparing addresses across sources has to read `source_class` to know
    which it is looking at.

    Reused by Provenance rather than re-declared there, so a record and the task it
    resolves to address the upstream system identically. A vendor needing to address a
    sub-resource -- a Bedrock alias, a Vertex version -- is one more optional field
    here, not a new shape.
    """

    instance: str = Field(
        min_length=1,
        description="Instance that was scanned: an account, project, SIEM workspace, "
        "device or cloud VM. Part of the address, so two instances of one vendor stay "
        "distinct.",
    )
    scope: Optional[str] = Field(
        default=None,
        description="Subdivision queried, where the source has one: a cloud region (a "
        "VM's project and zone), a Splunk index, a Sentinel table, an Elastic data "
        "stream. Optional here because endpoints have no subdivision and a SIEM query "
        "may span every index, but required for CLOUD sources, which enforce it: there "
        "it is part of the agent's identity rather than of the query.",
    )
    resource_kind: Optional[str] = Field(
        default=None,
        description="Namespace `resource_id` lives in: a bundle id, npm package, "
        "launchd label, listening port, browser extension id. Identity rather than "
        "observation, and needed because '8788' and 'openclaw' are otherwise "
        "indistinguishable strings from colliding namespaces. Absent for sources with "
        "one kind of resource, which is every SIEM and every cloud vendor except those "
        "reading a VM's software inventory -- there the vendor implies the kind, so "
        "carrying it would duplicate `vendor`. Free text: the vocabulary belongs to the "
        "collector's route registry, not to this schema.",
    )
    resource_id: str = Field(
        min_length=1,
        description="The resource within that instance, in the namespace `resource_kind` "
        "names. For endpoints and cloud VMs this is the software, with the machine in "
        "`instance` -- the grain is per (software, machine).",
    )

    @field_validator("instance", "resource_id")
    @classmethod
    def _identity_must_not_be_blank(cls, value: str) -> str:
        """Reject an identifier that is only whitespace.

        These two ARE the address -- for an endpoint, `instance` is the device and
        `resource_id` the software -- and `min_length` alone lets a single space
        through. A blank half also survives being concatenated into a composite key:
        `f"{instance}:{resource_id}"` on a blank instance reads as `":openclaw"`, which
        is not blank, passes every downstream check, and collapses every such device
        onto one identity. Caught here because here is the only place it is still
        visibly empty.
        """
        if not value.strip():
            raise ValueError("must contain a non-whitespace character")
        return value

    query: Optional[str] = Field(
        default=None,
        description="Query text that produced this record, so it can be "
        "explained and reproduced. Absent for sources that are enumerated rather than "
        "searched. Never parsed here -- only the output columns are contracted.",
    )


class AgentOccurrence(BaseModel):
    """One place a source found an agent on a host: an install, or a running process.

    A record names one agent on one host, but several rows can prove it at once: five
    versions of Claude Code running from ``~/.local/share/claude/versions/``, one Chrome
    extension in four profiles. ``install_path`` and ``version`` carry the one row that
    speaks for the record; an occurrence is each of them.
    """

    kind: Optional[str] = Field(
        default=None,
        description="What kind of row this is, in the vocabulary of "
        "`SourceAddress.resource_kind`: 'proc' for a running process, 'file', "
        "'vscodeext', 'npm'. Free text, for the same reason.",
    )
    path: Optional[str] = Field(
        default=None,
        description="Where it is: the install location, or the executable a process runs "
        "from. A person's home directory is written as '~', as in `install_path`.",
    )
    version: Optional[str] = Field(
        default=None,
        description="Its version, where the row shows one. Read statically, never by "
        "executing the discovered binary.",
    )

    @field_validator("path")
    @classmethod
    def _no_username_in_the_path(cls, value: Optional[str]) -> Optional[str]:
        return None if value is None else home_relative_path(value)


class AgentObservations(BaseModel):
    """What a source could see about an agent. Shared across categories, all optional.

    An absent field means the source cannot see it, not that collection failed. That
    promise is kept by each source declaring ``observable_fields()``, which is also
    what lets visibility be computed without a per-vendor branch in consumers.
    """

    # --- the software on disk -----------------------------------------------------
    install_path: Optional[str] = Field(
        default=None,
        description="Install location, with a person's home directory written as '~' "
        "('~/...' rather than '/Users/<name>/...') so a username does not travel in a "
        "path. Enforced here: a path under a home directory is rewritten whenever this "
        "model is validated, so also when a stored record is read back through it.",
    )
    occurrences: List[AgentOccurrence] = Field(
        default_factory=list,
        max_length=MAX_OCCURRENCES,
        description="Every place on the host the source found the agent, each with its "
        "kind, path and version: every running version of a CLI, every browser profile "
        "an extension is in. `install_path` and `version` are the one occurrence that "
        "speaks for the record. Empty where the source sees no more than that one. Each "
        "place appears once: two users' copies of one path collapse into one occurrence "
        "once their home directories are written as '~'.",
    )
    version: Optional[str] = Field(
        default=None,
        description="Version read statically, never by executing the discovered binary.",
    )
    previous_version: Optional[str] = Field(
        default=None,
        description="The version this record reported before its latest change, so an "
        "upgrade or a downgrade reads off the record itself. Kept across scans by GenAI "
        "Engine, which sets it when a report carries a version other than the one it "
        "holds; a source never fills it, and a discovered record carrying one is "
        "refused. Absent until the version first changes. See "
        "ENGINE_KEPT_OBSERVATIONS.",
    )

    # --- the host it was seen on --------------------------------------------------
    host_name: Optional[str] = Field(
        default=None,
        description="Host the agent was observed on, e.g. 'MBP-4471'.",
    )
    host_group: Optional[str] = Field(
        default=None,
        description="Grouping the host belongs to: a Jamf site or smart group, a cloud "
        "resource group.",
    )
    os_version: Optional[str] = Field(
        default=None,
        description="Guest OS version, e.g. 'macOS 15.3 (24D60)'.",
    )

    # --- attribution --------------------------------------------------------------
    assigned_user: Optional[str] = Field(
        default=None,
        description="User the source attributes the host to. PERSONAL DATA: this is "
        "the field that makes a record attributable to an individual, and is subject "
        "to works-council and DPIA review before EU deployment. Omit it where that "
        "review has not happened.",
    )

    # --- what it is allowed to do -------------------------------------------------
    permissions: List[str] = Field(
        default_factory=list,
        description="Capabilities the agent declared for itself, e.g. a browser "
        "extension's manifest permissions ('tabs', 'nativeMessaging', '<all_urls>'). "
        "A cloud agent's action groups or service-account scopes answer the same "
        "question, which is why this is shared rather than endpoint-only.",
    )

    # --- telemetry linkage --------------------------------------------------------
    service_names: List[str] = Field(
        default_factory=list,
        description="Service names this agent emits telemetry under. What links a "
        "discovered agent to traces already arriving.",
    )

    # --- presentation -------------------------------------------------------------
    classification: Optional[str] = Field(
        default=None,
        description="Short catalog label shown beside the name, e.g. 'Personal agent'. "
        "Free text so the catalog can add one without a schema release. Absent for "
        "uncatalogued software, which must still render.",
    )

    @field_validator("install_path")
    @classmethod
    def _no_username_in_the_install_path(cls, value: Optional[str]) -> Optional[str]:
        return None if value is None else home_relative_path(value)

    @field_validator("occurrences")
    @classmethod
    def _each_place_once(cls, value: List[AgentOccurrence]) -> List[AgentOccurrence]:
        """Collapse repeats, keeping the first, rather than refusing them.

        Rewriting home directories makes two users' copies of a path equal, and a record
        is not malformed because two people on one machine installed the same thing.
        """
        unique = {(o.kind, o.path, o.version): o for o in value}
        return list(unique.values())


ENGINE_KEPT_OBSERVATIONS: frozenset[str] = frozenset({"previous_version"})
"""Observation fields GenAI Engine keeps across a record's reports, which no source fills.

In no source's OBSERVABLE_FIELDS, which says what a source can see, and visibility is
measured against it. Refused on a discovered record, because the record's creation
source becomes the task's and is never rewritten: a value a connector sent would be
served as history that never happened. Allowed everywhere else -- a provenance entry
and the evidence built from it carry the value GenAI Engine kept.
"""


class AgentCreationSourceBase(BaseModel):
    """Base for every creation source, discovery or not.

    Each source classifies itself through the three ClassVars below rather than being
    looked up in a tag-keyed table, so adding a category is writing one class. A side
    table can hold a tag the union does not, or miss one it does, and fail silently.

    Every subclass exposes ``vendor``, ``address`` and ``observations``, so reading a
    creation source never needs a type check: real fields on the discovery categories,
    computed on the pre-category ones.
    """

    SOURCE_CLASS: ClassVar[SourceClass]
    """Where this source observes from. See SourceClass."""

    DETECTION: ClassVar[Optional[Detection]] = None
    """How this class of source knows an agent is there. Fixed, not a ceiling.

    A list API and an osquery scan both observe directly; a SIEM infers from a log
    field. None for manual tasks, which are not records.
    """

    VISIBILITY_CEILING: ClassVar[Optional[Visibility]] = None
    """The most this class of source could ever see, or None if ungraded.

    A ceiling, not the answer: reaching FULL needs spans, which the Platform holds and
    this package does not.
    """

    OBSERVABLE_FIELDS: ClassVar[frozenset[str]] = frozenset()
    """Names in AgentObservations this source can populate.

    A ceiling for the category, not a per-vendor guarantee: an endpoint deployment with
    no MDM behind it gets the collector's output but no device record. Narrow
    per-vendor at the instance level if that starts mattering.
    """

    @classmethod
    def observable_fields(cls) -> frozenset[str]:
        """Observation fields this source can fill. Declared, not inferred."""
        return cls.OBSERVABLE_FIELDS

    @classmethod
    def detection(cls) -> Optional[Detection]:
        """See DETECTION."""
        return cls.DETECTION

    def record_detection(self) -> Optional[Detection]:
        """How THIS record's source knows the agent is there.

        The class's DETECTION unless a class has records of differing strength, as a
        network source does once a gateway's registry is involved.
        """
        return self.DETECTION

    def record_observable_fields(self) -> frozenset[str]:
        """Observation fields THIS record's shape can fill: the class's, unless a
        class holds more than one shape."""
        return self.OBSERVABLE_FIELDS

    @classmethod
    def visibility_ceiling(cls) -> Optional[Visibility]:
        """See VISIBILITY_CEILING."""
        return cls.VISIBILITY_CEILING


# --- pre-category sources ---------------------------------------------------------
#
# OTEL and MANUAL are permanent: a self-instrumented agent and a hand-created task are
# not discovery records. GCP is deprecated -- see its docstring.
#
# All three expose `address` and `observations` as computed fields, not plain
# properties, so they reach the OpenAPI serialization schema and therefore the
# generated clients. Additive to the wire; the flat fields below are untouched.


class GCPAgentCreationSource(AgentCreationSourceBase):
    """DEPRECATED. Use ``CloudAgentCreationSource`` with ``cloud=gcp_vertex``.

    Deprecated and to be removed. A Vertex record is a cloud record, and nothing
    about GCP warrants its own union member now that Cloud exists.

    It cannot go yet because ``tasks_repository.find_by_gcp_engine_id`` reads
    ``task_metadata->'creation_source'->>'gcp_reasoning_engine_id'`` directly, and that
    is step 4 of the task-resolution ladder. Removal, in four safe steps rather than
    one risky one -- which is what serializing ``address`` below buys:

    1. Backfill ``address``; rows rewritten through this model gain it for free.
    2. Repoint that query at ``address->>'resource_id'``.
    3. Move the three prod call sites to ``CloudAgentCreationSource``
       with ``vendor="gcp_vertex"``.
    4. Delete this class and its ``service_names`` field.
    """

    model_config = ConfigDict(json_schema_extra={"deprecated": True})

    SOURCE_CLASS: ClassVar[SourceClass] = SourceClass.CLOUD
    DETECTION: ClassVar[Optional[Detection]] = Detection.OBSERVED
    VISIBILITY_CEILING: ClassVar[Optional[Visibility]] = Visibility.LIMITED
    OBSERVABLE_FIELDS: ClassVar[frozenset[str]] = frozenset({"service_names"})

    type: Literal["GCP"] = "GCP"
    gcp_project_id: str = Field(description="GCP project ID")
    gcp_region: str = Field(description="GCP region")
    gcp_reasoning_engine_id: str = Field(
        description="GCP Vertex AI Reasoning Engine ID",
    )
    service_names: List[str] = Field(
        default_factory=list,
        description="Service names associated with this agent. Deprecated and will be "
        "removed; use observations.service_names, which is the one read path for every "
        "variant. Populated at query time from service_name_task_mappings.",
        json_schema_extra={"deprecated": True},
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def vendor(self) -> Optional[str]:
        """The vendor this shape has always meant, named the way the rest name it."""
        return "gcp_vertex"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def address(self) -> Optional[SourceAddress]:
        """The flat GCP fields in the shape every other source uses."""
        return SourceAddress(
            instance=self.gcp_project_id,
            resource_id=self.gcp_reasoning_engine_id,
            scope=self.gcp_region,
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def observations(self) -> AgentObservations:
        return AgentObservations(service_names=self.service_names)


class OTELAgentCreationSource(AgentCreationSourceBase):
    """An agent that instrumented itself; its traces arrived.

    Not a discovery source and not deprecated. There is no upstream system to address.
    """

    SOURCE_CLASS: ClassVar[SourceClass] = SourceClass.OTEL
    DETECTION: ClassVar[Optional[Detection]] = Detection.OBSERVED
    VISIBILITY_CEILING: ClassVar[Optional[Visibility]] = Visibility.FULL
    OBSERVABLE_FIELDS: ClassVar[frozenset[str]] = frozenset({"service_names"})

    type: Literal["OTEL"] = "OTEL"
    service_names: List[str] = Field(
        default_factory=list,
        description="Service names associated with this agent. Deprecated and will be "
        "removed; use observations.service_names. The class is not deprecated, only "
        "this flattened accessor.",
        json_schema_extra={"deprecated": True},
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def vendor(self) -> Optional[str]:
        """None: nothing upstream reported this agent."""
        return None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def address(self) -> Optional[SourceAddress]:
        """None: a self-instrumented agent was not found in an upstream system."""
        return None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def observations(self) -> AgentObservations:
        return AgentObservations(service_names=self.service_names)


class ManualAgentCreationSource(AgentCreationSourceBase):
    """A hand-created task. Nothing to address, nothing observed, no evidence to grade."""

    SOURCE_CLASS: ClassVar[SourceClass] = SourceClass.MANUAL

    type: Literal["MANUAL"] = "MANUAL"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def vendor(self) -> Optional[str]:
        """None: nobody reported this agent, someone typed it in."""
        return None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def address(self) -> Optional[SourceAddress]:
        return None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def observations(self) -> AgentObservations:
        return AgentObservations()


# --- discovery sources ------------------------------------------------------------
#
# Organised by CATEGORY, not by vendor: a new vendor is an enum member, and only a new
# category costs a class. Cloud, SIEM and Endpoint are the epic's own; Network is the
# fourth.


class AgentTraceSource(BaseModel):
    """Where a discovered agent's traces can be read: a connector of this type finds
    them by the locator."""

    connector_type: str = Field(
        description="The connector type that reads the traces, e.g. 'google_cloud_trace'.",
    )
    locator: str = Field(
        description="The value the connector finds the agent's traces by.",
    )
    connector_fields: dict[str, str] = Field(
        default_factory=dict,
        description="The connector's non-secret fields, e.g. its project.",
    )
    secret_fields: dict[str, str] = Field(
        default_factory=dict,
        description="Each secret connector field, mapped to the discovery source "
        "credential that fills it.",
    )


class DiscoveryAgentCreationSource(AgentCreationSourceBase):
    """Base for the discovery categories. Not a union member itself."""

    vendor: str = Field(
        description="Upstream product this came from, e.g. 'splunk_enterprise', "
        "'jamf_pro', 'aws_bedrock'. FREE TEXT, and deliberately not enumerated here: "
        "nothing in this package branches on the vendor -- capability and evidence "
        "ceilings are declared per source class -- so enumerating it would make every "
        "new vendor a release of this package plus a repin in three services. The "
        "registry is app_plane's discovery source type catalog, which is also where "
        "the display name lives. Values are `<platform>_<product>`, always, so a "
        "vendor shipping a second product that could be a source does not force a "
        "rename of the first.",
    )
    address: SourceAddress = Field(
        description="Where to find this agent again upstream. Required: a discovered "
        "agent that cannot be located again is not actionable.",
    )
    observations: AgentObservations = Field(
        default_factory=AgentObservations,
        description="What the source could see. Only fields in `observable_fields()` "
        "are ever populated by this category.",
    )


class CloudAgentCreationSource(DiscoveryAgentCreationSource):
    """An agent a cloud provider enumerates: in its agent runtime, or on one of its VMs.

    - AN AGENT RUNTIME (Bedrock, Vertex AI Agent Engine) lists the agents themselves:
      account or project in ``instance``, region in ``scope``, the agent's id in
      ``resource_id``.
    - A VM (Compute Engine, and EC2 after it) is listed by the provider and carries its
      own software inventory, the payload an endpoint's collector writes, decoded the
      same way. The VM is in ``instance``, where it is (project and zone) in ``scope``,
      and the software in ``resource_kind`` and ``resource_id``: per (software, VM),
      as on an endpoint, so two VMs are never one agent.

    Enumerated rather than searched, so ``address.query`` is absent. Where the agent is
    within the provider is part of the address because scanning is multi-account and
    multi-region.
    """

    SOURCE_CLASS: ClassVar[SourceClass] = SourceClass.CLOUD
    DETECTION: ClassVar[Optional[Detection]] = Detection.OBSERVED
    VISIBILITY_CEILING: ClassVar[Optional[Visibility]] = Visibility.LIMITED
    OBSERVABLE_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            # an agent runtime's own description of the agent
            "version",
            "service_names",
            "host_group",
            # a VM's software inventory, and the provider's record of the VM. An agent
            # runtime's action groups or service account scopes would be `permissions`
            # too, once a connector is verified to fetch them.
            "install_path",
            "occurrences",
            "host_name",
            "os_version",
            "permissions",
            "classification",
        },
    )

    type: Literal["CLOUD"] = "CLOUD"

    trace_source: Optional[AgentTraceSource] = Field(
        default=None,
        description="Where the agent's traces can be read, when the source knows.",
    )

    @model_validator(mode="after")
    def _region_is_part_of_the_address(self) -> "CloudAgentCreationSource":
        """``scope`` is optional on the address but mandatory for this category.

        A cloud agent has no identity without its region -- two regions of one account
        hold two different agents -- and no provider API can be re-called without it.
        A VM's scope is its project and zone, for the same reason.
        Leaving it merely optional moved the problem downstream rather than removing
        it: genai-engine had to paper a missing region over with ``or ""`` to satisfy
        a legacy response model whose ``region`` is a required str. An empty string is
        not a region. Reject it at the boundary instead of inventing one three repos
        away, where the caller can no longer tell an unscanned source from a bug.

        Tightening is free exactly now, while no CLOUD rows are stored. Once they are,
        this same check fails them on read rather than on write.
        """
        if not (self.address.scope or "").strip():
            raise ValueError(
                "a CLOUD source must carry its region (a VM's project and zone) in "
                "address.scope "
                f"(vendor={self.vendor!r}, instance={self.address.instance!r})",
            )
        return self


class SIEMAgentCreationSource(DiscoveryAgentCreationSource):
    """An agent surfaced by a query against the customer's security stack.

    One variant for all three SIEMs, discriminated by ``siem``: the payload is
    identical in every case and only the query language differs, which belongs to the
    connector that runs the query.

    HOW MUCH IT OBSERVES DEPENDS ON WHAT THE CUSTOMER INDEXES, not on the vendor. A
    query over proxy or DNS logs sees a destination and little else, which is what
    every v1 example query does. One over host-enriched data can carry the OS and the
    cloud -- ECS has ``host.os.platform``, ``host.os.version`` and ``cloud.provider``;
    Sentinel's Heartbeat table has ``OSName`` and ``ComputerEnvironment``. Since the
    customer's own query controls the output columns, either is reachable.

    OBSERVABLE_FIELDS below is therefore a ceiling in the fullest sense: it says what a
    SIEM query *can* project, and most will project almost none of it.
    """

    SOURCE_CLASS: ClassVar[SourceClass] = SourceClass.SIEM
    DETECTION: ClassVar[Optional[Detection]] = Detection.INFERRED
    """Right for every v1 query, which are all proxy or DNS log searches: existence is
    deduced from a log record rather than read from an inventory.

    It stops being fixed per class if an inventory feed is ever queried -- Defender for
    Endpoint through Sentinel, or Elastic Agent data -- because that record was
    directly observed and merely transported by the SIEM. At that point detection
    becomes per record, and this ClassVar becomes a ceiling like the two below.
    """

    VISIBILITY_CEILING: ClassVar[Optional[Visibility]] = Visibility.LIMITED
    OBSERVABLE_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"host_name", "os_version", "service_names"},
    )

    type: Literal["SIEM"] = "SIEM"


class EndpointAgentCreationSource(DiscoveryAgentCreationSource):
    """One agent observed on one managed endpoint.

    Grain is per (software, device): ``address.instance`` is the device and
    ``address.resource_id`` the software, because the Discovery list shows a row per
    machine.

    What it fills comes from three places: the collector's on-disk output, the MDM's
    device record, and the collector's catalog.

    Where the collector's six output columns land, so none is unaccounted for:

    ========  =============================================
    column    carried as
    ========  =============================================
    kind      ``address.resource_kind``
    id        ``address.resource_id``
    ver       ``observations.version``
    loc       ``observations.install_path``
    perms     ``observations.permissions``
    extra     nothing -- see below
    ========  =============================================

    ``extra`` means a different thing per kind (browser type, image size, deb arch,
    unit state, listening address) and a field here means one thing for every source.
    The listening address is the one value in it worth its own field eventually.

    The table describes the row that speaks for the record. Every row that proved it --
    each running version, each profile an extension is in -- is one of
    ``observations.occurrences``, as its ``kind``, ``loc`` and ``ver``.

    ``scan`` rows must never arrive: that kind marks a branch that could not look, not
    an agent that was found.

    A one-shot scan sees the machine, not behaviour over time. Anything needing
    persistent event capture -- outbound destinations, connection counts -- is out of
    reach until osqueryd runs with the audit subsystem, which would put code signing,
    notarization and PPPC on the critical path.
    """

    SOURCE_CLASS: ClassVar[SourceClass] = SourceClass.ENDPOINT
    DETECTION: ClassVar[Optional[Detection]] = Detection.OBSERVED
    VISIBILITY_CEILING: ClassVar[Optional[Visibility]] = Visibility.LIMITED
    OBSERVABLE_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            # collector, on disk
            "install_path",
            "occurrences",
            "version",
            # MDM device record
            "host_name",
            "host_group",
            "os_version",
            "assigned_user",
            # declared by the artifact itself, browser extensions today
            "permissions",
            # collector's catalog
            "classification",
        },
    )

    type: Literal["ENDPOINT"] = "ENDPOINT"


class NetworkDestination(BaseModel):
    """One inference destination a network source was seen calling.

    Only what stays true of the destination between scans: the host and who serves it.
    A record's creation source is kept as first reported -- GenAI Engine never rewrites
    a task's creation source from a later scan -- so a per-scan count or time here
    would be served unchanged forever. When the source last called anything is the
    record's provenance ``last_seen``, which moves with every scan. The provider is
    the connector's name for who serves the host -- its catalog's, or the source's own
    entry for a host or range it added -- and free text for the same reason ``vendor``
    is.
    """

    host: str = Field(
        min_length=1,
        description="Destination as the log named it: a hostname, lowercased and "
        "without a trailing dot, or an IP address.",
    )
    provider: str = Field(
        min_length=1,
        description="Who serves it, e.g. 'OpenAI', 'Amazon Bedrock', or the source's "
        "own host or CIDR entry it matched.",
    )

    @field_validator("host")
    @classmethod
    def _host_is_canonical(cls, value: str) -> str:
        """Lowercase, without a trailing dot, so one destination is one entry.

        `API.OpenAI.com.` and `api.openai.com` are the same host; kept apart, they
        would list one destination twice and break grouping by host.
        """
        host = value.strip().rstrip(".").lower()
        if not host:
            raise ValueError("a destination host must not be blank")
        return host

    @field_validator("provider")
    @classmethod
    def _provider_must_not_be_blank(cls, value: str) -> str:
        provider = value.strip()
        if not provider:
            raise ValueError("a destination provider must not be blank")
        return provider


class NetworkAgentCreationSource(DiscoveryAgentCreationSource):
    """An internal host seen sending traffic to a host that serves model inference.

    Read off network logs -- DNS query logs, flow logs, proxy or firewall logs -- by a
    connector that extracts a source and a destination from each line and matches the
    destination against known inference hosts. The record is the SOURCE HOST, not the
    agent: a network log shows that something called a provider, never which process
    did or what it is.

    NOT A SIEM, though both read logs. A SIEM source runs the customer's own query and
    reports whatever columns it projects; a network source owns the matching and reads
    one fixed kind of evidence, a connection or a lookup, so what it can fill is
    narrower and fixed by the class: the host it saw and the network that host is in.

    THE ADDRESS IS THE HOST, AND EVERY PART OF IT IS STABLE. The creation source is
    frozen when a task is minted, and GenAI Engine and the ML engine match a later
    report to it on the whole address, so a field that differs between two logs of
    one host would split it in two:

    =============  =======================  ==================  ================
    resource_kind  instance                 scope               resource_id
    =============  =======================  ==================  ================
    workload       the workload name        account/region, or  the workload name
                                            the project
    instance       the VM id                same                the VM id
    eni            the interface id         same                the interface id
    ip             the network (VPC) id     same                the address
    =============  =======================  ==================  ================

    - ``resource_kind`` is required: an instance id and an address are otherwise
      indistinguishable strings of very different strength (see NetworkHostKind).
    - ``instance`` is the host itself (the workload, VM or interface), as on a
      VM-hosted cloud record, never the account: records are told apart by ``instance``, so an account there would make
      every host in it look alike. Only an address, which means nothing outside its
      network, is placed in its network.
    - ``scope`` is required and is where the host is -- account and region, or project
      -- which every log line of the host agrees on. Never the VPC for an instance or
      an interface: some logs carry it and others do not, and a scope present in one
      scan and absent in the next makes the same host two records. A line naming only
      an address and no network cannot be placed, and the connector drops it rather
      than guess.

    The VPC a host is in is ``host_group``, an observation, so it can be shown without
    being identity. ``destinations`` is what the source called, which only this class
    can see and which is the evidence itself, so it is a field of the class rather than
    of the shared AgentObservations. Empty by default, so a record without it still
    validates.

    A GATEWAY CALLER IS THE SECOND SHAPE, told apart by ``resource_kind`` (a
    NetworkCallerKind rather than a NetworkHostKind). An AI gateway learns of an agent
    from its traffic too, but sees the caller, not its host:

    =================  ===============  =====  ===============================
    resource_kind      instance         scope  resource_id
    =================  ===============  =====  ===============================
    agent_id           the gateway      --     the agent id
    virtual_key        the gateway      --     the gateway's id or hash for it
    consumer           the gateway      --     the consumer id
    client_address     the gateway      --     the address
    =================  ===============  =====  ===============================

    - ``identity_basis`` is required and must fit the kind, so a caller record cannot
      be mistaken for a host record or claim more than its kind allows.
    - ``scope`` is unset: a team or workspace can change between scans, and anything
      in the address is identity. The team is observed as ``host_group``.
    - Detection is per record: a registry row or an issued credential is observed,
      a claimed id or a bare address is inferred.
    - A caller fills only ``host_group``. No client addresses, which change on every
      scan while the creation source does not, and no end user: one agent serves many,
      often the gateway owner's own customers, and that is personal data no review has
      covered.
    - Never a raw credential: a caller id that looks like a live key is refused,
      whatever the identity basis.
    """

    SOURCE_CLASS: ClassVar[SourceClass] = SourceClass.NETWORK
    DETECTION: ClassVar[Optional[Detection]] = Detection.INFERRED
    VISIBILITY_CEILING: ClassVar[Optional[Visibility]] = Visibility.LIMITED
    OBSERVABLE_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"host_name", "host_group"},
    )

    CALLER_OBSERVABLE_FIELDS: ClassVar[frozenset[str]] = frozenset({"host_group"})

    type: Literal["NETWORK"] = "NETWORK"
    identity_basis: Optional[IdentityBasis] = Field(
        default=None,
        description="What a gateway caller record's identity rests on; required on "
        "one, absent on a host record. See IdentityBasis.",
    )
    destinations: List[NetworkDestination] = Field(
        default_factory=list,
        description="Inference destinations this host called, with who serves each. "
        "As first reported; when the host last called is provenance's last_seen.",
        max_length=MAX_NETWORK_DESTINATIONS,
    )

    @field_validator("destinations")
    @classmethod
    def _one_entry_per_destination(
        cls,
        value: List[NetworkDestination],
    ) -> List[NetworkDestination]:
        """Destinations are aggregated per host, so a host appears once."""
        hosts = [d.host for d in value]
        if len(hosts) != len(set(hosts)):
            raise ValueError("destinations must name each host once")
        return value

    def is_caller(self) -> bool:
        """Whether this is a gateway caller record rather than a host record."""
        return self.address.resource_kind in _BASES_BY_CALLER_KIND

    def record_detection(self) -> Optional[Detection]:
        if self.identity_basis in (
            IdentityBasis.REGISTERED_AGENT,
            IdentityBasis.CREDENTIAL,
        ):
            return Detection.OBSERVED
        return Detection.INFERRED

    def record_observable_fields(self) -> frozenset[str]:
        if self.is_caller():
            return self.CALLER_OBSERVABLE_FIELDS
        return self.OBSERVABLE_FIELDS

    @model_validator(mode="after")
    def _the_address_fits_the_shape(self) -> "NetworkAgentCreationSource":
        """Enforce the address rules above, which identity matching depends on."""
        if self.is_caller():
            return self._check_caller()
        return self._check_host()

    def _check_host(self) -> "NetworkAgentCreationSource":
        address = self.address
        kinds = [k.value for k in NetworkHostKind] + list(_BASES_BY_CALLER_KIND)
        if address.resource_kind not in kinds:
            raise ValueError(
                f"a network record's address.resource_kind must be one of {kinds} "
                f"(got {address.resource_kind!r})",
            )
        if self.identity_basis is not None:
            raise ValueError("a network host record carries no identity_basis")
        if not (address.scope or "").strip():
            raise ValueError(
                "a network record must carry address.scope: where the host is, its "
                "account and region or its project",
            )
        is_address = address.resource_kind == NetworkHostKind.IP.value
        if not is_address and address.instance != address.resource_id:
            raise ValueError(
                "a network record for a workload, instance or interface carries it in "
                "address.instance as well as address.resource_id, not the account",
            )
        if is_address and address.instance == address.resource_id:
            raise ValueError(
                "a network record for an address carries its network in "
                "address.instance, since an address means nothing outside it",
            )
        return self

    def _check_caller(self) -> "NetworkAgentCreationSource":
        address = self.address
        kind = address.resource_kind or ""
        allowed = _BASES_BY_CALLER_KIND[kind]
        if self.identity_basis not in allowed:
            raise ValueError(
                f"a {kind} caller record needs identity_basis in "
                f"{sorted(b.value for b in allowed)} (got {self.identity_basis!r})",
            )
        if address.scope is not None:
            raise ValueError(
                "a gateway caller record leaves address.scope unset; a team or "
                "workspace goes in observations.host_group",
            )
        if self.destinations:
            raise ValueError(
                "a gateway caller record carries no destinations; the models it was "
                "served go in llm_models on the record",
            )
        if address.query is not None:
            raise ValueError("a gateway caller record carries no address.query")
        # Every caller, not only credential-based ones: a claimed agent id is whatever
        # the caller sent, and could be a key pasted into the wrong header.
        if address.resource_id.strip().startswith(RAW_CREDENTIAL_PREFIXES):
            raise ValueError(
                "resource_id looks like a raw credential; use the gateway's id or a "
                "hash of the key",
            )
        extra = {
            name
            for name in AgentObservations.model_fields
            if getattr(self.observations, name) not in (None, [], {})
        } - self.CALLER_OBSERVABLE_FIELDS
        if extra:
            raise ValueError(
                f"a gateway caller record fills only host_group (got {sorted(extra)})",
            )
        return self


# Union type for creation source. The north star is six members -- CLOUD, SIEM,
# ENDPOINT, NETWORK, OTEL, MANUAL -- plus deprecated GCP.
#
# The discriminator is EXPLICIT. Without it, a payload with an unknown tag, or one
# whose fields happen to fit a neighbour, validates as the wrong member and silently
# drops everything it carried. It also makes the OpenAPI output a discriminated
# `oneOf`, so generated clients dispatch on the tag rather than trying each member.
AgentCreationSourceUnion = Annotated[
    Union[
        GCPAgentCreationSource,
        OTELAgentCreationSource,
        ManualAgentCreationSource,
        CloudAgentCreationSource,
        SIEMAgentCreationSource,
        EndpointAgentCreationSource,
        NetworkAgentCreationSource,
    ],
    Field(discriminator="type"),
]


class AgentCreationSource(RootModel[AgentCreationSourceUnion]):
    pass


# The creation sources a SCAN can report, narrower than the union a task can carry.
# OTEL and MANUAL are not things a scan finds, and a record claiming to be either would
# mint a task whose provenance says nobody discovered it; deprecated GCP is not an input
# anyone should start using.
#
# Spelled out rather than validated after the fact so the OpenAPI schema -- and therefore
# every generated client built from it -- states what it accepts. It also keeps the wide
# union out of request bodies: `AgentCreationSource` carries computed fields, and FastAPI
# splits a model that holds it into `-Input`/`-Output` variants, renaming a component that
# an existing endpoint already returns. A new discovery category lands here as one more
# member.
DiscoveryCreationSourceUnion = Annotated[
    Union[
        CloudAgentCreationSource,
        SIEMAgentCreationSource,
        EndpointAgentCreationSource,
        NetworkAgentCreationSource,
    ],
    Field(discriminator="type"),
]


def _creation_source_types() -> dict[SourceClass, str]:
    members = get_args(get_args(DiscoveryCreationSourceUnion)[0])
    return {m.SOURCE_CLASS: m.model_fields["type"].default for m in members}


CREATION_SOURCE_TYPE_BY_CLASS: dict[SourceClass, str] = _creation_source_types()
"""The creation-source ``type`` tag each configurable source class reports as.

Derived from DiscoveryCreationSourceUnion, so a consumer that rebuilds a creation
source from a provenance entry's ``source_class`` reads it here rather than keeping its
own copy, which would silently drop a class added later.
"""


DEPRECATED_CREATION_SOURCE_TAGS: frozenset[str] = frozenset({"GCP"})
"""Union tags kept only for backward compatibility, to be removed.

Declared so deprecations cannot accumulate unnoticed: every entry needs a named
successor and a reason it cannot go yet. Consumers that want to warn on legacy input
can check membership rather than hard-coding a tag.

  GCP -> CloudAgentCreationSource(vendor="gcp_vertex")
"""


def detection_for(source: AgentCreationSource) -> Optional[Detection]:
    """How this source knows the agent is there.

    Per record, so a class whose records differ in strength answers for each. Unwraps
    the RootModel so callers do not have to reach through it.
    """
    return source.root.record_detection()


def visibility_ceiling(source: AgentCreationSource) -> Optional[Visibility]:
    """The most this source's class could ever see."""
    return source.root.VISIBILITY_CEILING


# --- provenance -------------------------------------------------------------------


class ProvenanceSource(BaseModel):
    """One source's contribution to a task's provenance.

    Provenance holds a list of these rather than scalars beside a list of source
    classes: with scalars, an agent corroborated by two sources has two entries in
    found_by but one address, and nothing says which source it belongs to.
    """

    source_class: SourceClass = Field(
        description="Where this contribution was observed from.",
    )
    source_id: Optional[UUID] = Field(
        default=None,
        description="The Discovery Source behind it. Absent for agents predating "
        "discovery, and retained after a source is deleted.",
    )
    vendor: Optional[str] = Field(
        default=None,
        description="Upstream product behind this contribution, e.g. "
        "'splunk_enterprise'. Same value and same registry as the record's `vendor`. "
        "Absent for OTEL and manual agents, which have no upstream product.",
    )
    address: Optional[SourceAddress] = Field(
        default=None,
        description="Where upstream this came from -- the same type the creation source "
        "carries, so a record and its task address the system identically. Absent for "
        "OTEL and manual agents.",
    )
    observations: Optional[AgentObservations] = Field(
        default=None,
        description="What the source saw of this record at its latest report, with "
        "`previous_version` kept across reports. The task's creation source holds what "
        "the first report saw and is never rewritten, so a record's current version is "
        "read here. Absent from entries recorded before it was stored.",
    )
    last_seen: Optional[datetime] = Field(
        default=None,
        description="When this source last observed the agent -- the discovered "
        "record's own `last_seen`, not when a scan last reported it. Evidence recency "
        "rather than scan recency: a source can keep reporting an agent it has not "
        "actually seen for weeks. Only ever moves forward, so an out-of-order batch "
        "cannot make an agent look staler than it is. Absent for OTEL, manual and "
        "legacy GCP agents, which carry no discovery record.",
    )
    external_id: Optional[str] = Field(
        default=None,
        description="The source's own identifier for the record behind this entry -- "
        "the record's `external_id`, canonical and never reconciled across sources. "
        "With `source_id` it names exactly one record, which is what a consumer keys "
        "that record's evidence on. Absent for OTEL, manual and legacy GCP agents, "
        "which carry no discovery record, and from producers that predate it.",
    )
    last_scanned: Optional[datetime] = Field(
        default=None,
        description="When a scan of this source last reported the record: scan "
        "recency on the reporting engine's clock, where `last_seen` is evidence "
        "recency on the source's. The same fact as `Evidence.last_scanned`, which "
        "staleness is derived from. Absent for OTEL, manual and legacy GCP agents, "
        "and from producers that predate it.",
    )
    trace_source: Optional[AgentTraceSource] = Field(
        default=None,
        description="Where the agent's traces can be read, as the source reported.",
    )

    @classmethod
    def from_creation_source(
        cls,
        source: AgentCreationSource,
        *,
        source_id: Optional[UUID] = None,
        last_seen: Optional[datetime] = None,
        external_id: Optional[str] = None,
        last_scanned: Optional[datetime] = None,
    ) -> "ProvenanceSource":
        """Build an entry from the record that produced it.

        The single place a creation source becomes a provenance entry, so source_class,
        vendor and address cannot be derived one way here and another in a consumer.
        The keyword arguments are what the creation source itself does not carry: the
        configured source, the discovered record's identifier and sighting, and when a
        scan last reported it.

        The observations are copied, not shared: GenAI Engine sets `previous_version`
        on the entry, and on a shared object that would also rewrite the creation
        source, which is never rewritten. The entry's `previous_version` is the
        record's, which is always absent; keeping one across reports means merging
        against the entry already held, which only the caller has.
        """
        trace_source = getattr(source.root, "trace_source", None)
        return cls(
            source_class=source.root.SOURCE_CLASS,
            source_id=source_id,
            vendor=source.root.vendor,
            address=source.root.address,
            observations=source.root.observations.model_copy(deep=True),
            last_seen=last_seen,
            external_id=external_id,
            last_scanned=last_scanned,
            trace_source=trace_source.model_copy(deep=True) if trace_source else None,
        )


class Provenance(BaseModel):
    """Where an agent was found and what it runs on.

    The single source of truth for both: there is no flat ``infrastructure`` enum
    beside it and no standalone ``location`` object. Set on the task at resolution
    time and served through the API intact.
    """

    sources: list[ProvenanceSource] = Field(
        min_length=1,
        description="Every source that has reported this agent, one entry each. Grows "
        "as sources corroborate.",
    )
    runs_on: RunsOn = Field(
        default=RunsOn.UNKNOWN,
        description="Deployment substrate the agent runs on. Scalar, unlike sources: "
        "where an agent runs is one fact even when several sources report it, and the "
        "more specific answer wins. Defaults to UNKNOWN, which for a SIEM row is "
        "usually the honest answer and for a managed laptop is simply correct.",
    )
    platform: Optional[Platform] = Field(
        default=None,
        description="OS the agent runs on, paired with `runs_on` rather than folded "
        "into it: neither implies the other, since a darwin machine can be a managed "
        "laptop or an EC2 Mac instance. Not endpoint-only -- a SIEM query over "
        "host-enriched data can project it, ECS calls it `host.os.platform` with these "
        "same values, though a proxy-log query cannot. Absent when the query did not "
        "carry it: a column always populated with a guess is worse than one honestly "
        "empty.",
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def source_classes(self) -> list[SourceClass]:
        """Distinct source classes behind this agent, in first-seen order.

        Derived so it cannot disagree with ``sources``, and serialized because it backs
        the inventory's "Found by" column and filter.
        """
        return list(dict.fromkeys(entry.source_class for entry in self.sources))


class TaskMetadata(BaseModel):
    """Metadata for a task. Stored as JSON in tasks.task_metadata.

    Format: {"creation_source": {"type": "SIEM", ...}}

    Where an agent runs comes from Provenance's ``runs_on``, not from
    ``creation_source.type``. Service names are readable from
    ``creation_source.observations.service_names`` for every variant.
    """

    creation_source: Optional[AgentCreationSource] = Field(
        default=None,
        description="Information about how this task/agent was created",
    )


class EnrichedAgentMetadata(TypedDict):
    """Type definition for agent metadata extracted from spans."""

    tools: list[Tool]
    sub_agents: list[SubAgent]
    models: list[LLMModel]
    data_sources: list[DataSource]
    num_spans: int


class EnrichedTaskResponse(BaseModel):
    """Response model for agent-tasks endpoint with enriched metadata."""

    id: str = Field(description="Task ID")
    name: str = Field(description="Task name")
    created_at: datetime = Field(description="Task creation timestamp")
    updated_at: datetime = Field(description="Task last update timestamp")
    is_autocreated: bool = Field(
        default=False,
        description="Whether this task was auto-created (vs manually created)",
    )
    creation_source: Optional[AgentCreationSource] = Field(
        default=None,
        description="Information about how this task/agent was created",
    )
    last_fetched: Optional[datetime] = Field(
        default=None,
        description="End time of the newest trace GenAI Engine holds for this task; null if it has none",
    )
    tools: Optional[List[Tool]] = Field(
        default=None,
        description="Tools used by this agent (computed from spans)",
    )
    sub_agents: Optional[List[SubAgent]] = Field(
        default=None,
        description="Sub-agents used by this agent (computed from spans)",
    )
    models: Optional[List[LLMModel]] = Field(
        default=None,
        description="Models used by this agent (computed from spans)",
    )
    data_sources: Optional[List[DataSource]] = Field(
        default=None,
        description="Data sources used by this agent (computed from spans)",
    )
    num_spans: Optional[int] = Field(
        default=None,
        description="Number of spans associated with this task",
    )
    trace_count: Optional[int] = Field(
        default=None,
        ge=0,
        description="Number of traces GenAI Engine holds for this task; null if not computed",
    )
    inference_count: Optional[int] = Field(
        default=None,
        ge=0,
        description="Number of inferences GenAI Engine holds for this task; null if not computed",
    )
    last_activity_at: Optional[datetime] = Field(
        default=None,
        description=(
            "The later of the newest trace's end time and the newest inference's creation "
            "time for this task; null if it has neither, or if not computed. The counts "
            "tell the two apart"
        ),
    )
    rules: List[RuleResponse] = Field(
        default_factory=list,
        description="Rules associated with this task",
    )
