from typing import Any, Literal, Self

from pydantic import AliasChoices, BaseModel, Field, SecretStr, field_validator, model_validator
from urllib.parse import urlparse, urlsplit


class Message(BaseModel):
    role: str
    content: str


class RagSettings(BaseModel):
    top_k: int = 20
    rerank_top_n: int = 3
    rerank_candidate_limit: int | None = Field(default=None, ge=1, le=256)
    max_tokens: int = 4096
    temperature: float = 0.4
    parent_target_tokens: int = 520
    parent_max_tokens: int = 650
    child_target_tokens: int = 110
    child_max_tokens: int = 150
    child_overlap_tokens: int = 0
    context_tokens: int = 32768
    evidence_required: bool = False
    conversation_memory: bool = True
    trace_persistence: bool = True
    hierarchical_context: bool = True
    layout_evidence: bool = True
    evidence_ledger: bool = True
    coverage_selection: bool = True
    gap_retrieval: bool = True
    verified_answer_repair: bool = True
    no_answer_min_confidence: float = 0.35
    no_answer_min_rerank_score: float = 0.15
    no_answer_min_vector_score: float = 0.05
    no_answer_min_source_count: int = 1
    # Accepted for one compatibility release, but intentionally omitted from
    # serialized settings and all active chunking/config hashes.
    chunk_size: int | None = Field(default=None, exclude=True, deprecated=True)
    chunk_overlap: int | None = Field(default=None, exclude=True, deprecated=True)
    full_context: bool | None = Field(default=None, exclude=True, deprecated=True)

    @field_validator("top_k")
    @classmethod
    def validate_top_k(cls, value: int) -> int:
        if value < 1 or value > 100:
            raise ValueError("top_k must be between 1 and 100")
        return value

    @field_validator("rerank_top_n")
    @classmethod
    def validate_rerank_top_n(cls, value: int) -> int:
        if value < 1 or value > 20:
            raise ValueError("rerank_top_n must be between 1 and 20")
        return value

    @field_validator("max_tokens")
    @classmethod
    def validate_max_tokens(cls, value: int) -> int:
        if value < 16 or value > 8192:
            raise ValueError("max_tokens must be between 16 and 8192")
        return value

    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, value: float) -> float:
        if value < 0 or value > 2:
            raise ValueError("temperature must be between 0 and 2")
        return value

    @field_validator("parent_target_tokens", "parent_max_tokens", "child_target_tokens", "child_max_tokens")
    @classmethod
    def validate_chunk_limits(cls, value: int) -> int:
        if value < 32 or value > 4000:
            raise ValueError("chunk token limits must be between 32 and 4000")
        return value

    @field_validator("child_overlap_tokens")
    @classmethod
    def validate_child_overlap(cls, value: int) -> int:
        if value < 0 or value > 1000:
            raise ValueError("child_overlap_tokens must be between 0 and 1000")
        return value

    @field_validator("context_tokens")
    @classmethod
    def validate_context_tokens(cls, value: int) -> int:
        if value < 4096 or value > 131072:
            raise ValueError("context_tokens must be between 4096 and 131072")
        return value

    @field_validator("no_answer_min_confidence", "no_answer_min_rerank_score", "no_answer_min_vector_score")
    @classmethod
    def validate_threshold(cls, value: float) -> float:
        if value < 0 or value > 2:
            raise ValueError("thresholds must be between 0 and 2")
        return value

    @field_validator("no_answer_min_source_count")
    @classmethod
    def validate_source_count(cls, value: int) -> int:
        if value < 0 or value > 10:
            raise ValueError("no_answer_min_source_count must be between 0 and 10")
        return value


class IngestRequest(BaseModel):
    path: str
    force_text: bool = False


class ExpectedDocumentVersion(BaseModel):
    document_id: str = Field(pattern=r"\S")
    content_hash: str = Field(pattern=r"\S")
    active_generation: str = Field(pattern=r"\S")


class QueryRequest(BaseModel):
    prompt: str
    document_ids: list[str] | None = Field(default=None, max_length=2000)
    expected_document_versions: list[ExpectedDocumentVersion] | None = Field(
        default=None, min_length=2, max_length=10,
    )
    private: bool = False
    regenerate_message_id: str | None = None
    request_id: str | None = None
    model: str = ""
    conversation_id: str | None = None
    retrieval_scope: Literal["auto", "off", "low", "medium", "high"] = "medium"
    response_effort: Literal["quick", "balanced", "thorough", "research"] = "balanced"
    history: list[Message] = Field(default_factory=list)
    settings: RagSettings | None = None

    @model_validator(mode="after")
    def validate_review_selection(self) -> Self:
        versions = self.expected_document_versions
        if versions is not None:
            selected = self.document_ids or []
            reviewed = {version.document_id for version in versions}
            if len(reviewed) != len(versions) or len(reviewed) != len(selected) or reviewed != set(selected):
                raise ValueError("Each selected document must have exactly one reviewed version.")
        return self


class LoadModelRequest(BaseModel):
    model: str = ""


class LlamaServerSettings(BaseModel, frozen=True):
    managed: bool = False
    managed_model: Literal["qwen", "qwen_vision", "astabrief"] = "qwen"
    api_format: Literal["llama_cpp", "openai", "compatible"] = "llama_cpp"
    # A credential belongs to this immutable destination for one process only.
    # Settings, API responses and event payloads all use Pydantic serialization.
    api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    server_url: str = "http://127.0.0.1:8080"
    allow_remote: bool = False
    model_name: str = "External llama.cpp server"
    context_tokens: int | None = None

    @property
    def cloud(self) -> bool:
        return self.api_format != "llama_cpp"

    @field_validator("server_url")
    @classmethod
    def validate_server_url(cls, value: str) -> str:
        clean = value.strip().rstrip("/")
        parsed = urlparse(clean)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("server_url must be a complete http:// or https:// URL, including its port.")
        if parsed.username is not None or parsed.password is not None or "?" in clean or "#" in clean:
            raise ValueError("Server URLs cannot include credentials, a query or fragment.")
        if any(char.isspace() or char == "\\" for char in clean) or parsed.port == 0:
            raise ValueError("Invalid server URL.")
        return clean

    @model_validator(mode="after")
    def validate_provider(self) -> Self:
        if not self.managed and self.managed_model != "qwen":
            raise ValueError("Choose a managed model only for a local managed server.")
        if not self.cloud:
            if self.api_key is not None:
                raise ValueError("Only Cloud API settings accept a key.")
            return self
        if self.managed or not self.context_tokens or self.model_name == "External llama.cpp server":
            raise ValueError("Choose a cloud model ID and its context limit.")
        if self.api_format == "openai" and self.server_url != "https://api.openai.com/v1":
            raise ValueError("Use the official OpenAI API base URL.")
        endpoint = urlsplit(self.server_url)
        if not self.local and endpoint.scheme != "https":
            raise ValueError("Remote cloud APIs require HTTPS.")
        if not self.server_url.isascii() or not self.server_url.isprintable():
            raise ValueError("Use a printable ASCII API base URL.")
        if any(part in {".", ".."} for part in endpoint.path.split("/")) or "%" in self.server_url:
            raise ValueError("Use a plain API base URL without path traversal or URL escapes.")
        if endpoint.path.lower().endswith(("/chat/completions", "/responses", "/models")):
            raise ValueError("Enter the API base URL, excluding the operation name.")
        return self

    @property
    def api_base(self) -> str:
        """Cloud settings name a versioned base. Bare server origins default to v1."""
        if self.cloud and urlsplit(self.server_url).path:
            return self.server_url
        return self.server_url + "/v1"

    @property
    def local(self) -> bool:
        from ipaddress import ip_address

        host = urlparse(self.server_url).hostname
        if host == "localhost":
            return True
        try:
            return ip_address(host).is_loopback
        except ValueError:
            return False

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        return value.strip()[:160] or "External llama.cpp server"

    @field_validator("context_tokens")
    @classmethod
    def validate_context_tokens(cls, value: int | None) -> int | None:
        if value is not None and not 4096 <= value <= 1_000_000:
            raise ValueError("context_tokens must be between 4096 and 1000000.")
        return value

class DocumentUpdateRequest(BaseModel):
    display_name: str | None = None


class TagRequest(BaseModel):
    tag: str


class SourceAsset(BaseModel):
    asset_id: str
    page_number: int
    bounding_box: tuple[float, float, float, float] | None = None
    mime_type: str
    caption: str | None = None
    width: int | None = None
    height: int | None = None
    url: str


class TableCellCitation(BaseModel):
    """Exact, display-safe cell evidence attached to a normal source tag."""

    cell_ref: str
    row_index: int
    column_index: int
    raw_value: str
    normalized_value: str | None = None
    value_type: str | None = None
    unit: str | None = None
    header_ref: str | None = None
    header: str | None = None
    sheet_name: str | None = None
    page_number: int | None = None
    bounding_box: tuple[float, float, float, float] | None = None


class SourceChunk(BaseModel):
    rank: int
    source_id: str | None = None
    doc_id: str
    document_version: str | None = None
    doc_name: str
    chunk_id: str
    parent_id: str | None = None
    source_kind: str | None = None
    score: float
    final_score: float | None = None
    snippet: str
    evidence_text: str | None = None
    vector_score: float | None = None
    lexical_score: float | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None
    reranker_raw_score: float | None = None
    listwise_rank: int | None = None
    subquery_id: str | None = None
    block_type: str | None = None
    section_heading: str | None = None
    heading_path: list[str] = Field(default_factory=list)
    page_number: int | None = None
    page_end: int | None = None
    block_index: int | None = None
    bounding_box: tuple[float, float, float, float] | None = None
    table_id: str | None = None
    table_title: str | None = None
    sheet_name: str | None = None
    table_bounding_box: tuple[float, float, float, float] | None = None
    cell_refs: list[str] = Field(default_factory=list)
    verification_cell_refs: list[str] = Field(default_factory=list)
    header_refs: list[str] = Field(default_factory=list)
    cells: list[TableCellCitation] = Field(default_factory=list)
    table_operation: str | None = None
    table_result: list[dict[str, Any]] = Field(default_factory=list)
    element_ids: list[str] = Field(default_factory=list)
    provenance: dict = Field(default_factory=dict)
    context_assembly: dict = Field(default_factory=dict)
    context_selection: dict = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    requirement_ids: list[str] = Field(default_factory=list)
    retrieval_round: int = 0
    triggering_gap: str | None = None
    assets: list[SourceAsset] = Field(default_factory=list)


class QueryEnvelope(BaseModel):
    sources: list[SourceChunk]


class GoldEvidence(BaseModel):
    """A stable, human-curated evidence target for one evaluation case.

    Document and chunk identifiers are optional because benchmark manifests can
    be authored before a clean corpus is ingested. ``text_contains`` provides a
    content-stable fallback that the benchmark resolver converts to concrete
    chunk identifiers after ingestion.
    """

    id: str
    source_kind: Literal["text", "table", "cell", "asset"] = "text"
    doc_id: str | None = None
    document_version: str | None = None
    chunk_id: str | None = None
    text_contains: list[str] = Field(default_factory=list)
    page_number: int | None = None
    table_id: str | None = None
    cell_refs: list[str] = Field(default_factory=list)
    asset_id: str | None = None


class EvalRequirement(BaseModel):
    """A deterministic answer requirement used by the primary benchmark judge."""

    id: str
    description: str
    evidence_ids: list[str] = Field(default_factory=list)
    required_terms: list[str] = Field(default_factory=list)
    match_mode: Literal["all", "any"] = "all"


class NumericAssertion(BaseModel):
    """An expected numeric value with an explicit absolute tolerance and unit."""

    id: str
    expected_value: float
    tolerance: float = Field(default=0.0, ge=0.0)
    unit: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class EvalItem(BaseModel):
    """One backward-compatible retrieval or end-to-end scientific RAG case."""

    id: str
    question: str
    expected_doc_ids: list[str] = Field(default_factory=list)
    document_id_map: dict[str, str] = Field(
        default_factory=dict, exclude=True,
        validation_alias=AliasChoices("document_id_map", "_resolved_doc_ids_by_key"),
        description="Manifest keys mapped to the indexed document IDs in expected_doc_ids.",
    )
    expected_chunk_ids: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    tags: list[str] = Field(default_factory=list)
    domain: str = "unspecified"
    category: str = "direct_fact"
    response_effort: Literal["quick", "balanced", "thorough"] = "balanced"
    gold_evidence: list[GoldEvidence] = Field(default_factory=list)
    requirements: list[EvalRequirement] = Field(default_factory=list)
    accepted_answers: list[str] = Field(default_factory=list)
    numeric_assertions: list[NumericAssertion] = Field(default_factory=list)
    expected_refusal: bool = False
    expected_contradiction: bool = False
    run_in_both_modes: bool = Field(
        default=False,
        description="Execute one additional answer using the alternate Standard/Thorough mode.",
    )
    latency_sentinel: bool = Field(
        default=False,
        description="Execute this case three times for latency variance without duplicate grading.",
    )

    @model_validator(mode="after")
    def resolve_evidence_documents(self) -> Self:
        """Store gold labels in the same ID space as the captured sources."""
        if not self.document_id_map:
            return self
        expected = set(self.expected_doc_ids)
        resolved = []
        for target in self.gold_evidence:
            key = target.doc_id
            if key is None:
                resolved.append(target)
                continue
            doc_id = self.document_id_map.get(key, key)
            if not doc_id or doc_id not in expected:
                raise ValueError("Gold evidence must resolve to an expected document.")
            if key in expected and key != doc_id:
                raise ValueError("A manifest key cannot override an indexed document ID.")
            resolved.append(target.model_copy(update={"doc_id": doc_id}))
        self.gold_evidence = resolved
        return self


class EvalRunRequest(BaseModel):
    """Request a retrieval evaluation, optionally grading captured answers."""

    evals: list[EvalItem]
    pipeline: str = "hybrid_rerank"
    top_k: int = Field(default=10, ge=1, le=100)
    answers: dict[str, str] = Field(default_factory=dict)
    sources: dict[str, list[dict[str, Any]]] = Field(
        default_factory=dict,
        description="Exact sources emitted by answer generation; omitted for retrieval-only evaluation.",
    )
    run_meta: dict = Field(default_factory=dict)
