
import json
from unittest.mock import Mock

import pytest

import rag_pipeline as pipeline_module
from rag_pipeline import RAGPipeline, RAGPipelineError


def make_chunk(
    chunk_id="finance-001:00001",
    doc_id="finance-001",
    content="The company's Q3 revenue was 50 million.",
    allowed_roles=None,
    page_numbers=[2, 3],
):
    if allowed_roles is None:
        allowed_roles = ["finance_manager", "executive"]



    return {
        "chunk_id": chunk_id,
        "content": content,
        "metadata": {
            "doc_id": doc_id,
            "title": "Q3 Financial Report",
            "department": "finance",
            "sensitivity": "restricted",
            "allowed_roles": allowed_roles,
            "file_name": "q3_report.md",
            "source_path": "data/raw/q3_report.md",
            "heading_path": "Financial Results",
            "page_numbers": page_numbers,
        },
        "semantic_score": 0.91,
        "keyword_score": 4.5,
        "semantic_rank": 1,
        "keyword_rank": 2,
        "rrf_score": 0.0325,
    }


class FakeVectorStore:
    def __init__(self):
        self.chunks = []
        self.reset_called = False

    @staticmethod
    def _build_metadata(chunk):
        if not isinstance(chunk, dict) or not chunk.get("chunk_id"):
            raise ValueError("Invalid vector chunk.")

        return {}

    def reset(self):
        self.chunks = []
        self.reset_called = True

    def add_chunks(self, chunks):
        self.chunks.extend(chunks)
        return len(chunks)

    def search(self, query, user_role, top_k=5):
        return []

    def count(self):
        return len(self.chunks)


class FakeBM25Retriever:
    def __init__(self):
        self.chunks = []
        self.reset_called = False

    @staticmethod
    def _prepare_chunk(chunk):
        if not isinstance(chunk, dict) or not chunk.get("chunk_id"):
            raise ValueError("Invalid BM25 chunk.")

        return chunk

    def reset(self):
        self.chunks = []
        self.reset_called = True

    def add_chunks(self, chunks):
        self.chunks.extend(chunks)
        return len(chunks)

    def search(self, query, user_role, top_k=5):
        return []

    def count(self):
        return len(self.chunks)


@pytest.fixture
def vector_store():
    return FakeVectorStore()


@pytest.fixture
def bm25_retriever():
    return FakeBM25Retriever()


@pytest.fixture
def answer_generator():
    generator = Mock()
    generator.generate_answer.return_value = "Generated answer."
    generator.build_user_prompt.return_value = "Test prompt."
    generator.generate_answer_from_prompt.return_value = "Generated answer."
    return generator


@pytest.fixture
def pipeline(
    vector_store,
    bm25_retriever,
    answer_generator,
    tmp_path,
):
    return RAGPipeline(
        vector_store=vector_store,
        bm25_retriever=bm25_retriever,
        answer_generator=answer_generator,
        trace_directory=tmp_path / "traces",
    )


# ---------------------------------------------------------
# Constructor tests
# ---------------------------------------------------------

def test_constructor_accepts_valid_dependencies(
    vector_store,
    bm25_retriever,
    answer_generator,
    tmp_path,
):
    instance = RAGPipeline(
        vector_store=vector_store,
        bm25_retriever=bm25_retriever,
        answer_generator=answer_generator,
        trace_directory=tmp_path,
    )

    assert instance.vector_store is vector_store
    assert instance.bm25_retriever is bm25_retriever
    assert instance.answer_generator is answer_generator
    assert instance.top_k == 5


@pytest.mark.parametrize("invalid_top_k", [0, -1, 1.5, True, "5"])
def test_constructor_rejects_invalid_top_k(invalid_top_k):
    with pytest.raises(RAGPipelineError, match="top_k"):
        RAGPipeline(top_k=invalid_top_k)


def test_constructor_builds_hybrid_retriever_and_qa_engine(pipeline):
    assert pipeline.hybrid_retriever is not None
    assert pipeline.qa_engine is not None


# ---------------------------------------------------------
# Manifest tests
# ---------------------------------------------------------

def test_load_manifest_returns_registered_documents(
    tmp_path,
    monkeypatch,
):
    manifest_path = tmp_path / "manifest.json"
    documents = [
        {
            "file_name": "policy.md",
            "doc_id": "hr-001",
        }
    ]

    manifest_path.write_text(
        json.dumps({"documents": documents}),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        pipeline_module,
        "MANIFEST_PATH",
        manifest_path,
    )

    assert RAGPipeline._load_manifest() == documents


def test_load_manifest_accepts_empty_document_list(
    tmp_path,
    monkeypatch,
):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        '{"documents": []}',
        encoding="utf-8",
    )

    monkeypatch.setattr(
        pipeline_module,
        "MANIFEST_PATH",
        manifest_path,
    )

    assert RAGPipeline._load_manifest() == []


def test_load_manifest_rejects_missing_file(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        pipeline_module,
        "MANIFEST_PATH",
        tmp_path / "missing.json",
    )

    with pytest.raises(RAGPipelineError, match="not found"):
        RAGPipeline._load_manifest()


def test_load_manifest_rejects_invalid_json(
    tmp_path,
    monkeypatch,
):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{invalid", encoding="utf-8")

    monkeypatch.setattr(
        pipeline_module,
        "MANIFEST_PATH",
        manifest_path,
    )

    with pytest.raises(RAGPipelineError, match="invalid JSON"):
        RAGPipeline._load_manifest()


@pytest.mark.parametrize(
    "manifest_content",
    [
        "[]",
        "{}",
        '{"documents": "invalid"}',
        '{"documents": [null]}',
        '{"documents": [{"file_name": ""}]}',
        '{"documents": [{"file_name": "../secret.md"}]}',
        '{"documents": [{"file_name": "folder/policy.md"}]}',
        '{"documents": [{"file_name": "policy.md"}, {"file_name": "POLICY.md"}]}',
    ],
)
def test_load_manifest_rejects_invalid_manifest_entries(
    tmp_path,
    monkeypatch,
    manifest_content,
):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        manifest_content,
        encoding="utf-8",
    )

    monkeypatch.setattr(
        pipeline_module,
        "MANIFEST_PATH",
        manifest_path,
    )

    with pytest.raises(RAGPipelineError):
        RAGPipeline._load_manifest()


# ---------------------------------------------------------
# Ingestion tests
# ---------------------------------------------------------

def configure_ingestion(monkeypatch, documents):
    manifest = [
        {"file_name": file_name}
        for file_name in documents
    ]

    monkeypatch.setattr(
        RAGPipeline,
        "_load_manifest",
        staticmethod(lambda: manifest),
    )

    def fake_load_document(file_name):
        return {"file_name": file_name}

    def fake_chunk_document(document):
        return documents[document["file_name"]]

    monkeypatch.setattr(
        pipeline_module,
        "load_document",
        fake_load_document,
    )
    monkeypatch.setattr(
        pipeline_module,
        "chunk_document",
        fake_chunk_document,
    )


def test_ingest_documents_indexes_all_chunks(
    pipeline,
    vector_store,
    bm25_retriever,
    monkeypatch,
):
    chunks = [
        make_chunk(chunk_id="finance-001:00001"),
        make_chunk(chunk_id="finance-001:00002"),
    ]

    configure_ingestion(
        monkeypatch,
        {"q3_report.md": chunks},
    )

    count = pipeline.ingest_documents()

    assert count == 2
    assert len(vector_store.chunks) == 2
    assert len(bm25_retriever.chunks) == 2
    assert vector_store.reset_called
    assert bm25_retriever.reset_called


def test_ingest_documents_handles_empty_manifest(
    pipeline,
    vector_store,
    bm25_retriever,
    monkeypatch,
):
    configure_ingestion(monkeypatch, {})

    assert pipeline.ingest_documents() == 0
    assert vector_store.reset_called
    assert bm25_retriever.reset_called


def test_ingest_documents_rejects_duplicate_chunk_ids(
    pipeline,
    monkeypatch,
):
    duplicate_chunks = [
        make_chunk(chunk_id="finance-001:00001"),
        make_chunk(chunk_id="finance-001:00001"),
    ]

    configure_ingestion(
        monkeypatch,
        {"q3_report.md": duplicate_chunks},
    )

    with pytest.raises(RAGPipelineError, match="Duplicate chunk ID"):
        pipeline.ingest_documents()


def test_ingest_documents_validates_before_reset(
    pipeline,
    vector_store,
    bm25_retriever,
    monkeypatch,
):
    invalid_chunk = make_chunk()
    invalid_chunk["chunk_id"] = ""

    configure_ingestion(
        monkeypatch,
        {"q3_report.md": [invalid_chunk]},
    )

    with pytest.raises(RAGPipelineError, match="Invalid chunk ID"):
        pipeline.ingest_documents()

    assert not vector_store.reset_called
    assert not bm25_retriever.reset_called


def test_ingest_documents_wraps_document_loading_error(
    pipeline,
    monkeypatch,
):
    configure_ingestion(
        monkeypatch,
        {"q3_report.md": []},
    )

    monkeypatch.setattr(
        pipeline_module,
        "load_document",
        Mock(side_effect=RuntimeError("File read failed.")),
    )

    with pytest.raises(RAGPipelineError, match="Document ingestion failed"):
        pipeline.ingest_documents()


def test_ingest_document_rejects_unregistered_file(
    pipeline,
    monkeypatch,
):
    monkeypatch.setattr(
        pipeline,
        "_load_manifest",
        Mock(return_value=[{"file_name": "policy.md"}]),
    )

    with pytest.raises(RAGPipelineError, match="not registered"):
        pipeline.ingest_document("unknown.md")


def test_ingest_document_rebuilds_registered_corpus(
    pipeline,
    monkeypatch,
):
    monkeypatch.setattr(
        pipeline,
        "_load_manifest",
        Mock(return_value=[{"file_name": "policy.md"}]),
    )
    monkeypatch.setattr(
        pipeline,
        "ingest_documents",
        Mock(return_value=7),
    )

    assert pipeline.ingest_document("policy.md") == 7
    pipeline.ingest_documents.assert_called_once()


# ---------------------------------------------------------
# Source extraction tests
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "page_numbers, expected",
    [
        ("2,3", [2, 3]),
        ("", []),
        ([2, 3], [2, 3]),
        ([3, 2, 2], [2, 3]),
        (None, []),
    ],
)
def test_extract_sources_normalizes_page_numbers(
    page_numbers,
    expected,
):
    chunk = make_chunk(page_numbers=page_numbers)

    sources = RAGPipeline._extract_sources([chunk])

    assert len(sources) == 1
    assert sources[0]["page_numbers"] == expected


def test_extract_sources_removes_duplicate_chunks():
    chunk = make_chunk()

    sources = RAGPipeline._extract_sources([chunk, chunk])

    assert len(sources) == 1


# ---------------------------------------------------------
# Citation tests
# ---------------------------------------------------------

def test_extract_citations_returns_unique_citations():
    answer = (
        "Revenue was 50 million "
        "[Source: finance-001, Chunk: finance-001:00001]. "
        "See also [Source: finance-001, Chunk: finance-001:00001]."
    )

    citations = RAGPipeline._extract_citations(answer)

    assert citations == [
        {
            "doc_id": "finance-001",
            "chunk_id": "finance-001:00001",
        }
    ]


def test_validate_citations_marks_retrieved_citation_valid():
    chunk = make_chunk()

    citations = [
        {
            "doc_id": "finance-001",
            "chunk_id": "finance-001:00001",
        }
    ]

    result = RAGPipeline._validate_citations(
        citations,
        [chunk],
    )

    assert result[0]["valid"] is True


def test_validate_citations_marks_unknown_chunk_invalid():
    citations = [
        {
            "doc_id": "finance-001",
            "chunk_id": "finance-001:99999",
        }
    ]

    result = RAGPipeline._validate_citations(
        citations,
        [make_chunk()],
    )

    assert result[0]["valid"] is False


def test_validate_citations_rejects_wrong_document_id():
    citations = [
        {
            "doc_id": "different-document",
            "chunk_id": "finance-001:00001",
        }
    ]

    result = RAGPipeline._validate_citations(
        citations,
        [make_chunk()],
    )

    assert result[0]["valid"] is False


# ---------------------------------------------------------
# Trace tests
# ---------------------------------------------------------

def test_save_trace_creates_valid_json_file(pipeline, tmp_path):
    trace = {
        "trace_id": "test-trace-001",
        "question": "What was Q3 revenue?",
        "answer": "Revenue was 50 million.",
    }

    trace_path = pipeline._save_trace(trace)

    assert trace_path.exists()

    saved_trace = json.loads(
        trace_path.read_text(encoding="utf-8")
    )

    assert saved_trace == trace


def test_save_trace_uses_trace_id_as_filename(pipeline):
    trace = {"trace_id": "unique-trace-123"}

    trace_path = pipeline._save_trace(trace)

    assert trace_path.name == "unique-trace-123.json"


def test_ask_creates_trace_for_authorized_answer(
    pipeline,
    monkeypatch,
):
    chunk = make_chunk()
    details = {
        "answer": (
            "Revenue was 50 million "
            "[Source: finance-001, Chunk: finance-001:00001]."
        ),
        "retrieved_chunks": [chunk],
        "prompt": "Test prompt.",
        "stage_latencies_ms": {
            "retrieval_ms": 1.0,
            "prompt_build_ms": 1.0,
            "generation_ms": 2.0,
            "total_ms": 4.0,
        },
    }

    monkeypatch.setattr(
        pipeline.qa_engine,
        "ask_with_details",
        Mock(return_value=details),
    )

    result = pipeline.ask(
        question="What was Q3 revenue?",
        user_role="finance_manager",
    )

    assert result["answer"].startswith("Revenue was 50 million")
    assert result["sources"][0]["doc_id"] == "finance-001"
    assert result["trace_id"]
    assert result["trace_path"]

    saved_trace = json.loads(
        open(result["trace_path"], encoding="utf-8").read()
    )

    assert saved_trace["status"] == "success"
    assert saved_trace["user_role"] == "finance_manager"
    assert saved_trace["filters"] == {
        "allowed_roles": {"$contains": "finance_manager"}
    }
    assert saved_trace["citations"][0]["valid"] is True


def test_ask_records_invalid_citation_in_trace(
    pipeline,
    monkeypatch,
):
    details = {
        "answer": (
            "Unsupported claim "
            "[Source: finance-001, Chunk: finance-001:99999]."
        ),
        "retrieved_chunks": [make_chunk()],
        "prompt": "Test prompt.",
        "stage_latencies_ms": {},
    }

    monkeypatch.setattr(
        pipeline.qa_engine,
        "ask_with_details",
        Mock(return_value=details),
    )

    result = pipeline.ask(
        question="What was Q3 revenue?",
        user_role="finance_manager",
    )

    saved_trace = json.loads(
        open(result["trace_path"], encoding="utf-8").read()
    )

    assert saved_trace["citations"][0]["valid"] is False


def test_ask_saves_trace_for_exact_refusal(
    pipeline,
    monkeypatch,
):
    details = {
        "answer": "I don't have enough information to answer that.",
        "retrieved_chunks": [],
        "prompt": "",
        "stage_latencies_ms": {
            "retrieval_ms": 1.0,
            "prompt_build_ms": 0.0,
            "generation_ms": 0.0,
            "total_ms": 1.0,
        },
    }

    monkeypatch.setattr(
        pipeline.qa_engine,
        "ask_with_details",
        Mock(return_value=details),
    )

    result = pipeline.ask(
        question="What was Q3 revenue?",
        user_role="intern",
    )

    assert result["answer"] == (
        "I don't have enough information to answer that."
    )
    assert result["sources"] == []

    saved_trace = json.loads(
        open(result["trace_path"], encoding="utf-8").read()
    )

    assert saved_trace["retrieved_chunks"] == []
    assert saved_trace["citations"] == []


def test_ask_normalizes_user_role(
    pipeline,
    monkeypatch,
):
    monkeypatch.setattr(
        pipeline.qa_engine,
        "ask_with_details",
        Mock(
            return_value={
                "answer": "Answer.",
                "retrieved_chunks": [],
                "prompt": "",
                "stage_latencies_ms": {},
            }
        ),
    )

    pipeline.ask(
        question="Test question",
        user_role=" FINANCE_MANAGER ",
    )

    pipeline.qa_engine.ask_with_details.assert_called_once_with(
        question="Test question",
        user_role="finance_manager",
    )


def test_ask_generates_unique_trace_ids(
    pipeline,
    monkeypatch,
):
    monkeypatch.setattr(
        pipeline.qa_engine,
        "ask_with_details",
        Mock(
            return_value={
                "answer": "Answer.",
                "retrieved_chunks": [],
                "prompt": "",
                "stage_latencies_ms": {},
            }
        ),
    )

    first = pipeline.ask("Question one", "intern")
    second = pipeline.ask("Question two", "intern")

    assert first["trace_id"] != second["trace_id"]


# ---------------------------------------------------------
# Error handling tests
# ---------------------------------------------------------

def test_ask_wraps_qa_engine_error(
    pipeline,
    monkeypatch,
):
    monkeypatch.setattr(
        pipeline.qa_engine,
        "ask_with_details",
        Mock(side_effect=RuntimeError("Retrieval failed.")),
    )

    with pytest.raises(
        RAGPipelineError,
        match="Question answering failed",
    ):
        pipeline.ask("Test question", "intern")


@pytest.mark.parametrize(
    "invalid_role",
    ["unknown_role", None, 123, True, [], {}],
)
def test_ask_rejects_invalid_user_role(pipeline, invalid_role):
    with pytest.raises(RAGPipelineError):
        pipeline.ask("Test question", invalid_role)

def test_ask_wraps_trace_write_error(
    pipeline,
    monkeypatch,
):
    monkeypatch.setattr(
        pipeline.qa_engine,
        "ask_with_details",
        Mock(
            return_value={
                "answer": "Answer.",
                "retrieved_chunks": [],
                "prompt": "",
                "stage_latencies_ms": {},
            }
        ),
    )

    monkeypatch.setattr(
        pipeline,
        "_save_trace",
        Mock(side_effect=RAGPipelineError("Trace write failed.")),
    )

    with pytest.raises(RAGPipelineError, match="Trace write failed"):
        pipeline.ask("Test question", "intern")


def test_get_index_stats_returns_both_index_counts(
    pipeline,
    vector_store,
    bm25_retriever,
):
    vector_store.chunks = [make_chunk(), make_chunk(chunk_id="finance-001:00002")]
    bm25_retriever.chunks = [make_chunk()]

    stats = pipeline.get_index_stats()

    assert stats == {
        "vector_chunks": 2,
        "bm25_chunks": 1,
    }


def test_get_index_stats_wraps_errors(pipeline, vector_store):
    vector_store.count = Mock(
        side_effect=RuntimeError("Vector store unavailable.")
    )

    with pytest.raises(RAGPipelineError, match="index statistics"):
        pipeline.get_index_stats()
