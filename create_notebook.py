import json
from pathlib import Path

cells = []

def markdown(source):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    })

def code(source):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    })

markdown("""# Company Document RAG — Evaluation Experiments

This notebook evaluates the retrieval and chunking design of the company-document RAG system.

## Experiments

1. Structure-aware chunking versus a fixed-size baseline.
2. Semantic-only versus BM25 keyword-only versus hybrid retrieval.
3. Recall@5 and Mean Reciprocal Rank (MRR) on the 28-question benchmark.
4. Demonstration of an access-control failure and its correction.

**Reproducibility:** Uses the existing synthetic company dataset and evaluation questions. Retrieval indexes are created in memory; the persistent production index is not modified. No Ollama answer generation is required.
""")

markdown("""## 1. Imports and project setup

Run this notebook from the project root or allow the path-discovery cell to locate the project.
""")

code("""from pathlib import Path
import json
import sys
import re
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Locate the project root.
PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "app").is_dir():
    candidates = [
        parent for parent in Path.cwd().parents
        if (parent / "app").is_dir()
    ]
    if not candidates:
        raise RuntimeError("Could not locate the RAG_System project root.")
    PROJECT_ROOT = candidates[0]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.document_loader import load_document, MANIFEST_PATH
from app.chunking.structure_aware_chunker import chunk_document
from app.retrieval.vector_store import VectorStore
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.hybrid_retriever import HybridRetriever

DATASET_PATH = PROJECT_ROOT / "evals" / "evaluation_dataset.json"

print("Project root:", PROJECT_ROOT)
print("Manifest:", MANIFEST_PATH)
print("Evaluation dataset:", DATASET_PATH)
""")

markdown("""## 2. Load the source documents and evaluation benchmark

All registered documents are loaded through the project's document loader. The same benchmark questions and user roles are used for every retrieval strategy.
""")

code("""manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
evaluation_data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

documents = [
    load_document(entry["file_name"])
    for entry in manifest["documents"]
]
questions = evaluation_data["questions"]
TOP_K = evaluation_data.get("top_k", 5)

print(f"Documents loaded: {len(documents)}")
print(f"Evaluation questions: {len(questions)}")
print(f"Top K: {TOP_K}")

assert len(documents) >= 30
assert len(questions) >= 25

document_summary = pd.DataFrame([
    {
        "doc_id": doc["doc_id"],
        "department": doc["department"],
        "file_type": doc["file_type"],
        "sensitivity": doc["sensitivity"],
        "blocks": len(doc["blocks"]),
    }
    for doc in documents
])

display(document_summary.head())
display(document_summary.groupby(
    ["department", "file_type"]
).size().unstack(fill_value=0))
""")

markdown("""## 3. Compare chunking strategies

The production chunker groups content using document structure and heading hierarchy.

For the baseline, each document's extracted blocks are flattened into one text block before chunking. This removes section boundaries and heading context, producing a fixed-size word-based baseline with the same maximum chunk size and overlap.

Both strategies retain the original document's access-control metadata.
""")

code("""MAX_WORDS = 400
OVERLAP_WORDS = 50
FIXED_CHUNK_WORDS = 40
FIXED_OVERLAP_WORDS = 10

structure_chunks = []
fixed_chunks = []

def flatten_document_blocks(document):
    parts = []

    for block in document["blocks"]:
        content = block.get("content")

        if isinstance(content, str):
            if content.strip():
                parts.append(content)

        elif isinstance(content, list):
            for row in content:
                if isinstance(row, list):
                    row_text = " | ".join(str(cell) for cell in row)
                else:
                    row_text = str(row)

                if row_text.strip():
                    parts.append(row_text)

    return "\\n\\n".join(parts)


def fixed_size_chunks(document, chunk_size=40, overlap=10):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid fixed-window chunking parameters.")

    words = flatten_document_blocks(document).split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks = []

    for chunk_index, start in enumerate(range(0, len(words), step)):
        window_words = words[start:start + chunk_size]

        if not window_words:
            break

        chunks.append({
            "chunk_id": f"{document['doc_id']}:fixed:{chunk_index:05d}",
            "doc_id": document["doc_id"],
            "title": document["title"],
            "department": document["department"],
            "file_name": document["file_name"],
            "file_type": document["file_type"],
            "source_path": document["source_path"],
            "sensitivity": document["sensitivity"],
            "allowed_roles": list(document["allowed_roles"]),
            "heading_path": "",
            "section_title": "Fixed-size window",
            "content_type": "fixed_window",
            "chunk_index": chunk_index,
            "page_numbers": [],
            "content": " ".join(window_words),
        })

        if start + chunk_size >= len(words):
            break

    return chunks


for document in documents:
    structure_chunks.extend(
        chunk_document(
            document,
            max_words=MAX_WORDS,
            overlap_words=OVERLAP_WORDS,
        )
    )

    fixed_chunks.extend(
        fixed_size_chunks(
            document,
            chunk_size=FIXED_CHUNK_WORDS,
            overlap=FIXED_OVERLAP_WORDS,
        )
    )

print("Structure-aware chunks:", len(structure_chunks))
print("Fixed-size baseline chunks:", len(fixed_chunks))

chunking_summary = pd.DataFrame([
    {
        "strategy": "Structure-aware",
        "chunks": len(structure_chunks),
        "documents": len({c["doc_id"] for c in structure_chunks}),
        "average_words": np.mean([
            len(c["content"].split()) for c in structure_chunks
        ]),
    },
    {
        "strategy": "Fixed-size baseline",
        "chunks": len(fixed_chunks),
        "documents": len({c["doc_id"] for c in fixed_chunks}),
        "average_words": np.mean([
            len(c["content"].split()) for c in fixed_chunks
        ]),
    },
])

display(chunking_summary)
""")

markdown("""### Inspect structural context

The following examples show how the structure-aware chunker preserves heading context compared with the flattened baseline.
""")

code("""comparison_examples = []

for doc_id in sorted({c["doc_id"] for c in structure_chunks})[:3]:
    structural = next(c for c in structure_chunks if c["doc_id"] == doc_id)
    fixed = next(c for c in fixed_chunks if c["doc_id"] == doc_id)

    comparison_examples.append({
        "doc_id": doc_id,
        "structure_heading": structural.get("heading_path"),
        "structure_type": structural.get("content_type"),
        "fixed_heading": fixed.get("heading_path"),
        "structure_preview": structural["content"][:350],
        "fixed_preview": fixed["content"][:350],
    })

display(pd.DataFrame(comparison_examples))
""")

markdown("""## 4. Build isolated in-memory retrieval indexes

We build separate vector indexes for the two chunking strategies and separate BM25 indexes. This prevents one experiment from changing another or modifying the persistent production database.

The vector store uses the project's existing embedding model and Chroma integration.
""")

code("""import chromadb

def build_indexes(chunks, collection_name):
    vector_store = VectorStore(
        client=chromadb.EphemeralClient(),
        collection_name=collection_name,
    )
    bm25 = BM25Retriever()

    vector_store.add_chunks(chunks)
    bm25.add_chunks(chunks)

    assert vector_store.count() == len(chunks)
    assert bm25.count() == len(chunks)

    return vector_store, bm25

structure_vector, structure_bm25 = build_indexes(
    structure_chunks, "structure_experiment"
)

fixed_vector, fixed_bm25 = build_indexes(
    fixed_chunks, "fixed_experiment"
)

structure_hybrid = HybridRetriever(
    vector_store=structure_vector,
    bm25_retriever=structure_bm25,
)

fixed_hybrid = HybridRetriever(
    vector_store=fixed_vector,
    bm25_retriever=fixed_bm25,
)

print("Structure-aware indexes:", structure_vector.count(), structure_bm25.count())
print("Fixed-size indexes:", fixed_vector.count(), fixed_bm25.count())
""")

markdown("""## 5. Define retrieval metrics

Recall@K measures whether the expected source document appears in the top K retrieved chunks.

MRR measures the reciprocal rank of the first relevant source document. A result of 1.0 means the first relevant document is ranked first.

These are document-level retrieval metrics: a retrieved chunk counts as relevant when its `doc_id` matches one of the expected document IDs.
""")

code("""def recall_at_k(retrieved, relevant_doc_ids, k=5):
    relevant = set(relevant_doc_ids)
    if not relevant:
        return 0.0

    retrieved_docs = {
        item["metadata"]["doc_id"]
        for item in retrieved[:k]
    }
    return len(relevant.intersection(retrieved_docs)) / len(relevant)


def reciprocal_rank(retrieved, relevant_doc_ids):
    relevant = set(relevant_doc_ids)

    for rank, item in enumerate(retrieved, start=1):
        if item["metadata"]["doc_id"] in relevant:
            return 1.0 / rank

    return 0.0


def evaluate_retriever(retriever, benchmark, strategy_name):
    records = []

    for item in benchmark:
        results = retriever.search(
            query=item["question"],
            user_role=item["user_role"],
            top_k=TOP_K,
        )

        relevant_ids = item["relevant_doc_ids"]
        retrieved_ids = [
            result["metadata"]["doc_id"]
            for result in results
        ]

        leaked = [
            result for result in results
            if item["user_role"] not in result["metadata"].get(
                "allowed_roles", []
            )
        ]

        records.append({
            "id": item["id"],
            "department": item["department"],
            "strategy": strategy_name,
            "recall_at_5": recall_at_k(
                results, relevant_ids, TOP_K
            ) if not item["should_refuse"] else np.nan,
            "mrr": reciprocal_rank(
                results, relevant_ids
            ) if not item["should_refuse"] else np.nan,
            "should_refuse": item["should_refuse"],
            "retrieved_doc_ids": retrieved_ids,
            "permission_leaks": len(leaked),
            "retrieved_chunks": len(results),
        })

    return records
""")

markdown("""## 6. Compare semantic, keyword, and hybrid retrieval

All three methods use the same structure-aware chunks, questions, roles, and top-K value.

- Semantic-only: Chroma vector similarity.
- Keyword-only: BM25 lexical ranking.
- Hybrid: Reciprocal Rank Fusion (RRF) over semantic and BM25 results.
""")

code("""retrieval_results = []

retrieval_results.extend(
    evaluate_retriever(
        structure_vector, questions, "Semantic-only"
    )
)

retrieval_results.extend(
    evaluate_retriever(
        structure_bm25, questions, "Keyword-only (BM25)"
    )
)

retrieval_results.extend(
    evaluate_retriever(
        structure_hybrid, questions, "Hybrid (RRF)"
    )
)

retrieval_df = pd.DataFrame(retrieval_results)

answerable_results = retrieval_df[
    ~retrieval_df["should_refuse"]
]

retrieval_summary = (
    answerable_results.groupby("strategy")
    .agg(
        mean_recall_at_5=("recall_at_5", "mean"),
        mean_mrr=("mrr", "mean"),
    )
    .reset_index()
)

retrieval_summary["permission_leaks"] = (
    retrieval_df.groupby("strategy")["permission_leaks"].sum().values
)

display(retrieval_summary.round(4))
""")

markdown("""### Visualize retrieval performance
""")

code("""ax = retrieval_summary.set_index("strategy")[
    ["mean_recall_at_5", "mean_mrr"]
].plot(kind="bar", figsize=(10, 5), ylim=(0, 1.05))

ax.set_title("Retrieval strategy comparison")
ax.set_ylabel("Score")
ax.set_xlabel("")
ax.legend(["Recall@5", "MRR"])
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.show()
""")

markdown("""## 7. Compare structure-aware and fixed-size chunking

This comparison uses hybrid retrieval for both indexes. The query set, role filters, and top-K are unchanged; only the chunking strategy differs.
""")

code("""chunking_results = []

chunking_results.extend(
    evaluate_retriever(
        structure_hybrid, questions, "Structure-aware + Hybrid"
    )
)

chunking_results.extend(
    evaluate_retriever(
        fixed_hybrid, questions, "Fixed-size + Hybrid"
    )
)

chunking_df = pd.DataFrame(chunking_results)

chunking_answerable = chunking_df[
    ~chunking_df["should_refuse"]
]

chunking_summary = (
    chunking_answerable.groupby("strategy")
    .agg(
        mean_recall_at_5=("recall_at_5", "mean"),
        mean_mrr=("mrr", "mean"),
    )
    .reset_index()
)

display(chunking_summary.round(4))

ax = chunking_summary.set_index("strategy")[
    ["mean_recall_at_5", "mean_mrr"]
].plot(kind="bar", figsize=(9, 5), ylim=(0, 1.05))

ax.set_title("Chunking strategy comparison using hybrid retrieval")
ax.set_ylabel("Score")
ax.set_xlabel("")
ax.legend(["Recall@5", "MRR"])
plt.xticks(rotation=10, ha="right")
plt.tight_layout()
plt.show()
""")

markdown("""## 8. Demonstrate an evaluation failure and its fix

### Failure: retrieval without access filtering

The following deliberately unsafe baseline ranks chunks across the entire corpus without checking the user's role. It is included only to demonstrate why access control must happen before retrieved content is passed to a language model.

### Fix: enforce permissions inside retrieval

The corrected BM25 retriever filters the corpus by `allowed_roles` before ranking. The vector retriever independently applies a Chroma metadata filter before returning results.
""")

code("""def unsafe_keyword_search(query, chunks, top_k=5):
    tokens = set(re.findall(r"\\b[a-z0-9]+\\b", query.lower()))
    ranked = []

    for chunk in chunks:
        content_tokens = set(
            re.findall(r"\\b[a-z0-9]+\\b", chunk["content"].lower())
        )
        score = len(tokens.intersection(content_tokens))

        if score > 0:
            ranked.append((score, chunk))

    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return [chunk for _, chunk in ranked[:top_k]]


restricted_question = next(
    item for item in questions
    if item["id"] == "FIN-07"
)

unsafe_results = unsafe_keyword_search(
    restricted_question["question"],
    structure_chunks,
    TOP_K,
)

unsafe_restricted_docs = [
    result["doc_id"]
    for result in unsafe_results
    if restricted_question["user_role"] not in result["allowed_roles"]
]

print("Question:", restricted_question["question"])
print("Role:", restricted_question["user_role"])
print("Unsafe retrieved documents:", [
    result["doc_id"] for result in unsafe_results
])
print("Unauthorized documents returned:", unsafe_restricted_docs)
print("Unsafe baseline leaked:", bool(unsafe_restricted_docs))
""")

code("""# Corrected retrieval: access filtering is applied before ranking.
safe_results = structure_bm25.search(
    query=restricted_question["question"],
    user_role=restricted_question["user_role"],
    top_k=TOP_K,
)

safe_restricted_docs = [
    result["metadata"]["doc_id"]
    for result in safe_results
    if restricted_question["user_role"]
    not in result["metadata"].get("allowed_roles", [])
]

print("Corrected retrieved documents:", [
    result["metadata"]["doc_id"] for result in safe_results
])
print("Unauthorized documents returned:", safe_restricted_docs)

assert len(safe_restricted_docs) == 0
print("PASS: corrected retrieval returned no unauthorized chunks.")
""")

markdown("""## 9. Verify permission safety across the full benchmark

The four refusal cases are especially important. We verify that no retrieved chunk violates the requesting user's `allowed_roles`.

This test checks returned retrieval results, not merely whether the final generated answer happens to omit restricted information.
""")

code("""security_summary = (
    retrieval_df.groupby("strategy")
    .agg(
        total_permission_leaks=("permission_leaks", "sum"),
        total_retrieved_chunks=("retrieved_chunks", "sum"),
    )
    .reset_index()
)

display(security_summary)

assert retrieval_df["permission_leaks"].sum() == 0
assert chunking_df["permission_leaks"].sum() == 0

print("PASS: no unauthorized chunks were returned by the filtered retrievers.")
""")

markdown("""## 10. Inspect per-question results and difficult cases
""")

code("""display(
    retrieval_df[
        ["id", "department", "strategy", "recall_at_5", "mrr",
         "should_refuse", "permission_leaks"]
    ].sort_values(["id", "strategy"])
)

# Show answerable queries where one or more retrieval strategies missed
# the expected source document.
missed = retrieval_df[
    (~retrieval_df["should_refuse"])
    & (retrieval_df["recall_at_5"] < 1.0)
]

display(missed[
    ["id", "strategy", "retrieved_doc_ids", "recall_at_5", "mrr"]
])
""")

markdown("""## 11. Findings and interpretation

Use the tables above to complete this analysis after running the notebook.

### Chunking
- Structure-aware chunking preserves headings, section boundaries, and table context.
- The fixed-size baseline flattens the extracted blocks and loses explicit section hierarchy.
- Compare the observed Recall@5 and MRR rather than assuming one strategy always wins.

### Retrieval
- Semantic retrieval can find conceptually related content even when query wording differs.
- BM25 is useful for exact terms, identifiers, and numeric expressions.
- Hybrid retrieval combines both rankings through Reciprocal Rank Fusion.
- The benchmark's expected source documents are used as relevance labels.

### Security
- The deliberately unsafe baseline demonstrates the risk of retrieving across all documents.
- The corrected vector and BM25 implementations enforce access filters before returning content.
- Permission leak rate must remain exactly zero.

### Limitations
- This benchmark contains 32 synthetic documents and 28 curated questions.
- Recall is measured at the document level, not exact passage-level relevance.
- The fixed-size baseline is a controlled flattened-text comparison, not a comparison against every possible chunking algorithm.
- Retrieval metrics do not independently prove answer correctness, faithfulness, or citation quality.
- Results depend on the local embedding model and the selected chunk-size parameters.
""")

markdown("""## 12. Export experiment results

Save the tables as CSV files so the experiment can be reviewed outside the notebook.
""")

code("""output_dir = PROJECT_ROOT / "evals" / "notebook_results"
output_dir.mkdir(parents=True, exist_ok=True)

retrieval_summary.to_csv(
    output_dir / "retrieval_strategy_comparison.csv",
    index=False,
)

chunking_summary.to_csv(
    output_dir / "chunking_strategy_comparison.csv",
    index=False,
)

security_summary.to_csv(
    output_dir / "permission_safety_comparison.csv",
    index=False,
)

retrieval_df.to_csv(
    output_dir / "retrieval_per_question.csv",
    index=False,
)

print("Results saved to:", output_dir)
""")

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

for cell_index, cell in enumerate(cells):
    cell["id"] = f"rag-cell-{cell_index:03d}"

output_path = Path("notebooks/rag_evaluation_experiments.ipynb")
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(
    json.dumps(notebook, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print(f"Created: {output_path.resolve()}")
print(f"Notebook cells: {len(cells)}")
print(f"File size: {output_path.stat().st_size:,} bytes")
