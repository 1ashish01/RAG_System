# Company Document RAG System

A permission-aware Retrieval-Augmented Generation (RAG) system for answering questions from internal company documents.

The system combines structure-aware document ingestion, semantic search, BM25 keyword retrieval, Reciprocal Rank Fusion (RRF), role-based access control, and locally hosted language-model generation.

It is designed as a local, production-oriented engineering project, with an emphasis on retrieval quality, document security, traceability, testing, and evaluation.

## Key Features

- **Multi-format ingestion:** Supports PDF, DOCX, Markdown, and TXT documents.
- **Structure-aware chunking:** Preserves document headings, section hierarchy, lists, tables, and source metadata.
- **Hybrid retrieval:** Combines dense semantic retrieval and BM25 keyword retrieval using Reciprocal Rank Fusion.
- **Role-based access control:** Filters documents according to user roles and document sensitivity before their content reaches the language model.
- **Local LLM generation:** Uses Ollama with a locally hosted Qwen2.5 model.
- **Local embeddings:** Uses Sentence Transformers with `all-MiniLM-L6-v2`.
- **Source citations:** Associates answers with retrieved document and chunk identifiers.
- **Traceability:** Records questions, user roles, retrieval results, prompts, answers, citations, and stage-level latency.
- **Evaluation:** Includes retrieval-quality and permission-safety benchmarks.
- **Automated testing:** Includes unit and integration tests.
- **Experiment notebook:** Compares chunking strategies, retrieval methods, and permission enforcement.
- **CI:** GitHub Actions runs the unit-test suite on pushes and pull requests.

## Architecture

The application follows a modular pipeline:

```text
                    Company Documents
                  PDF / DOCX / MD / TXT
                           |
                           v
                  Document Ingestion
                           |
                           v
                 Structural Extraction
                           |
                           v
                 Structure-Aware Chunking
                           |
                           v
                 Metadata + ACL Assignment
                           |
                 +---------+---------+
                 |                   |
                 v                   v
           Embedding Model       BM25 Index
                 |                   |
                 v                   |
           ChromaDB Vector Index     |
                 |                   |
                 +---------+---------+
                           |
                           v
                    Hybrid Retrieval
                    (RRF Fusion)
                           |
                           v
                 Role-Based Filtering
                           |
                           v
                    Context Building
                           |
                           v
                  Local Qwen2.5 LLM
                       (Ollama)
                           |
                           v
                  Answer + Citations
                           |
                           v
                   Execution Traces
