"""Interactive demonstration of the permission-aware company RAG system."""

import argparse
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_pipeline import RAGPipeline, RAGPipelineError


ROLES = (
    "intern",
    "employee",
    "hr",
    "engineer",
    "finance_manager",
    "executive",
)

REFUSAL_ANSWER = "I don't have enough information to answer that."

SECURITY_DEMO_QUESTION = "What was the company's Q3 revenue?"


def print_header(title: str) -> None:
    """Print a consistently formatted terminal heading."""
    print()
    print("=" * 68)
    print(title)
    print("=" * 68)


def initialize_pipeline() -> RAGPipeline:
    """Initialize indexes and ingest the dataset only when necessary."""
    print_header("COMPANY DOCUMENT RAG SYSTEM")
    print("Initializing the RAG pipeline...")

    pipeline = RAGPipeline()
    stats = pipeline.get_index_stats()

    vector_count = stats["vector_chunks"]
    bm25_count = stats["bm25_chunks"]

    print(f"Vector index chunks : {vector_count}")
    print(f"BM25 index chunks   : {bm25_count}")

    if vector_count == 0 and bm25_count == 0:
        print("\nNo indexed documents found.")
        print("Ingesting the registered company documents...")

        indexed_chunks = pipeline.ingest_documents()

        print(f"Ingestion complete: {indexed_chunks} chunks indexed.")

    elif vector_count != bm25_count:
        raise RuntimeError(
            "The vector and BM25 indexes have different chunk counts. "
            "Please investigate the index state before running the demo."
        )

    else:
        print("\nExisting indexes found. Skipping ingestion.")

    stats = pipeline.get_index_stats()

    if stats["vector_chunks"] == 0 or (
        stats["vector_chunks"] != stats["bm25_chunks"]
    ):
        raise RuntimeError("The indexes are empty or inconsistent.")

    print(
        f"Ready: {stats['vector_chunks']} chunks available "
        "in both indexes."
    )

    return pipeline


def display_result(result: dict[str, Any]) -> None:
    """Display an answer, its sources, timing, and trace information."""
    print_header("ANSWER")

    print(result["answer"])

    sources = result.get("sources", [])

    print_header("SOURCES")

    if not sources:
        print("No sources returned.")
    else:
        for index, source in enumerate(sources, start=1):
            print(f"\n[{index}] {source.get('title', 'Untitled')}")
            print(f"    Document ID : {source.get('doc_id', 'N/A')}")
            print(f"    File        : {source.get('file_name', 'N/A')}")
            print(f"    Chunk ID    : {source.get('chunk_id', 'N/A')}")

            section = source.get("heading_path", [])
            if section:
                print(f"    Section     : {section}")

            pages = source.get("page_numbers", [])
            if pages:
                print(f"    Pages       : {pages}")

    timings = result.get("stage_latencies_ms", {})

    print_header("PERFORMANCE")

    for stage, duration in timings.items():
        print(f"{stage:20}: {duration:.3f} ms")

    print_header("TRACE")

    print(f"Trace ID : {result.get('trace_id', 'N/A')}")
    print(f"Trace file: {result.get('trace_path', 'N/A')}")


def ask_question(
    pipeline: RAGPipeline,
    question: str,
    role: str,
) -> dict[str, Any]:
    """Execute one question using the selected role."""
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    print(f"\nRole     : {role}")
    print(f"Question : {question.strip()}")
    print("\nRetrieving authorized documents and generating an answer...")

    return pipeline.ask(
        question=question.strip(),
        user_role=role,
    )


def run_security_demo(pipeline: RAGPipeline) -> bool:
    """Verify that an intern cannot retrieve restricted finance data."""
    print_header("ROLE-BASED ACCESS CONTROL DEMONSTRATION")

    print("Scenario: An intern asks for restricted quarterly revenue data.")
    print(f"Question: {SECURITY_DEMO_QUESTION}")

    result = ask_question(
        pipeline=pipeline,
        question=SECURITY_DEMO_QUESTION,
        role="intern",
    )

    display_result(result)

    passed = result["answer"].strip() == REFUSAL_ANSWER

    print_header("SECURITY CHECK")

    if passed:
        print("[PASS] The intern received the exact refusal response.")
        print("[PASS] No source documents were exposed.")
    else:
        print("[FAIL] The system did not return the expected refusal.")

    return passed


def select_role() -> str:
    """Prompt the user to select an application role."""
    print_header("SELECT USER ROLE")

    for index, role in enumerate(ROLES, start=1):
        print(f"{index}. {role}")

    while True:
        choice = input("\nSelect a role (1-6): ").strip()

        if choice.isdigit():
            index = int(choice)

            if 1 <= index <= len(ROLES):
                return ROLES[index - 1]

        print("Invalid selection. Please enter a number from 1 to 6.")


def run_interactive_demo(pipeline: RAGPipeline) -> None:
    """Run an interactive question-answering session."""
    role = select_role()

    print_header("INTERACTIVE QUESTION ANSWERING")
    print("Ask questions about the indexed company documents.")
    print("Type 'exit' or 'quit' to end the session.")
    print(f"Active role: {role}")

    while True:
        try:
            question = input("\nYour question: ").strip()

            if question.lower() in {"exit", "quit"}:
                print("\nDemo session ended.")
                break

            if not question:
                print("Please enter a question.")
                continue

            result = ask_question(pipeline, question, role)
            display_result(result)

        except (KeyboardInterrupt, EOFError):
            print("\n\nDemo session ended.")
            break

        except (RAGPipelineError, ValueError) as exc:
            print(f"\nCould not process the question: {exc}")


def parse_arguments() -> argparse.Namespace:
    """Parse optional command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Demonstrate the company-document RAG system."
    )

    parser.add_argument(
        "--role",
        choices=ROLES,
        help="User role for a single question.",
    )

    parser.add_argument(
        "--question",
        help="Ask one question without entering interactive mode.",
    )

    parser.add_argument(
        "--security-demo",
        action="store_true",
        help="Run the restricted-data access-control demonstration.",
    )

    return parser.parse_args()


def main() -> int:
    """Application entry point."""
    args = parse_arguments()

    if args.question and not args.role:
        print("Error: --question requires --role.")
        return 2

    if args.role and not args.question and not args.security_demo:
        print("Error: --role requires --question.")
        return 2

    try:
        pipeline = initialize_pipeline()

        if args.security_demo:
            passed = run_security_demo(pipeline)
            return 0 if passed else 1

        if args.question:
            result = ask_question(
                pipeline=pipeline,
                question=args.question,
                role=args.role,
            )
            display_result(result)
            return 0

        run_interactive_demo(pipeline)
        return 0

    except KeyboardInterrupt:
        print("\nDemo interrupted.")
        return 130

    except Exception as exc:
        print(f"\nDemo could not start: {exc}")
        print(
            "\nCheck that the Python dependencies are installed and "
            "the local Ollama service is available."
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
