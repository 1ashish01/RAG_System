import numpy as np
import pytest

from app.embeddings.embedding_model import (
    EMBEDDING_DIMENSION,
    EmbeddingError,
    embed_text,
    embed_texts,
    get_embedding_dimension,
    load_embedding_model,
)


def test_embedding_dimension_is_384():
    assert get_embedding_dimension() == 384


def test_empty_text_list_returns_correct_shape():
    embeddings = embed_texts([])

    assert embeddings.shape == (0, EMBEDDING_DIMENSION)
    assert embeddings.dtype == np.float32


@pytest.mark.integration
def test_single_text_embedding_has_correct_shape():
    embedding = embed_text(
        "Employees must follow company security policies."
    )

    assert embedding.shape == (EMBEDDING_DIMENSION,)
    assert embedding.dtype == np.float32


@pytest.mark.integration
def test_batch_embeddings_have_correct_shape():
    texts = [
        "Finance department quarterly report.",
        "Engineering deployment guidelines.",
        "Human resources employee leave policy.",
    ]

    embeddings = embed_texts(texts)

    assert embeddings.shape == (3, EMBEDDING_DIMENSION)
    assert embeddings.dtype == np.float32


@pytest.mark.integration
def test_embeddings_are_normalized():
    texts = [
        "Document access control.",
        "Quarterly financial performance.",
    ]

    embeddings = embed_texts(texts)

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-5)


@pytest.mark.integration
def test_embeddings_contain_finite_values():
    embeddings = embed_texts([
        "Company engineering documentation.",
        "Internal financial information.",
    ])

    assert np.isfinite(embeddings).all()


@pytest.mark.integration
def test_model_is_cached():
    first_model = load_embedding_model()
    second_model = load_embedding_model()

    assert first_model is second_model


def test_single_string_is_rejected_by_batch_function():
    with pytest.raises(TypeError):
        embed_texts("This should be a list.")


def test_empty_string_is_rejected():
    with pytest.raises(ValueError):
        embed_text("   ")


def test_invalid_batch_text_is_rejected():
    with pytest.raises(ValueError):
        embed_texts([
            "Valid text.",
            "",
        ])


def test_invalid_batch_size_is_rejected():
    with pytest.raises(ValueError):
        embed_texts(
            ["Some text."],
            batch_size=0,
        )

def test_boolean_batch_size_is_rejected():
    with pytest.raises(ValueError):
        embed_texts(
            ["Some text."],
            batch_size=True,
        )


def test_invalid_batch_size_is_rejected_for_empty_input():
    with pytest.raises(ValueError):
        embed_texts(
            [],
            batch_size=0,
        )


def test_non_sequence_input_is_rejected():
    with pytest.raises(TypeError):
        embed_texts(None)
