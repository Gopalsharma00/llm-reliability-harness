import pytest

from harness.similarity import SimilarityScorer


def test_tfidf_backend_scores_identical_text_as_one():
    scorer = SimilarityScorer(backend="tfidf")
    assert scorer.backend_name == "tfidf"
    assert scorer.score("the capital of France is Paris", "the capital of France is Paris") == 1.0


def test_tfidf_backend_scores_unrelated_text_low():
    scorer = SimilarityScorer(backend="tfidf")
    score = scorer.score("the capital of France is Paris", "quantum chromodynamics lattice gauge")
    assert score < 0.3


def test_embeddings_backend_is_primary_when_available():
    pytest.importorskip("sentence_transformers")
    scorer = SimilarityScorer(backend="sentence-transformers")
    assert scorer.backend_name == "sentence-transformers"
    paraphrase = scorer.score(
        "the capital of France is Paris", "Paris is the capital city of France"
    )
    unrelated = scorer.score(
        "the capital of France is Paris", "the stock market fell sharply today"
    )
    assert paraphrase > unrelated
