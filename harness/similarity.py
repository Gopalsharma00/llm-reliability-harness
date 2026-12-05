"""Semantic similarity between a response and a reference answer.

The backend is pluggable and selected automatically:

* ``sentence-transformers`` - used when the optional package is installed
  (model ``all-MiniLM-L6-v2``). Best quality, heavy dependency.
* ``tfidf`` - scikit-learn TF-IDF cosine similarity. Always available with
  the core dependencies, so it is the automatic fallback.

Force a backend with ``SimilarityScorer(backend="tfidf")`` or
``backend="sentence-transformers"``.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


class SimilarityScorer:
    def __init__(self, backend: str = "auto"):
        self.backend_name: str = "tfidf"
        self._model = None
        want_st = backend in ("auto", "sentence-transformers", "st")
        if want_st:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer("all-MiniLM-L6-v2")
                self.backend_name = "sentence-transformers"
            except Exception:
                if backend != "auto":
                    raise
                self._model = None
                self.backend_name = "tfidf"
        logger.info("Similarity backend active: %s", self.backend_name)

    def score(self, reference: str, response: str) -> float:
        """Return a similarity in [0.0, 1.0]."""
        ref = _normalize(reference)
        resp = _normalize(response)
        if not ref or not resp:
            return 1.0 if ref == resp else 0.0
        if ref == resp:
            return 1.0
        if self.backend_name == "sentence-transformers" and self._model is not None:
            return self._score_st(ref, resp)
        return self._score_tfidf(ref, resp)

    def _score_st(self, ref: str, resp: str) -> float:
        embeddings = self._model.encode([ref, resp], normalize_embeddings=True)
        value = float(embeddings[0] @ embeddings[1])
        return max(0.0, min(1.0, value))

    def _score_tfidf(self, ref: str, resp: str) -> float:
        from sklearn.feature_extraction.text import TfidfVectorizer

        try:
            vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
            matrix = vectorizer.fit_transform([ref, resp])
        except ValueError:
            return 0.0
        if matrix.shape[1] == 0:
            return 0.0
        value = float((matrix[0] @ matrix[1].T).toarray()[0, 0])
        return max(0.0, min(1.0, value))
