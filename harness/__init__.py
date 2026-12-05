"""Agentic LLM reliability harness.

A self correcting evaluation loop for large language model outputs:
deterministic validation, semantic similarity, an LLM critic, retry
orchestration with failure feedback, and selective SQLite caching of
high reliability responses.
"""

__version__ = "0.1.0"
