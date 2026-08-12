"""
app/agents/memory/embeddings.py — Jina AI embedding API wrapper.

Uses the free Jina AI hosted embedding API (no local model weights).
This keeps the deployed container's RAM footprint sane on Render's free tier.

Free tier: 10M tokens, 100 RPM, no credit card required.
Model: jina-embeddings-v3 (768-dim vectors).

Design: results are cached per text hash to minimize API calls.
"""

from __future__ import annotations

import hashlib
from typing import Any

import httpx

from app.core.config import settings
from app.core.logging import get_logger
from app.core.retry import with_retry_http

logger = get_logger(__name__)

# Simple in-process cache: text_hash → embedding vector
# This is per-process and intentionally not shared across restarts
# (Render resets RAM on redeploy; the vector store restores from GitHub snapshots)
_embedding_cache: dict[str, list[float]] = {}


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@with_retry_http
async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Get embeddings for a list of texts from Jina AI API.

    Returns a list of embedding vectors (one per input text).
    Results are cached by text hash to reduce API calls.
    """
    # Separate cached vs uncached texts
    hashes = [_text_hash(t) for t in texts]
    uncached_indices = [i for i, h in enumerate(hashes) if h not in _embedding_cache]
    uncached_texts = [texts[i] for i in uncached_indices]

    if uncached_texts:
        logger.debug(
            "embedding_api_call",
            count=len(uncached_texts),
            model=settings.embedding_model,
        )
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                settings.embedding_api_url,
                headers={
                    "Authorization": f"Bearer {settings.embedding_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings.embedding_model,
                    "input": uncached_texts,
                    "task": "retrieval.passage",  # Jina v3 task type
                },
            )
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()

        # Cache the results
        for idx, item in zip(uncached_indices, data["data"]):
            _embedding_cache[hashes[idx]] = item["embedding"]

    # Reconstruct ordered result list (all texts, cached or fresh)
    return [_embedding_cache[h] for h in hashes]


async def embed_single(text: str) -> list[float]:
    """Convenience wrapper for a single text."""
    results = await embed_texts([text])
    return results[0]
