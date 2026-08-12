"""
app/agents/memory/vector_store.py — Chroma vector store wrapper.

Scoped per run_id: each run gets its own Chroma collection.
Agents read prior context from their project's collection, write new context after each run.

Persistence: hooks into persistence.py for GitHub snapshot/restore [v5].
  - If CHROMA_PERSIST_DIR is set → Chroma persists natively (paid disk).
  - Else → snapshot committed to GitHub after run completion (zero-cost).

All agents use this regardless of their internal framework.
"""

from __future__ import annotations

from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.agents.memory.embeddings import embed_single, embed_texts
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# ── Chroma client (singleton) ──────────────────────────────────────────────────


def _make_chroma_client() -> chromadb.Client:
    """Create the Chroma client.

    Uses a persistent directory if CHROMA_PERSIST_DIR is set (paid disk).
    Falls back to a local ephemeral directory (snapshot → GitHub on run end).
    """
    persist_dir = settings.chroma_persist_dir or settings.chroma_local_dir

    return chromadb.PersistentClient(  # type: ignore[attr-defined]
        path=persist_dir,
        settings=ChromaSettings(
            anonymized_telemetry=False,
            allow_reset=True,
        ),
    )


# Module-level singleton — created once on import
chroma_client: chromadb.Client = _make_chroma_client()


# ── VectorStore class ─────────────────────────────────────────────────────────


class VectorStore:
    """Per-project Chroma collection wrapper.

    Collection name is derived from project_id (or run_id as fallback),
    so context accumulates across runs within the same project.
    """

    def __init__(self, project_id: str) -> None:
        # Sanitize project_id for Chroma collection name (alphanumeric + underscores)
        safe_name = "proj_" + "".join(c if c.isalnum() else "_" for c in project_id)[:60]
        self.collection_name = safe_name
        self.collection = chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("vector_store_ready", collection=self.collection_name)

    async def add(
        self,
        *,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        ids: list[str] | None = None,
    ) -> None:
        """Embed and store a batch of texts."""
        if not texts:
            return
        embeddings = await embed_texts(texts)
        doc_ids = ids or [f"{self.collection_name}_{i}_{hash(t)}" for i, t in enumerate(texts)]
        self.collection.upsert(
            ids=doc_ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        logger.debug("vector_store_add", count=len(texts), collection=self.collection_name)

    async def query(
        self,
        query_text: str,
        n_results: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[str]:
        """Query the store for the top-k most relevant context chunks.

        Returns a list of document strings.
        """
        query_embedding = await embed_single(query_text)
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, max(1, self.collection.count())),
            "include": ["documents"],
        }
        if where:
            query_kwargs["where"] = where

        results = self.collection.query(**query_kwargs)
        docs: list[str] = []
        if results and results.get("documents"):
            for doc_list in results["documents"]:
                docs.extend(doc_list)
        logger.debug(
            "vector_store_query",
            query=query_text[:80],
            results=len(docs),
            collection=self.collection_name,
        )
        return docs

    def count(self) -> int:
        """Return the number of documents in the collection."""
        return self.collection.count()


# ── Convenience factory ───────────────────────────────────────────────────────


def get_vector_store(project_id: str | None, run_id: str) -> VectorStore:
    """Get a VectorStore scoped to the project (or run if no project_id)."""
    return VectorStore(project_id=project_id or run_id)
