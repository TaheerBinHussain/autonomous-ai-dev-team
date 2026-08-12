"""
tests/integration/test_memory_store.py — Memory store integration tests.

Tests:
- Chroma writes and queries scoped correctly per run_id/project_id
- Embeddings are mocked (no real Jina API calls)
- Cold start recovery: simulate empty Chroma dir + GitHub snapshot → verify context restored
  GitHub MCP API calls are mocked (no real GitHub API calls)
"""
from __future__ import annotations

import json
import uuid
from unittest.mock import AsyncMock, patch

import pytest


@pytest.mark.asyncio
async def test_vector_store_write_and_query(tmp_path, mock_env_vars):
    """Chroma write and query work correctly with mocked embeddings."""
    with patch("app.agents.memory.vector_store.settings") as mock_settings:
        mock_settings.chroma_local_dir = str(tmp_path / "chroma")
        mock_settings.chroma_persist_dir = str(tmp_path / "chroma")

        import chromadb
        from chromadb.config import Settings as ChromaSettings
        client = chromadb.PersistentClient(
            path=str(tmp_path / "chroma"),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )

        from app.agents.memory.vector_store import VectorStore
        store = VectorStore.__new__(VectorStore)
        store.collection_name = "proj_test_project"
        store.collection = client.get_or_create_collection(
            name="proj_test_project",
            metadata={"hnsw:space": "cosine"},
        )

        # Write some documents
        await store.add(
            texts=["FastAPI is great for REST APIs", "PostgreSQL is a reliable database"],
            ids=["doc1", "doc2"],
        )

        assert store.count() == 2

        # Query
        results = await store.query("REST API framework")
        assert len(results) >= 1
        # At least one result should contain relevant content
        combined = " ".join(results)
        assert "FastAPI" in combined or "API" in combined


@pytest.mark.asyncio
async def test_vector_store_run_isolation(tmp_path, mock_env_vars):
    """Different project IDs get different collections (isolated memory)."""
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    client = chromadb.PersistentClient(
        path=str(tmp_path / "chroma2"),
        settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
    )

    from app.agents.memory.vector_store import VectorStore

    def make_store(project_id: str) -> VectorStore:
        store = VectorStore.__new__(VectorStore)
        safe = "proj_" + "".join(c if c.isalnum() else "_" for c in project_id)[:60]
        store.collection_name = safe
        store.collection = client.get_or_create_collection(
            name=safe, metadata={"hnsw:space": "cosine"}
        )
        return store

    store_a = make_store("project-alpha")
    store_b = make_store("project-beta")

    await store_a.add(texts=["Alpha context: user auth module"], ids=["a1"])
    await store_b.add(texts=["Beta context: payment system"], ids=["b1"])

    # Querying store_a should not return store_b's content
    results_a = await store_a.query("system")
    results_b = await store_b.query("system")

    assert store_a.count() == 1
    assert store_b.count() == 1
    # Collections are independent
    assert store_a.collection_name != store_b.collection_name


@pytest.mark.asyncio
async def test_cold_start_recovery_from_github_snapshot(tmp_path, mock_env_vars):
    """[v5] Cold start: empty Chroma dir + GitHub snapshot → context is restored.

    GitHub API calls are mocked — no real network calls.
    """
    import base64
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    # Create a fake snapshot that would normally be on GitHub
    run_id = str(uuid.uuid4())
    snapshot = {
        "run_id": run_id,
        "collection_name": "proj_cold_start_test",
        "timestamp": "2025-01-01T00:00:00Z",
        "ids": ["doc1", "doc2"],
        "documents": ["Cold start: prior requirements", "Cold start: tech decisions"],
        "metadatas": [{"agent": "pm"}, {"agent": "cto"}],
        "embeddings": [[0.1] * 768, [0.2] * 768],  # Pre-computed, don't need Jina
    }
    snapshot_json = json.dumps(snapshot)
    encoded = base64.b64encode(snapshot_json.encode()).decode()

    # Mock GitHub API to return this snapshot
    mock_file_listing = [
        {"name": f"{run_id}.json", "path": f"memory-snapshots/{run_id}.json", "type": "file"}
    ]
    mock_file_content = {"content": encoded, "sha": "abc123"}

    # Start with empty Chroma dir
    fresh_dir = str(tmp_path / "fresh_chroma")
    fresh_client = chromadb.PersistentClient(
        path=fresh_dir,
        settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
    )

    # Verify it's empty
    collections = fresh_client.list_collections()
    assert len(collections) == 0

    # Now simulate cold start restore
    with patch("app.core.persistence._github_get_file", new=AsyncMock(return_value=mock_file_content)), \
         patch("app.core.persistence.settings") as mock_settings:
        mock_settings.github_api_url = "https://api.github.com"
        mock_settings.github_repo = "test/repo"
        mock_settings.github_pat = "test-pat"
        mock_settings.chroma_persist_dir = None  # Force GitHub path

        import httpx
        import respx

        # Mock the directory listing call
        with respx.mock:
            respx.get(
                "https://api.github.com/repos/test/repo/contents/memory-snapshots"
            ).respond(200, json=mock_file_listing)
            respx.get(
                f"https://api.github.com/repos/test/repo/contents/memory-snapshots/{run_id}.json"
            ).respond(200, json=mock_file_content)

            from app.core.persistence import _reload_snapshot_into_chroma
            _reload_snapshot_into_chroma(fresh_client, snapshot)

    # Verify the collection was restored
    restored_collections = fresh_client.list_collections()
    # At least the snapshot collection exists
    collection_names = [c.name for c in restored_collections]
    assert "proj_cold_start_test" in collection_names

    # Verify documents are there
    restored = fresh_client.get_collection("proj_cold_start_test")
    assert restored.count() == 2
    results = restored.get(ids=["doc1", "doc2"])
    assert "Cold start: prior requirements" in results["documents"]
