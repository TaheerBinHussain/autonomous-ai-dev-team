"""
tests/conftest.py — Shared pytest fixtures.

Rules enforced here:
- LLM calls are ALWAYS mocked (never hit real Groq/Gemini)
- GitHub API calls are ALWAYS mocked (never hit real GitHub)
- Jina embedding calls are ALWAYS mocked (never hit real Jina)
- Real local A2A servers MAY be used in integration tests (on loopback)
"""
from __future__ import annotations

import asyncio
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import AsyncClient

# ── Event loop ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def event_loop():
    """Session-scoped event loop for all async tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


# ── Env setup ─────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def mock_env_vars(monkeypatch):
    """Ensure all tests have the required env vars set (to safe test values)."""
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GITHUB_PAT", "test-github-pat")
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-jina-key")
    monkeypatch.setenv("GITHUB_REPO", "test-user/test-repo")
    monkeypatch.setenv("ENVIRONMENT", "development")


# ── LLM mock fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def mock_groq_response():
    """Returns a mock LLM completion response."""
    def make_response(content: str = "Mock LLM response"):
        mock = MagicMock()
        mock.choices = [MagicMock()]
        mock.choices[0].message.content = content
        mock.choices[0].finish_reason = "stop"
        return mock
    return make_response


@pytest.fixture
def mock_openai_client(mock_groq_response):
    """Mock AsyncOpenAI client — never hits real API."""
    with patch("openai.AsyncOpenAI") as mock_cls:
        mock_instance = AsyncMock()
        mock_instance.chat.completions.create = AsyncMock(
            return_value=mock_groq_response('{"response": "Mock CEO response"}')
        )
        mock_cls.return_value = mock_instance
        yield mock_instance


# ── Embedding mock ────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def mock_embeddings():
    """Mock Jina AI embedding API — always returns deterministic vectors."""
    async def fake_embed_texts(texts: list[str]) -> list[list[float]]:
        # Return a simple deterministic embedding (768-dim of 0.1)
        return [[0.1] * 768 for _ in texts]

    async def fake_embed_single(text: str) -> list[float]:
        return [0.1] * 768

    with patch("app.agents.memory.embeddings.embed_texts", side_effect=fake_embed_texts), \
         patch("app.agents.memory.embeddings.embed_single", side_effect=fake_embed_single):
        yield


# ── GitHub API mock ───────────────────────────────────────────────────────────

@pytest.fixture
def mock_github_api():
    """Mock all GitHub API calls — never hits real GitHub."""
    with patch("app.core.persistence._github_get_file") as mock_get, \
         patch("app.core.persistence._github_commit_file") as mock_commit:
        mock_get.return_value = None  # No existing file by default
        mock_commit.return_value = None
        yield {"get": mock_get, "commit": mock_commit}


# ── Chroma fixtures ───────────────────────────────────────────────────────────

@pytest.fixture
def temp_chroma_dir(tmp_path):
    """Provide a temp directory for Chroma in tests."""
    chroma_dir = tmp_path / "chroma_test"
    chroma_dir.mkdir()
    return str(chroma_dir)


@pytest.fixture
def test_vector_store(temp_chroma_dir):
    """Create a VectorStore with a temp directory."""
    from unittest.mock import patch
    with patch("app.agents.memory.vector_store.settings") as mock_settings:
        mock_settings.chroma_local_dir = temp_chroma_dir
        mock_settings.chroma_persist_dir = temp_chroma_dir
        from app.agents.memory.vector_store import VectorStore
        store = VectorStore(project_id="test-project")
        yield store


# ── TraceStore fixture ────────────────────────────────────────────────────────

@pytest.fixture
def fresh_trace_store():
    """Return a fresh TraceStore (not the singleton) for isolation."""
    from app.agents.tracing import TraceStore
    return TraceStore()


# ── Run ID fixture ────────────────────────────────────────────────────────────

@pytest.fixture
def run_id():
    return str(uuid.uuid4())


# ── Agent status mock ─────────────────────────────────────────────────────────

@pytest.fixture
def all_agents_up():
    """Patch agent_status so all agents report as 'up'."""
    from app.models.agent_schemas import AgentStatus
    mock_statuses = {
        name: AgentStatus(name=name, status="up", restart_count=0)
        for name in ["ceo", "cto", "product_manager", "engineer", "reviewer",
                     "devops", "qa", "marketing", "research"]
    }
    with patch("app.core.supervisor.agent_status", mock_statuses), \
         patch("app.core.supervisor.is_agent_up", return_value=True):
        yield mock_statuses
