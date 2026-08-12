"""
app/core/persistence.py — Chroma ↔ GitHub snapshot strategy.

Zero-cost memory persistence for Render's free tier:
- After each run: export Chroma collection → commit to GitHub repo
- On cold start: pull latest snapshots → reload into fresh local Chroma

If CHROMA_PERSIST_DIR is set (paid disk), this module is a no-op —
Chroma handles its own persistence natively.

Design note: snapshot is committed at run *completion*, so a crash
mid-run loses that run's memory additions. This is a deliberate
zero-cost tradeoff documented in README.md and docs/architecture.md.
"""
from __future__ import annotations

import base64
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from app.core.config import settings
from app.core.logging import get_logger
from app.core.retry import with_retry_http

if TYPE_CHECKING:
    import chromadb

logger = get_logger(__name__)

# GitHub API helpers
_GH_HEADERS = {
    "Authorization": f"Bearer {settings.github_pat}",
    "Accept": "application/vnd.github.v3+json",
    "X-GitHub-Api-Version": "2022-11-28",
}
_SNAPSHOT_DIR = "memory-snapshots"


def _github_file_path(run_id: str) -> str:
    return f"{_SNAPSHOT_DIR}/{run_id}.json"


@with_retry_http
async def _github_get_file(client: httpx.AsyncClient, path: str) -> dict[str, Any] | None:
    """Fetch a file from the GitHub repo. Returns None if not found (404)."""
    url = f"{settings.github_api_url}/repos/{settings.github_repo}/contents/{path}"
    resp = await client.get(url, headers=_GH_HEADERS)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.json()  # type: ignore[return-value]


@with_retry_http
async def _github_commit_file(
    client: httpx.AsyncClient,
    path: str,
    content: str,
    message: str,
    sha: str | None = None,
) -> None:
    """Create or update a file in the GitHub repo."""
    url = f"{settings.github_api_url}/repos/{settings.github_repo}/contents/{path}"
    payload: dict[str, Any] = {
        "message": message,
        "content": base64.b64encode(content.encode()).decode(),
    }
    if sha:
        payload["sha"] = sha
    resp = await client.put(url, headers=_GH_HEADERS, json=payload)
    resp.raise_for_status()


async def snapshot_run_to_github(
    chroma_client: "chromadb.Client",
    run_id: str,
    collection_name: str,
) -> None:
    """Export a Chroma collection to JSON and commit it to GitHub.

    Called at the end of each successful run. Skipped if CHROMA_PERSIST_DIR
    is set (Chroma handles persistence natively on a mounted disk).
    """
    if settings.chroma_persist_dir:
        logger.info("persistence_skipped", reason="CHROMA_PERSIST_DIR set")
        return

    try:
        collection = chroma_client.get_collection(name=collection_name)
        results = collection.get(include=["documents", "metadatas", "embeddings"])
        snapshot = {
            "run_id": run_id,
            "collection_name": collection_name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ids": results.get("ids", []),
            "documents": results.get("documents", []),
            "metadatas": results.get("metadatas", []),
            # Embeddings are stored as lists (JSON-serialisable)
            "embeddings": (
                [e.tolist() if hasattr(e, "tolist") else e for e in results["embeddings"]]
                if results.get("embeddings")
                else []
            ),
        }
        snapshot_json = json.dumps(snapshot)
        path = _github_file_path(run_id)

        async with httpx.AsyncClient(timeout=30) as client:
            # Check if file already exists (to get its sha for update)
            existing = await _github_get_file(client, path)
            sha = existing["sha"] if existing else None
            await _github_commit_file(
                client,
                path=path,
                content=snapshot_json,
                message=f"chore: memory snapshot run_id={run_id}",
                sha=sha,
            )
        logger.info("snapshot_committed", run_id=run_id, path=path)

    except Exception as e:
        # Non-fatal: log and continue. Memory loss on next cold start is the tradeoff.
        logger.error("snapshot_failed", run_id=run_id, error=str(e))


async def restore_snapshots_on_startup(chroma_client: "chromadb.Client") -> None:
    """Pull recent GitHub snapshots and reload them into local Chroma on cold start.

    Called once during app startup, before serving traffic.
    Skipped if CHROMA_PERSIST_DIR is set.
    """
    if settings.chroma_persist_dir:
        logger.info("restore_skipped", reason="CHROMA_PERSIST_DIR set")
        return

    logger.info("restore_starting", repo=settings.github_repo)
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            # List snapshots directory
            url = f"{settings.github_api_url}/repos/{settings.github_repo}/contents/{_SNAPSHOT_DIR}"
            resp = await client.get(url, headers=_GH_HEADERS)
            if resp.status_code == 404:
                logger.info("restore_no_snapshots", reason="directory not found")
                return
            resp.raise_for_status()
            files = resp.json()

            restored = 0
            for f in files:
                if not f["name"].endswith(".json"):
                    continue
                file_data = await _github_get_file(client, f["path"])
                if not file_data:
                    continue
                raw = base64.b64decode(file_data["content"]).decode()
                snapshot = json.loads(raw)
                _reload_snapshot_into_chroma(chroma_client, snapshot)
                restored += 1

        logger.info("restore_complete", snapshots_loaded=restored)
    except Exception as e:
        logger.error("restore_failed", error=str(e))


def _reload_snapshot_into_chroma(
    chroma_client: "chromadb.Client", snapshot: dict[str, Any]
) -> None:
    """Load a single snapshot dict back into a Chroma collection."""
    collection_name = snapshot["collection_name"]
    ids = snapshot.get("ids", [])
    if not ids:
        return

    try:
        collection = chroma_client.get_or_create_collection(name=collection_name)
        existing = set(collection.get(ids=ids)["ids"])
        new_ids = [i for i in ids if i not in existing]
        if not new_ids:
            return

        idx_map = {id_: i for i, id_ in enumerate(ids)}
        new_indices = [idx_map[i] for i in new_ids]

        docs = snapshot.get("documents") or []
        metas = snapshot.get("metadatas") or []
        embs = snapshot.get("embeddings") or []

        add_kwargs: dict[str, Any] = {
            "ids": new_ids,
            "documents": [docs[i] for i in new_indices] if docs else None,
            "metadatas": [metas[i] for i in new_indices] if metas else None,
        }
        if embs:
            add_kwargs["embeddings"] = [embs[i] for i in new_indices]

        collection.add(**{k: v for k, v in add_kwargs.items() if v is not None})
        logger.info(
            "snapshot_reloaded",
            collection=collection_name,
            count=len(new_ids),
        )
    except Exception as e:
        logger.error("snapshot_reload_failed", collection=collection_name, error=str(e))
