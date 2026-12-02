# tests/conftest.py
import datetime
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import jwt
import pytest

from app.services.vector_store.async_pg_vector import AsyncPgVector

# Set environment variables early so config picks up test settings.
os.environ["TESTING"] = "1"
# Set DB_HOST (and DSN) to dummy values to avoid real connection attempts.
os.environ["DB_HOST"] = "localhost"  # or any dummy value
os.environ["DSN"] = "dummy://"

# -- Patch the vector store classes to bypass DB connection --

# Do this *before* importing any app modules.
from langchain_community.vectorstores.pgvector import PGVector


def dummy_post_init(self):
    # Skip extension creation
    pass


AsyncPgVector.__post_init__ = dummy_post_init
PGVector.__post_init__ = dummy_post_init

from langchain_core.documents import Document


class DummyVectorStore:
    def get_all_ids(self, owners=None) -> list[str]:
        return ["testid1", "testid2"]

    def get_filtered_ids(self, ids, owners=None) -> list[str]:
        dummy_ids = ["testid1", "testid2"]
        return [id for id in dummy_ids if id in ids]

    async def get_documents_by_ids(self, ids: list[str], owners=None) -> list[Document]:
        return [
            Document(page_content="Test content", metadata={"file_id": id})
            for id in ids
        ]

    def similarity_search_with_score_by_vector(self, embedding, k: int, filter: dict):
        doc = Document(
            page_content="Queried content",
            metadata={
                "file_id": filter.get("file_id", "testid1"),
                "user_id": "testuser",
            },
        )
        return [(doc, 0.9)]

    def add_documents(self, documents, ids=None, **kwargs):
        return ids

    async def aadd_documents(self, documents, ids=None, **kwargs):
        return ids

    async def delete(self, ids=None, collection_only: bool = False):
        return None

    async def delete_scoped(self, ids=None, owners=None):
        return None

    # Implement the missing as_retriever() method
    def as_retriever(self):
        # Return self or wrap with a dummy retriever if needed.
        return self


# -- Fixtures for the end-user assertion route and contract tests --------------
#
# Those tests keep the real SecureAIEmbeddings gateway call, so they cannot use
# tests/test_main.py's autouse fixture (it replaces embed_query/embed_documents).
# Helpers they share live in tests/end_user_assertion_support.py.


@pytest.fixture
def store(monkeypatch):
    """Vector-store stubs that record what would be written or rolled back."""
    from app.routes import document_routes
    from main import app

    recorded = SimpleNamespace(added=[], deleted_by_metadata=[])

    async def get_documents_by_ids(self, ids, owners=None, executor=None):
        return [
            Document(
                page_content="Test content",
                metadata={
                    "file_id": file_id,
                    "user_id": "testuser",
                    "provider": "gemini",
                    "model": "text-embedding-004",
                    "dimensions": 3,
                    "normalization_version": "none-v1",
                },
            )
            for file_id in ids
        ]

    async def asimilarity_search_with_score_by_vector(
        self, embedding, k, filter=None, executor=None
    ):
        doc = Document(
            page_content="Queried content",
            metadata={"file_id": "testid1", "user_id": "testuser"},
        )
        return [(doc, 0.1)]

    async def aadd_documents_with_embeddings(
        self, docs, embeddings, ids=None, executor=None
    ):
        recorded.added.extend(dict(doc.metadata) for doc in docs)
        return ids

    async def delete_by_metadata(self, metadata_filter, executor=None):
        recorded.deleted_by_metadata.append(dict(metadata_filter))

    async def get_all_ids(self, owners=None, executor=None):
        return ["testid1"]

    async def get_filtered_ids(self, ids, owners=None, executor=None):
        return [file_id for file_id in ids if file_id == "testid1"]

    async def delete_scoped(self, ids=None, owners=None, executor=None):
        return None

    async def healthy():
        return True

    for name, fn in {
        "get_documents_by_ids": get_documents_by_ids,
        "asimilarity_search_with_score_by_vector": asimilarity_search_with_score_by_vector,
        "aadd_documents_with_embeddings": aadd_documents_with_embeddings,
        "delete_by_metadata": delete_by_metadata,
        "get_all_ids": get_all_ids,
        "get_filtered_ids": get_filtered_ids,
        "delete_scoped": delete_scoped,
    }.items():
        monkeypatch.setattr(AsyncPgVector, name, fn)
    monkeypatch.setattr(document_routes, "is_health_ok", healthy)

    if getattr(app.state, "thread_pool", None) is None:
        app.state.thread_pool = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="test-worker"
        )
    return recorded


@pytest.fixture
def upload_dir(tmp_path, monkeypatch):
    from app.routes import document_routes

    monkeypatch.setattr(document_routes, "RAG_UPLOAD_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def auth(monkeypatch):
    """RAG JWT plus gateway key, as Secure LLM sends them."""
    from tests.end_user_assertion_support import GATEWAY_KEY, JWT_SECRET

    monkeypatch.setenv("JWT_SECRET", JWT_SECRET)
    token = jwt.encode(
        {
            "id": "testuser",
            "exp": datetime.datetime.now(datetime.timezone.utc)
            + datetime.timedelta(hours=1),
        },
        JWT_SECRET,
        algorithm="HS256",
    )
    return [("Authorization", f"Bearer {token}"), ("X-Polygraf-Gateway-Key", GATEWAY_KEY)]


@pytest.fixture
def logs(caplog):
    caplog.set_level(logging.DEBUG)
    return caplog
