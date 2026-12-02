"""Shared helpers for the end-user assertion route and contract tests.

The fixtures these tests use (``store``, ``upload_dir``, ``auth``, ``logs``)
are in tests/conftest.py.
"""

import json

from fastapi.testclient import TestClient

from main import app

HEADER = "X-Polygraf-End-User-Assertion"
GATEWAY_KEY = "pgk_live_fake_test"
MODEL = "gemini/text-embedding-004"
JWT_SECRET = "testsecret"

EMBEDDING_ROUTES = ["/query", "/query_multiple", "/embed", "/embed-upload", "/local/embed"]
UPLOAD_ROUTES = ["/embed", "/embed-upload"]

client = TestClient(app)


def call(route, auth, upload_dir, extra_headers=(), content=b"hello world"):
    """Call one of the five embedding routes the way Secure LLM would."""
    headers = [*auth, *extra_headers]
    if route == "/query":
        return client.post(
            route,
            json={"query": "q", "file_id": "testid1", "embedding_model": MODEL},
            headers=headers,
        )
    if route == "/query_multiple":
        return client.post(
            route,
            json={"query": "q", "file_ids": ["testid1"], "embedding_model": MODEL},
            headers=headers,
        )
    if route in UPLOAD_ROUTES:
        field = "file" if route == "/embed" else "uploaded_file"
        return client.post(
            route,
            files={field: ("doc.txt", content, "text/plain")},
            data={"file_id": "testid1", "embedding_model": MODEL},
            headers=headers,
        )
    if route == "/local/embed":
        (upload_dir / "local.txt").write_bytes(content)
        return client.post(
            route,
            json={
                "filepath": "local.txt",
                "filename": "local.txt",
                "file_content_type": "text/plain",
                "file_id": "testid1",
                "embedding_model": MODEL,
            },
            headers=headers,
        )
    raise AssertionError(route)


def assert_secret_absent(response, logs, *secrets):
    for secret in secrets:
        assert secret not in response.text
        assert secret not in json.dumps(dict(response.headers))
        assert secret not in logs.text


def files_left(upload_dir):
    """Upload temp files left behind (the /local/embed input is not one)."""
    return [p for p in upload_dir.rglob("*") if p.is_file() and p.name != "local.txt"]
