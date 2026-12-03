"""GET /health reports the database through its HTTP status (polygraf-ai/rag_api#5).

Secure LLM's readiness check and the AWS load balancer read only the status
code, so a database that does not answer must be a 503, not a 200 whose body
happens to mention 503. Only the connection pool is faked: the route, the
dispatch in app.utils.health and pg_health_check all run for real.
"""

import contextlib

import pytest
from fastapi.testclient import TestClient

from app.services.database import PSQLDatabase


class _Connection:
    def __init__(self, calls):
        self._calls = calls

    async def fetchval(self, query):
        self._calls.append(query)
        return 1


class _Pool:
    def __init__(self):
        self.calls = []

    @contextlib.asynccontextmanager
    async def acquire(self):
        yield _Connection(self.calls)


@pytest.fixture
def client(monkeypatch):
    from main import app

    # With a JWT secret set, every other route needs a token; /health must not.
    monkeypatch.setenv("JWT_SECRET", "testsecret")
    return TestClient(app)


def _pool_returns(monkeypatch, pool):
    async def get_pool():
        return pool

    monkeypatch.setattr(PSQLDatabase, "get_pool", staticmethod(get_pool))


def _pool_raises(monkeypatch, error):
    async def get_pool():
        raise error

    monkeypatch.setattr(PSQLDatabase, "get_pool", staticmethod(get_pool))


def test_reachable_database_is_200_up(client, monkeypatch):
    pool = _Pool()
    _pool_returns(monkeypatch, pool)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "UP"}
    assert pool.calls == ["SELECT 1"]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(ConnectionRefusedError(111, "Connection refused"), id="refused"),
        pytest.param(TimeoutError(), id="timeout"),
        pytest.param(OSError("could not translate host name"), id="dns"),
    ],
)
def test_unreachable_database_is_503_down(client, monkeypatch, error):
    _pool_raises(monkeypatch, error)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "DOWN"}


def test_failing_health_check_is_503_down(client, monkeypatch):
    from app.routes import document_routes

    async def broken():
        raise RuntimeError("health dependency raised")

    monkeypatch.setattr(document_routes, "is_health_ok", broken)

    response = client.get("/health")

    assert response.status_code == 503
    body = response.json()
    assert isinstance(body, dict)
    assert body["status"] == "DOWN"
