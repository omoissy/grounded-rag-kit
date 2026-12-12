from fastapi.testclient import TestClient

from grounded_rag.api import create_app


def _preflight(client, origin):
    return client.options("/ask", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})


def test_cors_allows_demo_origin_and_blocks_others(rag, monkeypatch):
    monkeypatch.delenv("GRK_CORS_ORIGINS", raising=False)
    with TestClient(create_app(rag=rag)) as client:
        assert _preflight(client, "https://omoissy.github.io").headers["access-control-allow-origin"] == (
            "https://omoissy.github.io"
        )
        assert "access-control-allow-origin" not in _preflight(client, "https://evil.example").headers


def test_cors_origins_from_env(rag, monkeypatch):
    monkeypatch.setenv("GRK_CORS_ORIGINS", "https://a.example, https://b.example")
    with TestClient(create_app(rag=rag)) as client:
        assert (
            _preflight(client, "https://b.example").headers["access-control-allow-origin"]
            == "https://b.example"
        )
