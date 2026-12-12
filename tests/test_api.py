from fastapi.testclient import TestClient

from grounded_rag.api import create_app


def test_api_health_ask_search(rag):
    with TestClient(create_app(rag=rag)) as client:
        h = client.get("/healthz").json()
        assert h["status"] == "ok" and h["chunks"] > 0
        r = client.post(
            "/ask", json={"question": "How long can the pump run dry?"}, headers={"x-request-id": "req123"}
        )
        body = r.json()
        assert r.status_code == 200 and not body["abstained"]
        assert body["citations"][0]["source"] == "pump-sop.md"
        assert body["trace"]["trace_id"] == "req123"
        assert {s["name"] for s in body["trace"]["spans"]} >= {"retrieve", "generate", "ask"}
        s = client.post("/search", json={"query": "relief valves", "k": 2}).json()
        assert len(s) == 2 and s[0]["source"] == "valve-notes.txt"


def test_api_validates_input(rag):
    with TestClient(create_app(rag=rag)) as client:
        assert client.post("/ask", json={"question": ""}).status_code == 422
        assert client.post("/search", json={"query": "x y", "k": 0}).status_code == 422
