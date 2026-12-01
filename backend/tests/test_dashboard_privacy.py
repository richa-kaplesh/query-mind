import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from api import dashboard_routes
from config import settings
from core.tracer import TraceStore


@pytest.fixture
def store():
    store = TraceStore()
    store.start_trace("a.csv", "question from A", "session-a")
    store.start_trace("b.csv", "question from B", "session-b")
    return store


@pytest.fixture
def client(store):
    app = FastAPI()
    app.state.trace_store = store
    app.include_router(dashboard_routes.router)
    return TestClient(app)


def test_store_filters_by_session(store):
    assert [t["query"] for t in store.get_all("session-a")] == ["question from A"]
    assert len(store.get_all()) == 2
    assert all("_session" not in t for t in store.get_all())


def test_store_hides_other_sessions_trace_by_id(store):
    trace_b = store.get_all("session-b")[0]
    assert store.get(trace_b["id"], "session-a") is None
    assert store.get(trace_b["id"], "session-b")["query"] == "question from B"


def test_traces_need_a_session(client):
    assert client.get("/dashboard/traces").status_code == 401


def test_traces_show_only_the_callers_session(client):
    res = client.get("/dashboard/traces", headers={"X-Session-Id": "session-a"})
    assert res.status_code == 200
    assert [t["query"] for t in res.json()] == ["question from A"]


def test_trace_by_id_from_another_session_is_not_found(client, store):
    trace_b = store.get_all("session-b")[0]
    res = client.get(f"/dashboard/traces/{trace_b['id']}", headers={"X-Session-Id": "session-a"})
    assert res.status_code == 404


def test_admin_key_sees_every_session(client, monkeypatch):
    monkeypatch.setattr(settings, "dashboard_admin_key", "secret-admin")
    res = client.get("/dashboard/traces", headers={"X-Admin-Key": "secret-admin"})
    assert len(res.json()) == 2


def test_wrong_admin_key_falls_back_to_session_rules(client, monkeypatch):
    monkeypatch.setattr(settings, "dashboard_admin_key", "secret-admin")
    assert client.get("/dashboard/traces", headers={"X-Admin-Key": "guess"}).status_code == 401


def test_empty_admin_key_setting_never_grants_access(client, monkeypatch):
    monkeypatch.setattr(settings, "dashboard_admin_key", "")
    assert client.get("/dashboard/traces", headers={"X-Admin-Key": ""}).status_code == 401
