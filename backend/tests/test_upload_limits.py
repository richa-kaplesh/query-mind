import asyncio
import io
import threading
import time
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from api import router as router_module
from api.upload_limits import UploadTooLargeError, reject_oversized_upload, save_upload
from config import settings
from core.indexer import Indexer
from core.sessions import Session


def test_save_upload_writes_a_file_under_the_limit(tmp_path):
    target = tmp_path / "ok.csv"
    assert save_upload(io.BytesIO(b"a,b\n1,2\n"), target, limit=100) == 8
    assert target.read_bytes() == b"a,b\n1,2\n"


def test_save_upload_stops_once_the_limit_is_passed(tmp_path):
    with pytest.raises(UploadTooLargeError):
        save_upload(io.BytesIO(b"x" * 101), tmp_path / "big.csv", limit=100)


def test_middleware_rejects_a_declared_oversized_upload(monkeypatch):
    monkeypatch.setattr(settings, "max_upload_mb", 1)
    app = FastAPI()
    app.middleware("http")(reject_oversized_upload)

    @app.post("/upload")
    async def upload():
        return {"ok": True}

    client = TestClient(app)
    big = client.post("/upload", content=b"x" * (2 * 1024 * 1024))
    small = client.post("/upload", content=b"x" * 1024)
    assert big.status_code == 413
    assert small.status_code == 200


def _session(path):
    return Session(id="sid", conversation_id="cid", indexer=Indexer(),
                   file_path=path, file_type=".csv", filename="f.csv", status="processing")


def test_ingests_run_one_at_a_time(monkeypatch):
    running, peak = [0], [0]
    lock = threading.Lock()

    def fake_load(path):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.05)
        with lock:
            running[0] -= 1
        return "error", "fake"

    monkeypatch.setattr(router_module.worker_manager, "load_file", fake_load)

    async def run():
        class State:
            ingest_slots = asyncio.Semaphore(1)
        await asyncio.gather(*(router_module.ingest_document(_session(f"f{i}.csv"), State) for i in range(3)))

    asyncio.run(run())
    assert peak[0] == 1


def test_queued_ingest_for_a_replaced_file_is_skipped(monkeypatch):
    calls = []
    monkeypatch.setattr(router_module.worker_manager, "load_file", lambda path: calls.append(path) or ("error", "x"))
    session = _session("old.csv")

    async def run():
        class State:
            ingest_slots = asyncio.Semaphore(1)
        await State.ingest_slots.acquire()
        task = asyncio.create_task(router_module.ingest_document(session, State))
        await asyncio.sleep(0)
        session.file_path = "new.csv"
        State.ingest_slots.release()
        await task

    asyncio.run(run())
    assert calls == []
