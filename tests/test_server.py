import importlib

from fastapi.testclient import TestClient


def test_rejects_non_video_and_unknown_job(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPMIND_DATA", str(tmp_path))
    import app.config, app.server
    importlib.reload(app.config); importlib.reload(app.server)
    client = TestClient(app.server.app)
    assert client.get("/").status_code == 200
    r = client.post("/api/jobs", files={"file": ("notes.txt", b"hi", "text/plain")})
    assert r.status_code == 400
    assert client.get("/api/jobs/nope").status_code == 404
