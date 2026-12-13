import time

import pytest
from starlette.testclient import TestClient
from test_studio import _video

from fv import progress, studio
from fv.server import Studio, create_app


@pytest.fixture
def page(tmp_path):
    def work(job, device, say):
        say(1)
        for _ in progress.track(range(1000 if job.start else 2), 1000 if job.start else 2, "fake"):
            time.sleep(0.005)
        if job.team_names[0] == "bad":
            raise studio.ClipProblem("No wide view")
        return job.video, [{"frame": 50, "team": 1, "kind": "long_pass", "value": 31.0}]

    desk = Studio(work)
    desk.folder = tmp_path / "uploads"
    return TestClient(create_app(desk), base_url="http://localhost")


def _upload(page, tmp_path):
    data = _video(tmp_path / "in.mp4", fps=25).read_bytes()
    return page.post("/api/clips", content=data, headers={"X-Filename": "my%20clip.mp4"}).json()


def _start(page, clip, start=0, name="Reds"):
    return page.post("/api/runs", json={"clip": clip, "start": start, "seconds": 2,
                                        "names": [name, "Blues"], "colours": ["#ffffff", "#0000ff"],
                                        "clock": "10:00", "layout": "dashboard"})


def _wait(page):
    for _ in range(400):
        r = page.get("/api/run").json()
        if r["status"] != "running":
            return r
        time.sleep(0.01)
    raise AssertionError("run did not end")


def test_upload_run_and_download(page, tmp_path):
    up = _upload(page, tmp_path)
    assert up["seconds"] == pytest.approx(3, abs=0.1)
    run = _start(page, up["clip"]).json()
    end = _wait(page)
    assert end["status"] == "done"
    assert end["events"] == [{"at": 2.0, "clock": "10:02", "team": 1, "text": "Blues long pass 31 m"}]
    r = page.get(f"/api/runs/{run['id']}/video?download")
    assert r.headers["content-type"] == "video/mp4" and "football-vision.mp4" in str(r.headers)


def test_stop_and_one_run_at_a_time(page, tmp_path):
    clip = _upload(page, tmp_path)["clip"]
    run = _start(page, clip, start=1).json()
    assert _start(page, clip).status_code == 409
    page.post(f"/api/runs/{run['id']}/cancel", json={})
    assert _wait(page)["status"] == "cancelled"
    assert _start(page, clip).status_code == 200


def test_problems_are_explained(page, tmp_path):
    assert page.post("/api/clips", content=b"hi", headers={"X-Filename": "a.txt"}).status_code == 400
    assert "could not be read" in page.post("/api/clips", content=b"hi",
                                            headers={"X-Filename": "a.mp4"}).json()["error"]
    _start(page, _upload(page, tmp_path)["clip"], name="bad")
    assert _wait(page)["error"] == "No wide view"


def test_other_websites_cannot_start_runs(page):
    assert page.get("/", headers={"Host": "evil.example"}).status_code == 400
    r = page.post("/api/runs", content="{}", headers={"Content-Type": "text/plain"})
    assert r.status_code == 415
