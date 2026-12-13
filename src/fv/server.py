"""The web page's server: upload a clip, start a run, follow it, download the result.

It listens on this computer only. Runs go one at a time, because each needs the whole GPU."""

from __future__ import annotations

import logging
import threading
import time
import uuid
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from fv import progress, studio
from fv.config import load_config, resolve
from fv.device import select_device
from fv.live import clock_text
from fv.overlay.dashboard import event_text
from fv.video import probe

log = logging.getLogger(__name__)
WEB = Path(__file__).parent / "web"
VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".ts"}
MAX_UPLOAD = 8 * 1024**3
SECONDS_PER_FRAME = {"mps": 5.5}   # M1 MacBook Air: 4.2 over a long clip, 6.5 over a 3 s one


class Cancelled(Exception):
    pass


@dataclass
class Run:
    job: studio.Job
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = "running"             # running | done | failed | cancelled
    step: int = 0
    note: str = ""
    share: float = 0.0
    step_started: float = field(default_factory=time.monotonic)
    error: str = ""
    events: list[dict] = field(default_factory=list)
    video: Path | None = None
    stop: bool = False

    def enter(self, step: int, note: str = "") -> None:
        if self.stop:
            raise Cancelled
        self.step, self.note, self.share, self.step_started = step, note, 0.0, time.monotonic()

    def advance(self, share: float) -> None:
        if self.stop:
            raise Cancelled
        self.share = share

    def view(self) -> dict:
        spent = time.monotonic() - self.step_started
        left = spent * (1 - self.share) / self.share if self.share > 0.03 else None
        return {"id": self.id, "status": self.status, "step": self.step, "note": self.note,
                "share": round(self.share, 3), "left": left and round(left), "error": self.error,
                "events": self.events, "layout": self.job.layout,
                "stopping": self.stop and self.status == "running"}


class Studio:
    """Holds the uploads and the current run."""

    def __init__(self, work=studio.make_video) -> None:
        self.folder = resolve(load_config()["paths"]["cache"]) / "uploads"
        self.device, self.work = select_device(), work
        self.clips: dict[str, Path] = {}
        self.run: Run | None = None
        self.lock = threading.Lock()

    def start(self, job: studio.Job) -> Run | None:
        with self.lock:
            if self.run and self.run.status == "running":
                return None
            self.run = Run(job)
        threading.Thread(target=self._go, args=(self.run,), daemon=True).start()
        return self.run

    def _go(self, run: Run) -> None:
        try:
            with progress.listen(run.advance):
                run.video, feed = self.work(run.job, self.device, run.enter)
            names = studio.job_config(run.job)["overlay"]["team_names"]
            zero = studio.job_config(run.job)["match"]["clock_at_start"] or 0
            fps = probe(run.video).fps
            run.events = [{"at": e["frame"] / fps, "clock": clock_text(zero + e["frame"] / fps),
                           "team": e["team"], "text": f"{names[e['team']]} {event_text(e)}"}
                          for e in feed]
            run.status = "done"
        except Cancelled:
            run.status = "cancelled"
        except studio.ClipProblem as e:
            run.status, run.error = "failed", str(e)
        except Exception as e:  # shown on the page; the details go to the terminal
            log.exception("This run failed")
            run.status = "failed"
            run.error = f"Something broke while working on this clip ({type(e).__name__}). " \
                        "The details are in the terminal window."


def bad(text: str, code: int = 400) -> JSONResponse:
    return JSONResponse({"error": text}, status_code=code)


def create_app(desk: Studio, any_host: bool = False) -> Starlette:
    async def page(_: Request) -> FileResponse:
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})

    async def demo(_: Request) -> FileResponse:
        return FileResponse(WEB / "demo.mp4")

    async def info(_: Request) -> JSONResponse:
        return JSONResponse({"device": desk.device, "steps": studio.STEPS,
                             "seconds_per_frame": SECONDS_PER_FRAME.get(desk.device),
                             "run": desk.run and desk.run.view()})

    async def upload(request: Request) -> JSONResponse:
        ext = Path(request.headers.get("x-filename", "")).suffix.lower()
        if ext not in VIDEO_TYPES:
            return bad("That isn't a video file. MP4 and MOV work best.")
        desk.folder.mkdir(parents=True, exist_ok=True)
        key = uuid.uuid4().hex
        path, size = desk.folder / f"original_{key}{ext}", 0
        with path.open("wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD:
                    break
                f.write(chunk)
        meta = probe(path)
        if size > MAX_UPLOAD or meta.n_frames <= 0 or meta.fps <= 0:
            path.unlink()
            return bad("This file is over 8 GB. Cut it shorter first." if size > MAX_UPLOAD else
                       "This file could not be read as a video. Try an MP4.")
        desk.clips[key] = path
        return JSONResponse({"clip": key, "seconds": meta.n_frames / meta.fps})

    async def start(request: Request) -> JSONResponse:
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            return bad("Expected JSON.", 415)
        d = await request.json()
        video = desk.clips.get(d.get("clip", ""))
        if video is None:
            return bad("Choose your clip again. The app was restarted since you added it.")
        try:
            job = studio.Job(video, max(0.0, float(d["start"])), min(120.0, float(d["seconds"])),
                             tuple(str(n)[:20] for n in d["names"]), tuple(d["colours"]),
                             str(d["clock"]), d["layout"])
            studio.job_config(job)
        except studio.ClipProblem as e:
            return bad(str(e))
        except (KeyError, TypeError, ValueError):
            return bad("Some of the settings are missing.")
        run = desk.start(job)
        return JSONResponse(run.view()) if run else bad("A video is already being made.", 409)

    async def status(_: Request) -> JSONResponse:
        return JSONResponse(desk.run.view()) if desk.run else bad("Nothing is running.", 404)

    async def cancel(request: Request) -> JSONResponse:
        if desk.run and desk.run.id == request.path_params["id"]:
            desk.run.stop = True
        return JSONResponse({})

    async def video(request: Request) -> FileResponse | JSONResponse:
        run = desk.run
        if not run or run.id != request.path_params["id"] or not run.video:
            return bad("That video is gone.", 404)
        name = "football-vision.mp4" if "download" in request.query_params else None
        return FileResponse(run.video, media_type="video/mp4", filename=name)

    hosts = ["*"] if any_host else ["localhost", "127.0.0.1"]
    return Starlette(routes=[
        Route("/", page), Route("/demo.mp4", demo), Route("/api/info", info),
        Route("/api/clips", upload, methods=["POST"]), Route("/api/runs", start, methods=["POST"]),
        Route("/api/run", status), Route("/api/runs/{id}/cancel", cancel, methods=["POST"]),
        Route("/api/runs/{id}/video", video)],
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=hosts)])


def serve(port: int = 7860, open_browser: bool = True, any_host: bool = False) -> None:
    desk = Studio()
    for old in desk.folder.glob("original_*"):  # uploads from earlier sessions, already converted
        old.unlink()
    app, url = create_app(desk, any_host), f"http://localhost:{port}"
    print(f"\nFootball Vision is open at {url}\nPress Ctrl+C to close it.\n")
    if open_browser:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
