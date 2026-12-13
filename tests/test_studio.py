import subprocess

import pytest

from fv import studio
from fv.video import probe


def _video(path, size="640x480", fps=50, seconds=3):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc=size={size}:rate={fps}:duration={seconds}", str(path)], check=True)
    return path


def test_any_upload_becomes_a_steady_16_9_clip(tmp_path):
    src = _video(tmp_path / "in.mov")
    out = studio.prepare_clip(studio.Job(src, start=1, seconds=1.5), tmp_path / "up")
    m = probe(out)
    assert (m.width, m.height, m.fps) == (854, 480, 25)
    assert 36 <= m.n_frames <= 39
    before = out.stat().st_mtime_ns
    again = studio.prepare_clip(studio.Job(src, start=1, seconds=1.5), tmp_path / "up")
    assert again == out and out.stat().st_mtime_ns == before


def test_unusable_uploads_get_a_readable_message(tmp_path):
    bad = tmp_path / "notes.mp4"
    bad.write_text("not a video")
    with pytest.raises(studio.ClipProblem, match="could not be read"):
        studio.prepare_clip(studio.Job(bad), tmp_path / "up")
    with pytest.raises(studio.ClipProblem, match="only 3 seconds"):
        studio.prepare_clip(studio.Job(_video(tmp_path / "in.mp4"), start=9), tmp_path / "up")


def test_clock_and_colour_inputs():
    assert studio.parse_clock("41:42") == 2502 and studio.parse_clock(" ") is None
    assert studio.hex_colour("rgba(224, 49.2, 91, 1)") == "#E0315B"
    assert studio.hex_colour("#F2F2F2") == "#F2F2F2"
    for bad in ("41.42", "41:75"):
        with pytest.raises(studio.ClipProblem):
            studio.parse_clock(bad)


def test_job_settings_reach_the_config():
    cfg = studio.job_config(studio.Job("x.mp4", team_names=("Reds", ""), clock="10:00", start=5))
    assert cfg["overlay"]["team_names"] == ["Reds", "Team B"]
    assert cfg["match"]["clock_at_start"] == 605
    assert cfg["match"]["possession_estimate"] is None


