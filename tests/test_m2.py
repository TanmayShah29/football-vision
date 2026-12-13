import numpy as np
import pytest
import supervision as sv

from fv import cache
from fv.config import load_config
from fv.detect import postprocess
from fv.track import PeopleTracker, frame_signature, is_cut

BALL, GK, PLAYER, REF = 0, 1, 2, 3


def dets(boxes, classes, conf=None):
    boxes = np.array(boxes, dtype=float)
    return sv.Detections(xyxy=boxes, class_id=np.array(classes),
                         confidence=np.array(conf if conf else [0.9] * len(boxes)))


def test_postprocess_cross_class_nms_keeps_ball():
    # a player and a referee box on the same person -> one survives; the ball is untouched
    d = dets([[0, 0, 10, 30], [1, 0, 11, 30], [4, 28, 6, 30]], [PLAYER, REF, BALL],
             [0.9, 0.6, 0.4])
    out = postprocess(d, BALL, nms_iou=0.5)
    assert sorted(out.class_id.tolist()) == [BALL, PLAYER]


def test_postprocess_keeps_separate_people():
    d = dets([[0, 0, 10, 30], [50, 0, 60, 30]], [PLAYER, PLAYER])
    assert len(postprocess(d, BALL, nms_iou=0.5)) == 2


def test_cache_roundtrip(tmp_path):
    frames = [dets([[0, 0, 10, 30], [4, 28, 6, 30]], [PLAYER, BALL]), sv.Detections.empty(),
              dets([[1, 0, 11, 30]], [GK])]
    frames[0].tracker_id = np.array([7, -1])
    frames[1].tracker_id = np.array([], dtype=int)
    frames[2].tracker_id = np.array([7])
    path = tmp_path / "c.npz"
    cache.save_frames(path, frames, {"n_frames": 3, "params": {"a": 1}})
    back = cache.load_frames(path)
    assert [len(d) for d in back] == [2, 0, 1]
    assert back[0].tracker_id.tolist() == [7, -1]
    assert back[2].class_id.tolist() == [GK]
    assert cache.load_meta(path)["params"] == {"a": 1}


def test_cut_detection():
    green = np.zeros((90, 160, 3), np.uint8)
    green[:] = (40, 160, 40)
    crowd = np.random.default_rng(0).integers(0, 255, (90, 160, 3), dtype=np.uint8)
    s_green = frame_signature(green)
    assert not is_cut(None, s_green, 0.5)
    assert not is_cut(s_green, frame_signature(green), 0.5)
    assert is_cut(s_green, frame_signature(crowd), 0.5)


@pytest.mark.parametrize("kind", ["bytetrack", "botsort"])
def test_tracker_keeps_id_on_moving_player(kind):
    cfg = dict(load_config()["tracker"], type=kind, cmc=False)
    tr = PeopleTracker(25.0, BALL, cfg)
    ids = set()
    for i in range(20):
        x = 100 + 2 * i
        out = tr.update(dets([[x, 100, x + 20, 160], [300, 300, 306, 306]], [PLAYER, BALL]))
        people = out[out.class_id != BALL]
        ids.update(people.tracker_id[people.tracker_id >= 0].tolist())
        ball = out[out.class_id == BALL]
        assert ball.tracker_id.tolist() == [-1]
    assert len(ids) == 1


def test_tracker_handles_empty_frame():
    import supervision as sv

    from fv.config import load_config
    from fv.track import PeopleTracker

    cfg = load_config()
    t = PeopleTracker(25.0, cfg["models"]["player"]["classes"]["ball"],
                      {**cfg["tracker"], "cmc": False})
    out = t.update(sv.Detections.empty(), np.zeros((72, 128, 3), np.uint8))
    assert out.tracker_id is not None and len(out) == 0


def test_cut_between_two_grass_views_is_found_but_a_pan_is_not():
    from fv.track import CutDetector

    rng = np.random.default_rng(0)
    wide = np.kron(rng.integers(60, 180, (9, 40)), np.ones((40, 40))).astype(np.uint8)
    wide = np.dstack([wide // 3, wide, wide // 3])
    cut = CutDetector(0.5, 13)
    assert not any(cut(wide[:, 8 * i:8 * i + 640]) for i in range(20))
    assert cut(wide[::-1, 900:1540])
