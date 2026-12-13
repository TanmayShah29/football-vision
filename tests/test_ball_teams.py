import numpy as np
import supervision as sv

from fv import ball as fb
from fv import teams as ft

NAN = np.nan


def line(n, start=(100.0, 100.0), step=(5.0, 0.0)):
    return np.array([[start[0] + i * step[0], start[1] + i * step[1]] for i in range(n)])


# --- ball -------------------------------------------------------------------

def test_best_ball_picks_most_confident():
    a = sv.Detections(xyxy=np.array([[0, 0, 10, 10.]]), confidence=np.array([0.4]),
                      class_id=np.array([0]))
    b = sv.Detections(xyxy=np.array([[20, 20, 30, 30.]]), confidence=np.array([0.8]),
                      class_id=np.array([0]))
    xy, c = fb.best_ball([a, b, sv.Detections.empty()])
    assert xy.tolist() == [25.0, 25.0] and c == 0.8
    xy, c = fb.best_ball([sv.Detections.empty()])
    assert np.isnan(xy).all() and c == 0.0


def test_outlier_rejected():
    xy = line(11)
    xy[5] = [600.0, 400.0]  # a sock/head 500 px away for one frame
    out = fb.reject_outliers(xy, max_step=40, window=5)
    assert np.isnan(out[5]).all()
    assert (~np.isnan(out[:, 0])).sum() == 10


def test_fast_real_ball_kept():
    xy = line(11, step=(30.0, 0.0))  # a hard pass: 30 px/frame, under the 40 px limit
    out = fb.reject_outliers(xy, max_step=40, window=5)
    assert not np.isnan(out).any()


def test_fill_short_gap_not_long_gap_or_cut():
    xy = line(30)
    xy[5:8] = NAN     # short gap -> filled
    xy[12:28] = NAN   # long gap -> left
    out = fb.fill_gaps(xy, max_gap=5)
    np.testing.assert_allclose(out[5:8], line(30)[5:8])
    assert np.isnan(out[12:28]).all()
    cut = fb.fill_gaps(xy, max_gap=5, cuts=[6])  # never interpolate across a shot cut
    assert np.isnan(cut[5:8]).all()


def test_clean_reports_coverage():
    xy = line(20)
    xy[3:5] = NAN
    xy[10] = [900.0, 900.0]
    cfg = {"max_step_px_720": 40, "outlier_window": 5, "max_gap_frames": 4}
    track, stats = fb.clean(xy, np.full(20, 0.5), cfg, frame_h=720)
    assert stats["raw"] == 0.9 and stats["rejected"] == 1 and stats["after_fill"] == 1.0
    assert (track.status == fb.INTERPOLATED).sum() == 3
    assert track.coverage()["with_position"] == 1.0


# --- teams ------------------------------------------------------------------

def test_torso_crop_region_and_small_box():
    frame = np.zeros((200, 200, 3), np.uint8)
    cfg = {"min_box_height": 24, "torso_top": 0.25, "torso_bottom": 0.75, "torso_width": 0.5}
    crop = ft.torso_crop(frame, np.array([0, 0, 40, 100.]), cfg)
    assert crop.shape[:2] == (50, 20)
    assert ft.torso_crop(frame, np.array([0, 0, 10, 20.]), cfg) is None


def test_vote_majority_and_agreement():
    team, agree = ft.vote([1, 1, 1, 2, 2], np.array([0, 0, 1, 1, 1]))
    assert team == {1: 0, 2: 1}
    assert agree[1] == 2 / 3 and agree[2] == 1.0


def test_sample_tracks_spread_and_majority_class():
    frames = []
    for f in range(10):
        frames.append(sv.Detections(xyxy=np.array([[0, 0, 10, 30.], [50, 0, 60, 30.]]),
                                    class_id=np.array([2, 1 if f else 2]),
                                    tracker_id=np.array([7, 9])))
    picked, cls = ft.sample_tracks(frames, {1, 2}, k=3)
    assert [s.frame for s in picked[7]] == [0, 4, 9]
    assert cls == {7: 2, 9: 1}  # track 9 is a goalkeeper in 9 of 10 frames


def test_order_by_brightness_makes_light_kit_team_0():
    white = np.full((10, 10, 3), 240, np.uint8)
    dark = np.full((10, 10, 3), 30, np.uint8)
    team, kit = ft.order_by_brightness({1: 1, 2: 0}, [white, dark], [1, 2])
    assert team == {1: 0, 2: 1} and kit[0] == [240, 240, 240]


def test_goalkeeper_joins_nearest_team():
    d = sv.Detections(xyxy=np.array([[0, 0, 10, 30.], [20, 0, 30, 30.], [500, 0, 510, 30.],
                                     [520, 0, 530, 30.], [40, 0, 50, 30.]]),
                      class_id=np.array([2, 2, 2, 2, 1]), tracker_id=np.array([1, 2, 3, 4, 5]))
    assert ft.assign_goalkeepers([d], {1: 0, 2: 0, 3: 1, 4: 1}, {5}) == {5: 0}
