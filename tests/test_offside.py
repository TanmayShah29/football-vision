import cv2
import numpy as np

from fv import offside as fo

L = 105.0


def test_direction_from_goalkeepers():
    assert fo.defending_low({0: [3.0, 4.0], 1: []}, {}, L / 2) == {0: True, 1: False}
    assert fo.defending_low({0: [], 1: [100.0]}, {}, L / 2) == {1: False, 0: True}
    assert fo.defending_low({0: [101.0], 1: [2.0]}, {}, L / 2) == {1: True, 0: False}


def test_direction_falls_back_to_mean_position():
    assert fo.defending_low({0: [], 1: []}, {0: [70.0, 80.0], 1: [30.0, 40.0]}, L / 2) == \
        {1: True, 0: False}


def test_second_last_defender_with_goalkeeper_visible():
    # defenders defend x = 0: GK at 1 m, back line at 10 and 12 m
    line, fl = fo.frame_offside(np.array([1.0, 10.0, 12.0]), np.array([True, False, False]),
                                np.array([8.0, 15.0]), ball_x=30.0, defends_low=True, length=L)
    assert line == 10.0
    assert fl.tolist() == [True, False]


def test_goalkeeper_off_screen_uses_last_outfield_defender():
    line, _ = fo.frame_offside(np.array([10.0, 12.0]), np.array([False, False]),
                               np.array([5.0]), ball_x=30.0, defends_low=True, length=L)
    assert line == 10.0


def test_attacker_behind_ball_not_flagged():
    # ball at 6 m is closer to goal than the attacker at 8 m: not offside
    _, fl = fo.frame_offside(np.array([1.0, 10.0]), np.array([True, False]), np.array([8.0]),
                             ball_x=6.0, defends_low=True, length=L)
    assert not fl.any()


def test_mirrored_direction_and_own_half():
    # defending the x = 105 goal: attacker at 40 m is in their own half, at 60 m is past the line
    line, fl = fo.frame_offside(np.array([104.0, 50.0]), np.array([True, False]),
                                np.array([40.0, 60.0]), ball_x=20.0, defends_low=False, length=L)
    assert line == 50.0
    assert fl.tolist() == [False, True]


def test_visible_depth_reads_camera_extent():
    # camera sees pitch x 20..60 m, full width, 10 px per metre
    src = np.float32([[20, 0], [60, 0], [60, 68], [20, 68]])
    dst = np.float32([[0, 0], [400, 0], [400, 680], [0, 680]])
    H = cv2.getPerspectiveTransform(src, dst)
    assert abs(fo.visible_depth(H, (400, 680), L, 68.0, defends_low=True) - 20) < 0.5
    assert abs(fo.visible_depth(H, (400, 680), L, 68.0, defends_low=False) - 60) < 0.5


def test_smooth_line_ignores_nan_and_spikes():
    x = np.array([10, 10, 30, 10, 10, np.nan, 10.0])
    out = fo.smooth_line(x, 2)
    assert out[2] == 10 and np.isnan(out[5])


def test_receiver_offside_at_pass():
    # defending x = 0: line at 10 m, ball at 30 m
    assert fo.receiver_offside(8.0, 10.0, 30.0, True, L)           # beyond line and ball
    assert not fo.receiver_offside(12.0, 10.0, 30.0, True, L)      # onside
    assert not fo.receiver_offside(8.0, 10.0, 6.0, True, L)        # behind the ball
    assert fo.receiver_offside(97.0, 95.0, 70.0, False, L)         # mirrored direction


def test_one_misassigned_keeper_track_does_not_flip_direction():
    low = fo.defending_low({0: [5.0] * 89, 1: [4.0] * 368}, {}, L / 2)
    assert low == {1: True, 0: False}
    gk = {97: np.full(89, 5.0), 53: np.full(157, 6.0), 8: np.full(3, 99.0)}
    assert fo.keepers_by_end(gk, low, L / 2) == {97: 1, 53: 1, 8: 0}
