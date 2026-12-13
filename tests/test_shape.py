import numpy as np

from fv import shape


def test_team_shape_width_line_and_speed():
    xy = np.array([[2.0, 30], [10, 10], [20, 30], [22, 50], [40, 40], [90, 20], [80, 30], [85, 60],
                   [70, 34]])
    team = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])
    gk = np.array([True] + [False] * 8)
    out = shape.team_shape([np.arange(9)], xy, np.full(9, 12.0), team, gk, {0: True, 1: False}, 105)
    assert out["width_m"][0].tolist() == [40, 40]
    assert out["line_m"][0].tolist() == [20, 20]      # second deepest outfielder, own goal line
    assert out["speed_kmh"][0].tolist() == [12, 12]


def test_readings_are_held_through_a_close_up():
    x = np.r_[np.full(5, np.nan), np.full(10, 30.0), np.full(20, np.nan), np.full(5, 40.0)][:, None]
    out = shape.steady(x, 5)[:, 0]
    assert np.isnan(out[:5]).all() and (out[5:35] == 30).all() and out[-1] == 40


def test_space_lead_needs_a_clear_margin():
    s = np.array([0.6, 0.52, 0.48, 0.51, 0.44, 0.49, 0.58])
    ev = shape.space_leads(s, 0.05)
    assert [(e["frame"], e["team"]) for e in ev] == [(0, 0), (4, 1), (6, 0)]


def test_line_move_reported_once_and_small_shifts_ignored():
    line = np.full((100, 2), 30.0)
    line[50:, 0] = 18.0
    line[50:, 1] = 34.0
    ev = shape.line_moves(line, 25, 8, 52.5)
    assert [(e["frame"], e["team"], e["kind"]) for e in ev] == [(50, 0, "line_back")]


def test_line_events_do_not_repeat_and_skip_an_attacking_team():
    line = np.c_[np.r_[np.full(50, 30.0), np.full(3, 20.0), np.full(47, 10.0)],
                 np.r_[np.full(50, 60.0), np.full(50, 80.0)]]
    assert [e["frame"] for e in shape.line_moves(line, 25, 8, 52.5) if e["frame"] < 70] == [50]
    assert all(e["team"] == 0 for e in shape.line_moves(line, 25, 8, 52.5))


def test_first_reading_fills_only_a_short_start():
    x = np.r_[np.full(3, np.nan), 0.4, 0.6, np.nan]
    assert shape.lead_in(x, 5)[:4].tolist() == [0.4] * 4
    assert np.isnan(shape.lead_in(x, 2)[:3]).all() and np.isnan(shape.lead_in(x, 5)[-1])
