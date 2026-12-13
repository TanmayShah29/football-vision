import numpy as np

from fv import metrics as fm

FPS = 25.0


def path(xy, frames=None):
    xy = np.asarray(xy, float)
    return fm.TrackPath(np.arange(len(xy)) if frames is None else np.asarray(frames), xy)


def test_smooth_path_fills_gaps():
    xy = np.array([[0, 0], [np.nan, np.nan], [2, 2.]])
    np.testing.assert_allclose(fm.smooth_path(xy, 1, 0)[1], [1, 1])


def test_constant_speed_measured():
    # 5 m/s along x = 18 km/h
    xy = np.c_[np.arange(100) * 5 / FPS, np.zeros(100)]
    m = fm.motion(path(xy), FPS, 51, 2, 36.0)
    np.testing.assert_allclose(np.nanmedian(m.speed_kmh), 18.0, atol=0.1)
    np.testing.assert_allclose(m.distance_m, 100 * 5 / FPS, rtol=0.03)


def test_standing_player_with_jitter_is_slow():
    rng = np.random.default_rng(0)
    xy = rng.normal(0, 0.15, (100, 2))  # 15 cm of position noise, not moving
    m = fm.motion(path(xy), FPS, 51, 2, 36.0)
    assert np.nanmedian(m.speed_kmh) < 2.0


def test_id_jump_marked_invalid_not_counted():
    xy = np.c_[np.arange(100) * 2 / FPS, np.zeros(100)]
    xy[50:] += [30.0, 0.0]  # track jumps 30 m: an ID switch, not a sprint
    m = fm.motion(path(xy), FPS, 51, 2, 36.0)
    assert m.invalid_frames > 0
    assert np.isnan(m.speed_kmh[50])
    assert m.max_speed_kmh <= 36.0
    assert m.distance_m < 30.0


def _people(n, frames):
    """frames: list of dicts {tid: (team, (x, y))} per frame."""
    out = []
    for f in frames:
        tids = np.array(list(f), int)
        out.append((tids, np.array([f[t][0] for t in f], int),
                    np.array([f[t][1] for t in f], float).reshape(-1, 2)))
    return out


def test_possession_switches_after_confirm_frames():
    a = {1: (0, (0, 0)), 2: (1, (10, 0))}
    frames = [a] * 20
    ball = np.r_[np.zeros((10, 2)), np.tile([10.0, 0.5], (10, 1))]  # ball moves to player 2
    pos = fm.possession(ball, _people(20, frames), radius_m=2.0, confirm_frames=4)
    assert pos.player[5] == 1 and pos.team[5] == 0
    assert pos.player[15] == 2 and pos.team[15] == 1
    assert [e["to_player"] for e in pos.events] == [1, 2]
    assert pos.events[1]["frame"] == 10  # backdated to when player 2 first had it


def test_brief_touch_does_not_switch():
    frames = [{1: (0, (0, 0)), 2: (1, (10, 0))}] * 20
    ball = np.zeros((20, 2))
    ball[8:10] = [10.0, 0.5]  # ball passes player 2 for 2 frames only
    pos = fm.possession(ball, _people(20, frames), radius_m=2.0, confirm_frames=4)
    assert set(pos.player[pos.player >= 0]) == {1}
    assert (pos.team == 0).all()


def test_loose_ball_keeps_last_team():
    frames = [{1: (0, (0, 0))}] * 10
    ball = np.r_[np.zeros((5, 2)), np.tile([30.0, 30.0], (5, 1))]  # ball flies away
    pos = fm.possession(ball, _people(10, frames), radius_m=2.0, confirm_frames=2)
    assert (pos.player[5:] == -1).all() and (pos.team[5:] == 0).all()
    assert fm.possession_share(pos.team) == {0: 1.0, 1: 0.0}


def test_track_seen_again_after_gap_is_not_one_run():
    # 2 s at 4 m/s, then the same ID reappears 40 m away after a 3 s gap (a cut)
    a = np.c_[np.arange(50) * 4 / FPS, np.zeros(50)]
    b = a + [40.0, 0.0]
    p = fm.TrackPath(np.r_[np.arange(50), np.arange(125, 175)], np.r_[a, b])
    m = fm.motion(p, FPS, 51, 2, 36.0)
    assert m.invalid_frames == 0
    np.testing.assert_allclose(np.nanmedian(m.speed_kmh), 14.4, atol=0.5)


def test_stretch_without_any_pitch_position_is_skipped():
    good = np.c_[np.arange(50) * 4 / FPS, np.zeros(50)]
    p = fm.TrackPath(np.r_[np.arange(50), np.arange(125, 175)],
                     np.r_[good, np.full((50, 2), np.nan)])
    m = fm.motion(p, FPS, 51, 2, 36.0)
    assert np.isfinite(m.speed_kmh[:50]).all() and np.isnan(m.speed_kmh[50:]).all()
    assert m.invalid_frames == 0


def _ev(f, a, ta, b, tb):
    return {"frame": f, "from_player": a, "from_team": ta, "to_player": b, "to_team": tb}


def test_brief_touch_is_not_a_turnover_but_a_real_one_is():
    team = np.r_[np.zeros(50, int), np.ones(5, int), np.zeros(45, int), np.ones(50, int)]
    ev = [_ev(0, -1, -1, 1, 0), _ev(50, 1, 0, 9, 1), _ev(55, 9, 1, 1, 0), _ev(100, 1, 0, 9, 1)]
    p = fm.drop_touches(fm.Possession(np.zeros(150, int), team, ev), 12)
    assert [e["frame"] for e in p.events] == [0, 100]
    assert (p.team[:100] == 0).all() and (p.team[100:] == 1).all()


def test_pass_around_a_touch_stays_a_pass():
    ev = [_ev(0, -1, -1, 1, 0), _ev(50, 1, 0, 9, 1), _ev(55, 9, 1, 2, 0)]
    p = fm.drop_touches(fm.Possession(np.zeros(90, int), np.zeros(90, int), ev), 12)
    assert p.events[1] == _ev(55, 1, 0, 2, 0)


def test_change_during_a_close_up_is_not_a_pass():
    player = np.full(100, -1)
    player[0:10], player[20:25], player[60:70] = 1, 2, 3
    seen = np.ones(100, bool)
    seen[30:50] = False
    ev = [_ev(0, -1, -1, 1, 0), _ev(20, 1, 0, 2, 0), _ev(60, 2, 0, 3, 0)]
    pos = fm.split_unseen(fm.Possession(player, np.zeros(100, int), ev), seen)
    assert pos.events[1]["from_player"] == 1 and pos.events[2]["from_player"] == -1


def test_carrier_kept_until_the_next_player_and_gaps_closed():
    player = np.full(40, -1)
    player[0:5], player[12:15], player[30:35] = 1, 1, 2
    pos = fm.Possession(player, np.zeros(40, int), [_ev(0, -1, -1, 1, 0), _ev(30, 1, 0, 2, 0)])
    c = fm.last_carrier(pos, np.ones(40, bool))
    assert (c[:30] == 1).all() and (c[30:] == 2).all()
    g = fm.close_gaps(player, c)
    assert (g[:15] == 1).all() and (g[15:30] == -1).all()   # ball in flight after the last touch
