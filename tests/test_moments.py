import numpy as np

from fv import moments as fm


def ev(frame, fp, tp, ft, tt):
    return {"frame": frame, "from_player": fp, "to_player": tp, "from_team": ft, "to_team": tt}


def test_won_ball_only_on_team_change():
    out = fm.won_ball([ev(10, -1, 1, -1, 0), ev(20, 1, 2, 0, 0), ev(30, 2, 7, 0, 1)])
    assert [(m.frame, m.track, m.team) for m in out] == [(30, 7, 1)]


def test_long_pass_needs_distance():
    player = np.array([1] * 10 + [-1] * 5 + [2] * 5 + [-1] * 5 + [3] * 5)
    ball = np.zeros((30, 2))
    ball[15:20] = [25.0, 0.0]   # receiver 2 is 25 m away
    ball[25:] = [30.0, 0.0]     # receiver 3 only 5 m further
    events = [ev(15, 1, 2, 0, 0), ev(25, 2, 3, 0, 0)]
    out = fm.long_passes(events, player, ball, 20.0)
    assert [(m.track, m.frame, round(m.value)) for m in out] == [(1, 9, 25)]


def test_sprint_needs_duration():
    v = np.r_[np.full(10, 15.0), np.full(30, 27.0), np.full(10, 15.0), np.full(10, 28.0)]
    out = fm.sprints(np.arange(len(v)), v, 4, 1, 25.0, 25)
    assert [(m.frame, m.value) for m in out] == [(10, 27.0)]


def test_sprint_next_to_glitch_ignored():
    v = np.r_[np.full(30, 33.0), np.nan, np.full(5, 15.0)]
    assert fm.sprints(np.arange(len(v)), v, 4, 1, 25.0, 25) == []


def test_schedule_spaces_callouts_and_prefers_priority():
    a = fm.Moment(0, 1, 0, "sprint", 27, 1)
    b = fm.Moment(10, 2, 1, "won_ball", 0, 3)   # outranks a, early in a's slot: replaces it
    c = fm.Moment(40, 3, 1, "sprint", 26, 1)    # inside b's slot + cooldown: dropped
    d = fm.Moment(200, 4, 0, "long_pass", 30, 2)
    out = fm.schedule([a, b, c, d], show_frames=60, cooldown_frames=50)
    assert [m.track for m in out] == [2, 4]


def test_wide_shots_found_inside_a_shot_but_not_across_cuts():
    from fv.export import wide_shots

    looks = np.zeros(200, bool)
    looks[50:100] = True        # replay wipe at 50 that the cut detector missed, hard cut at 100
    looks[60:63] = False        # detector flicker
    looks[150:155] = True       # a moment that happens to look wide
    out = wide_shots([100], looks, 25, 0.7)
    assert out[60:100].all() and not out[:45].any() and not out[100:].any()
