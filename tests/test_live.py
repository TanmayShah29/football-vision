import numpy as np

from fv import live, space

PITCH, BOX = (105.0, 68.0), (16.5, 40.32)


def _compute(poss, events, ball, **kw):
    n = len(poss)
    rows = {"row_frame": np.zeros(0, int), "row_team": np.zeros(0, int),
            "row_speed": np.zeros(0), "row_track": np.zeros(0, int)} | kw
    return live.compute(n, 25.0, np.array(poss), events, rows["row_frame"], rows["row_team"],
                        rows["row_speed"], ball, {0: False, 1: True}, PITCH, BOX, 25.0, 5,
                        rows["row_track"])


def test_passes_and_ball_wins_accumulate_from_the_event_on():
    ev = [{"frame": 3, "from_team": 0, "to_team": 0}, {"frame": 6, "from_team": 0, "to_team": 1},
          {"frame": 1, "from_team": -1, "to_team": 0}]
    st = _compute([0] * 6 + [1] * 4, ev, np.full((10, 2), 50.0))
    assert st.values["passes"][2].tolist() == [0, 0] and st.values["passes"][3].tolist() == [1, 0]
    assert st.values["recoveries"][-1].tolist() == [0, 1]
    np.testing.assert_allclose(st.values["possession"][-1], [0.6, 0.4])


def test_box_entry_counts_once_and_only_in_opponents_box():
    ball = np.full((10, 2), 34.0)
    ball[:, 0] = [30, 20, 15, 12, 10, 10, 10, 10, 10, 10]   # into the box team 1 defends
    assert _compute([0] * 10, [], ball).values["box_entries"][-1].tolist() == [1, 0]
    assert _compute([1] * 10, [], ball).values["box_entries"][-1].tolist() == [0, 0]


def test_distance_and_sprint():
    f = np.arange(10)
    st = _compute([0] * 10, [], np.full((10, 2), 50.0), row_frame=f, row_team=np.ones(10, int),
                  row_speed=np.full(10, 27.0), row_track=np.full(10, 7))
    np.testing.assert_allclose(st.values["distance_m"][-1], [0, 27 / 3.6 * 10 / 25])
    assert [e["kind"] for e in st.feed] == ["sprint"]


def test_space_control_follows_position_and_run():
    cells = np.array([[10.0, 34.0], [30.0, 34.0], [20.0, 34.0]])
    xy = np.array([[10.0, 34.0], [30.0, 34.0]])
    c = space.control(cells, xy, np.zeros((2, 2)), np.array([0, 1]), 0.7, 2.0)
    assert c[0] > 0.9 and c[1] < 0.1 and abs(c[2] - 0.5) < 1e-9
    run = space.control(cells, xy, np.array([[6.0, 0], [0, 0]]), np.array([0, 1]), 0.7, 2.0)
    assert run[2] > 0.8   # team 0 is running into the middle


def test_visible_cells():
    H = np.array([[10.0, 0, 0], [0, 10.0, 0], [0, 0, 1]])   # 10 px per metre, pitch -> image
    out = space.visible(np.array([[10.0, 10.0], [100.0, 10.0]]), H, (640, 360))
    assert out.tolist() == [True, False]


def test_velocity_not_taken_across_a_gap():
    v = space.velocities(np.array([0, 1, 50]), np.array([1, 1, 1]),
                         np.array([[0.0, 0], [0.2, 0], [40.0, 0]]), 25.0)
    np.testing.assert_allclose(v[1], [5.0, 0])
    assert np.isnan(v[2]).all()


def test_top_speed_ignores_spikes_next_to_rejected_samples():
    f, t = np.arange(60), np.zeros(60, int)
    sp = np.full(60, 20.0)
    sp[40], sp[41] = 35.0, np.nan   # a jump: the cap rejected one sample, its neighbour is bogus
    held = live.sustained(f, t, sp, 5)
    assert np.nanmax(held) == 20.0 and np.isnan(held[38:50]).all()


def test_one_attack_is_one_box_entry_even_if_the_ball_flickers():
    ball = np.full((60, 2), 34.0)
    ball[:, 0] = 10
    ball[5:8] = np.nan
    ball[12:15, 0] = 20
    assert _compute([0] * 60, [], ball).values["box_entries"][-1].tolist() == [1, 0]


def test_space_map_survives_packing():
    c = np.array([0.0, 0.25, 1.0, np.nan])
    out = space.unpack(space.pack(c))
    np.testing.assert_allclose(out[:3], c[:3], atol=0.003)
    assert np.isnan(out[3])


def test_live_stats_handle_a_full_match_quickly():
    import time

    n, people = 135_000, 22                      # 90 min at 25 fps
    f = np.repeat(np.arange(n), people)
    t0 = time.perf_counter()
    _compute([0] * n, [], np.full((n, 2), 50.0), row_frame=f, row_team=np.tile([0, 1], n * 11),
             row_speed=np.full(n * people, 8.0), row_track=np.tile(np.arange(people), n))
    assert time.perf_counter() - t0 < 120
