import numpy as np
import supervision as sv

from fv import teams as ft
from fv.config import load_config
from fv.track import PeopleTracker

WHITE, RED, YELLOW = np.array([40.0, 0, 5]), np.array([25.0, 20, 10]), np.array([42.0, -20, 70])


def test_roles_corrected_by_shirt_colour():
    kit = {1: WHITE, 2: WHITE + 3, 3: RED, 4: RED + 3, 5: YELLOW, 6: WHITE + 1, 7: YELLOW + 5}
    team, gks, neither = ft.check_kits({1: 0, 2: 0, 3: 1, 4: 1, 5: 1}, kit, {6, 7}, 14, 35)
    assert neither == {5}                      # referee detected as a player
    assert team[6] == 0 and gks == {7}         # outfield player called a goalkeeper; real keeper
    assert team[1] == team[2] == 0 and team[3] == team[4] == 1


def test_ids_are_not_reused_after_a_cut():
    cfg = load_config()
    tr = PeopleTracker(25.0, 0, {**cfg["tracker"], "type": "bytetrack"})
    det = sv.Detections(xyxy=np.array([[10.0, 10, 40, 90], [200.0, 10, 230, 90]]),
                        confidence=np.array([0.9, 0.9]), class_id=np.array([2, 2]))
    first = {int(t) for _ in range(6) for t in tr.update(det).tracker_id}
    tr.reset()
    second = {int(t) for _ in range(6) for t in tr.update(det).tracker_id}
    assert first and second and not first & second
