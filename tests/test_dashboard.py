import numpy as np

from fv.config import load_config
from fv.overlay.dashboard import LAYOUTS, Dashboard


def _screen(i, layout="dashboard"):
    n = 500
    two = np.full((n, 2), 0.5)
    values = {k: two for k in ("possession", "passes", "recoveries", "box_entries", "distance_m",
                               "top_speed_kmh")}
    space = np.full(n, 0.6)
    space[:2] = np.nan
    dash = Dashboard(load_config(), layout, values, [], np.zeros(n, int), np.ones(n, bool), 25.0,
                     None, space, {k: two * 40 for k in ("width_m", "line_m", "speed_kmh")})
    w, h = dash.rect["video"][2:]
    return dash, dash.compose(np.zeros((h, w, 3), np.uint8), i, None)


def test_graph_and_timeline_fill_their_panels_from_the_first_frame():
    for i in (0, 10, 499):
        dash, img = _screen(i)
        x, y, w, _ = dash.rect["timeline"]
        strip = img[y + 80, x + 24:x + w - 24]
        assert (strip.min(axis=1) > 200).all()          # team A (white) right across
        x, y, w, _ = dash.rect["stats"]
        graph = img[y + 330, x + 24:x + w - 24]
        assert (graph.min(axis=1) > 150).all()


def test_every_layout_draws():
    for layout, rect in LAYOUTS.items():
        w, h = rect["size"]
        assert _screen(100, layout)[1].shape == (h, w, 3)
