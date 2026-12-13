import cv2
import numpy as np

from fv import pitch as fp
from fv.config import load_config
from fv.overlay.pitch_lines import pitch_polylines

WH = (1280, 720)


def make_h(shift_x: float = 0.0) -> np.ndarray:
    """A plausible broadcast-like homography: pitch metres -> image px."""
    src = np.float32([[0, 0], [52.5, 0], [52.5, 68], [0, 68]])
    dst = np.float32([[100 + shift_x, 120], [1180 + shift_x, 120], [1500 + shift_x, 700],
                      [-200 + shift_x, 700]])
    return cv2.getPerspectiveTransform(src, dst)


def verts():
    return fp.vertices_m(fp.pitch_config(load_config()))


def test_real_pitch_dimensions():
    v = verts()
    assert v[:, 0].max() == 105.0 and v[:, 1].max() == 68.0


def test_fit_recovers_homography_and_ignores_off_frame_points():
    v, H = verts(), make_h()
    xy = fp.to_image(H, v)
    conf = np.ones(32)
    fit = fp.fit_homography(xy, conf, v, 0.5, 5, 8.0, WH)
    assert fit.H is not None and fit.reproj_px < 0.5
    m = fp.usable_keypoints(xy, conf, 0.5, WH)
    inside = (xy[:, 0] > 1) & (xy[:, 0] < WH[0] - 1) & (xy[:, 1] > 1) & (xy[:, 1] < WH[1] - 1)
    assert (m == inside).all()


def test_too_few_keypoints_gives_no_fit():
    v, H = verts(), make_h()
    conf = np.zeros(32)
    conf[:3] = 1.0
    assert fp.fit_homography(fp.to_image(H, v), conf, v, 0.5, 5, 8.0, WH).H is None


def test_roundtrip_image_pitch():
    H = make_h()
    pts = np.array([[10.0, 20.0], [40.0, 50.0]])
    np.testing.assert_allclose(fp.to_pitch(H, fp.to_image(H, pts)), pts, atol=1e-6)


def test_smoothing_fixes_one_bad_frame():
    v = verts()
    Hs = [make_h() for _ in range(9)]
    Hs[4] = make_h(shift_x=150.0)  # one wild per-frame fit
    out = fp.smooth_homographies(Hs, v, 3, WH)
    probe = np.array([[30.0, 34.0]])
    np.testing.assert_allclose(fp.to_image(out[4], probe), fp.to_image(make_h(), probe), atol=1.0)


def test_smoothing_keeps_a_steady_pan():
    v = verts()
    Hs = [make_h(shift_x=10.0 * i) for i in range(9)]  # camera panning 10 px/frame
    out = fp.smooth_homographies(Hs, v, 3, WH)
    probe = np.array([[30.0, 34.0]])
    np.testing.assert_allclose(fp.to_image(out[4], probe), fp.to_image(Hs[4], probe), atol=2.0)


def test_smoothing_does_not_cross_cuts():
    v = verts()
    Hs = [make_h() for _ in range(4)] + [make_h(shift_x=300.0) for _ in range(4)]
    out = fp.smooth_homographies(Hs, v, 3, WH, cuts=[4])
    probe = np.array([[30.0, 34.0]])
    np.testing.assert_allclose(fp.to_image(out[3], probe), fp.to_image(Hs[3], probe), atol=1e-3)


def test_penalty_arcs_drawn_outside_box_only():
    pc = fp.pitch_config(load_config())
    lines = pitch_polylines(pc)
    arcs = lines[len(pc.edges) + 1:]
    assert len(arcs) == 2
    assert (arcs[0][:, 0] > pc.penalty_box_length / 100).all()
    assert (arcs[1][:, 0] < (pc.length - pc.penalty_box_length) / 100).all()
