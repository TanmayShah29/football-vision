"""Stage runners. Each expensive stage caches to cache/<clip>/ so later stages and overlays reuse it."""

from __future__ import annotations

import time
from pathlib import Path

from tqdm import tqdm

from fv import cache
from fv.config import resolve
from fv.video import H264Writer, probe, read_frames


def clip_dir(cfg: dict, clip: Path, max_frames: int | None = None) -> Path:
    """cache/<clip>/, or cache/<clip>__first<N>/ for partial runs so they never overwrite a full
    run's cache."""
    name = clip.stem if max_frames is None else f"{clip.stem}__first{max_frames}"
    return resolve(cfg["paths"]["cache"]) / name


def _batched(it, n):
    batch = []
    for x in it:
        batch.append(x)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def _fresh(out: Path, n_frames: int, params: dict, upstream: Path | None = None) -> bool:
    """Cached file exists, was made with the same params and frame count, and is newer than its
    input."""
    meta = cache.load_meta(out) if out.exists() else {}
    if meta.get("n_frames") != n_frames or meta.get("params") != params:
        return False
    return upstream is None or out.stat().st_mtime >= upstream.stat().st_mtime


def detection_params(cfg: dict) -> dict:
    keys = ("imgsz", "conf", "nms_iou")
    return {"backend": cfg["detector"]["backend"], "weights": cfg["models"]["player"]["weights"],
            **{k: cfg["inference"][k] for k in keys}}


def run_detection(cfg: dict, clip: Path, device: str, max_frames: int | None = None,
                  force: bool = False) -> Path:
    from fv.detect import build_detector

    out = clip_dir(cfg, clip, max_frames) / "detections.npz"
    meta = probe(clip)
    total = min(meta.n_frames, max_frames or meta.n_frames)
    params = detection_params(cfg)
    if not force and _fresh(out, total, params):
        return out
    det = build_detector(cfg, device)
    frames, infer_s = [], 0.0
    part = out.with_name("detections_part.npz")
    pm = cache.load_meta(part) if part.exists() and not force else {}
    if pm.get("params") == params and pm.get("total") == total:
        frames, infer_s = cache.load_frames(part), pm["infer_seconds"]
    done = len(frames)
    for k, batch in enumerate(tqdm(_batched(read_frames(clip, max_frames), det.batch),
                                   total=-(-total // det.batch), desc="detect", unit="batch")):
        if (k + 1) * det.batch <= done:
            continue
        if k % 50 == 0 and len(frames) > done:
            cache.save_frames(part, frames, {"params": params, "total": total,
                                             "infer_seconds": infer_s})
        t0 = time.perf_counter()
        frames.extend(det(batch))
        infer_s += time.perf_counter() - t0
    cache.save_frames(out, frames, {
        "stage": "detection", "params": params, "model": det.name, "backend": cfg["detector"]["backend"],
        "device": device, "imgsz": cfg["inference"]["imgsz"], "n_frames": len(frames),
        "infer_seconds": round(infer_s, 2), "infer_fps": round(len(frames) / infer_s, 2),
    })
    part.unlink(missing_ok=True)
    part.with_suffix(".json").unlink(missing_ok=True)
    return out


def run_tracking(cfg: dict, clip: Path, max_frames: int | None = None, force: bool = False) -> Path:
    from fv.track import CutDetector, PeopleTracker

    out = clip_dir(cfg, clip, max_frames) / "tracks.npz"
    det_path = clip_dir(cfg, clip, max_frames) / "detections.npz"
    dets = cache.load_frames(det_path)
    params = {**cfg["tracker"], "ids": "unique across shots"}
    if not force and _fresh(out, len(dets), params, det_path):
        return out
    meta = probe(clip)
    tracker = PeopleTracker(meta.fps, cfg["models"]["player"]["classes"]["ball"], cfg["tracker"])
    is_cut = CutDetector(cfg["tracker"]["cut_min_corr"], cfg["tracker"]["cut_min_jump"])
    tracked, cuts, t0 = [], [], time.perf_counter()
    for i, (frame, d) in enumerate(zip(read_frames(clip, max_frames), dets, strict=False)):
        if is_cut(frame):
            tracker.reset()
            cuts.append(i)
        tracked.append(tracker.update(d, frame))
    secs = time.perf_counter() - t0
    ids = {int(t) for d in tracked for t in d.tracker_id if t >= 0}
    cache.save_frames(out, tracked, {
        "stage": "tracking", "params": params, "n_frames": len(tracked),
        "cuts": cuts, "unique_track_ids": len(ids), "track_seconds": round(secs, 2),
    })
    return out


def run_ball(cfg: dict, clip: Path, device: str, max_frames: int | None = None,
             force: bool = False) -> Path:
    """Sliced ball detection (cached as ball_raw.npz), then cleaning (ball.npz, cheap)."""
    import json

    import numpy as np

    from fv import ball as fb

    d = clip_dir(cfg, clip, max_frames)
    det_path, raw_path, out = d / "detections.npz", d / "ball_raw.npz", d / "ball.npz"
    dets = cache.load_frames(det_path)
    n = len(dets)
    bcfg = cfg["ball"]
    raw_params = {k: bcfg[k] for k in ("conf", "slice_wh", "overlap_wh", "nms_iou")}
    raw_params["weights"] = cfg["models"]["ball"]["weights"]
    raw_params["only"] = "wide frames"
    if force or not _fresh(raw_path, n, raw_params):
        det = fb.SlicedBallDetector(str(resolve(cfg["models"]["ball"]["weights"])), device, bcfg)
        part = d / "ball_part.npz"
        sl_xy, sl_conf, done, secs = np.full((n, 2), np.nan), np.zeros(n), 0, 0.0
        key = json.dumps([raw_params, n], sort_keys=True)
        if part.exists() and not force:
            z = np.load(part)
            if str(z["key"]) == key:
                sl_xy, sl_conf, done, secs = z["xy"], z["conf"], int(z["done"]), float(z["secs"])
        look = many_small_people(cfg, dets, probe(clip).height)
        for i, frame in enumerate(tqdm(read_frames(clip, n), total=n, desc="ball", unit="f")):
            if i < done:
                continue
            if look[i]:
                t0 = time.perf_counter()
                sl_xy[i], sl_conf[i] = fb.best_ball([det(frame)])
                secs += time.perf_counter() - t0
            if (i + 1) % 100 == 0:
                np.savez(part, xy=sl_xy, conf=sl_conf, done=i + 1, secs=secs, key=key)
        np.savez_compressed(raw_path, xy=sl_xy, conf=sl_conf)
        part.unlink(missing_ok=True)
        raw_path.with_suffix(".json").write_text(json.dumps({
            "stage": "ball_raw", "params": raw_params, "n_frames": n, "device": device,
            "infer_fps": round(n / max(secs, 1e-9), 2)}, indent=2))
    raw = np.load(raw_path)
    ball_id = cfg["models"]["player"]["classes"]["ball"]
    pm = [x[x.class_id == ball_id] for x in dets]
    pm_xy = np.array([fb.best_ball([b])[0] for b in pm])
    xy, conf = raw["xy"].copy(), raw["conf"].copy()
    if bcfg["use_player_model_ball"]:
        pm_conf = np.array([fb.best_ball([b])[1] for b in pm])
        take = np.isnan(xy[:, 0]) | (pm_conf > conf)
        xy[take], conf[take] = pm_xy[take], pm_conf[take]
    tracks_meta = cache.load_meta(d / "tracks.npz")
    track, stats = fb.clean(xy, conf, bcfg, probe(clip).height, tracks_meta.get("cuts", []))
    stats = {"player_model_only": float((~np.isnan(pm_xy[:, 0])).mean()),
             "ball_model_sliced_only": float((~np.isnan(raw["xy"][:, 0])).mean()), **stats}
    np.savez_compressed(out, xy=track.xy, conf=track.conf, status=track.status)
    out.with_suffix(".json").write_text(json.dumps({
        "stage": "ball", "n_frames": n, "coverage": {k: round(v, 3) if isinstance(v, float)
                                                     else v for k, v in stats.items()},
        "ball_model_fps": cache.load_meta(raw_path).get("infer_fps")}, indent=2))
    return out


def clip_source(clip: Path) -> tuple[Path, float] | None:
    """(source video, start seconds) recorded by scripts/make_test_clip.py, if any."""
    import json

    side = clip.with_suffix(".source.json")
    if not side.exists():
        return None
    j = json.loads(side.read_text())
    return Path(j["source"]), float(j["start"])


def _source_frames(clip: Path, fps: float, first: int, n: int, height: int | None):
    """Frames first..first+n of the clip, read from its full-resolution source when known and
    `height` asks for more than the clip has; otherwise from the clip, resized."""
    import cv2

    src = clip_source(clip)
    cap_h = probe(clip).height
    if height and height > cap_h and src is not None:
        path, start = src
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(start * fps) + first)
    else:
        cap = cv2.VideoCapture(str(clip))
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    try:
        for _ in range(n):
            ok, f = cap.read()
            if not ok:
                return
            if height and f.shape[0] != height:
                f = cv2.resize(f, (round(f.shape[1] * height / f.shape[0]), height),
                               interpolation=cv2.INTER_AREA if f.shape[0] > height
                               else cv2.INTER_CUBIC)
            yield f
    finally:
        cap.release()


def render(cfg: dict, clip: Path, stage: str, out_path: Path, layers: set[str],
           max_frames: int | None = None, fmt: str = "clip", window: tuple[int, int] | None = None
           ) -> float:
    """Draw the cached `stage` (detections|tracks) with the requested layers: markers, pitch_lines,
    offside, ball, hud, moments, radar; `teams` switches to team colours, `ids` adds tracker IDs.

    fmt: "clip" (clip resolution), "1080p" (16:9 at 1080p, frames from the full-resolution source
    when the clip records one), "dashboard" (16:9 analysis screen: video plus running panels),
    "vertical" (the 9:16 analysis screen with a ball-following square crop). window: (first, last) frame, end exclusive."""
    import numpy as np

    from fv.overlay import style
    from fv.overlay.ball_trail import BallTrailLayer
    from fv.overlay.boxes import BoxesLayer

    d = clip_dir(cfg, clip, max_frames)
    frames = cache.load_frames(d / f"{stage}.npz")
    meta = probe(clip)
    screen = fmt in ("dashboard", "vertical")
    if screen:
        layers = layers - {"moments"}  # the event feed shows them
    out_h = meta.height if fmt == "clip" else 1080
    s = out_h / meta.height
    style.set_ui_scale(out_h / 720)
    W, H_ = round(meta.width * s), out_h
    sframes = []
    for f in frames:
        g = f[np.arange(len(f))]
        g.xyxy = f.xyxy * s
        sframes.append(g)
    S = np.diag([s, s, 1.0])
    teams = _load_teams(d) if "teams" in layers else None
    boxes = BoxesLayer(cfg, draw_ball="ball" not in layers, teams=teams, ids="ids" in layers,
                       markers="markers" in layers)
    per_frame = []  # layers called as layer(img, i), in drawing order
    if layers & {"pitch_lines", "radar", "offside"}:
        from fv.pitch import pitch_config

        hom = np.load(d / "homography.npz")
        Hs = np.einsum("ij,njk->nik", S, hom["H"])
        pc = pitch_config(cfg)
    off = np.load(d / "offside.npz") if "offside" in layers else None
    if "pitch_lines" in layers:
        from fv.overlay.pitch_lines import PitchLinesLayer

        per_frame.append(("under", PitchLinesLayer(cfg, pc, Hs)))
    if off is not None:
        from fv.overlay.offside import OffsideLayer

        per_frame.append(("under", OffsideLayer(cfg, Hs, sframes, off)))
    if "ball" in layers:
        ball = dict(np.load(d / "ball.npz"))
        ball["xy"] = ball["xy"] * s
        per_frame.append(("over", BallTrailLayer(cfg, ball)))
    hud = None
    if "hud" in layers:
        from fv.overlay.stats import HudLayer

        met = np.load(d / "metrics.npz")
        hud = HudLayer(cfg, sframes, met["speed_kmh"], met["possession_player"],
                       met["possession_team"], met["pitch_xy_smooth"], _load_teams(d) or {},
                       show_card=not screen)
        per_frame.append(("over", hud))
    if "moments" in layers:
        import json

        from fv.overlay.callouts import CalloutLayer

        shown = json.loads((d / "moments.json").read_text())["shown"]
        per_frame.append(("over", CalloutLayer(cfg, sframes, shown, meta.fps)))
    radar = None
    if "radar" in layers:
        from fv.overlay.radar import RadarLayer

        counts = np.cumsum([0] + [len(f) for f in frames])
        person_xy = [hom["person_xy"][counts[i]:counts[i + 1]] for i in range(len(frames))]
        groups = [boxes.groups(f[f.class_id != boxes.ball_id]) for f in frames]
        person_xy = [xy[f.class_id != boxes.ball_id] for xy, f in zip(person_xy, frames,
                                                                       strict=True)]
        line = np.where(off["confident"], off["line_x"], np.nan) if off is not None else None
        live = np.load(d / "live.npz") if (d / "live.npz").exists() else None
        radar = RadarLayer(cfg, pc, person_xy, groups, hom["ball_xy"], (W, H_), line,
                           width=840 if screen else None,
                           control=live["control"] if live is not None else None)
        if not screen:
            per_frame.append(("over", radar))  # last, so nothing is drawn on top of the inset
    wide = np.load(d / "metrics.npz")["wide"] if (d / "metrics.npz").exists() else None
    first, last = window or (0, len(frames))
    n = last - first
    crop_x = dash = None
    ow, oh = W, H_
    if screen:
        import json

        from fv.overlay.dashboard import Dashboard

        lj, lv = json.loads((d / "live.json").read_text()), np.load(d / "live.npz")
        dash = Dashboard(cfg, fmt, {k: lv[k] for k in lj["final"]}, lj["feed"],
                         np.load(d / "metrics.npz")["possession_team"], wide, meta.fps,
                         lj["clock_start_s"], lv["space_share"],
                         {k: lv[f"shape_{k}"] for k in ("width_m", "line_m", "speed_kmh")})
        ow, oh = dash.rect["size"]
    if fmt == "vertical":
        from fv.export import follow_x

        vc = cfg["export"]["vertical"]
        _, _, vw, vh = dash.rect["video"]
        ball_xy = np.load(d / "ball.npz")["xy"][:, 0] * s
        people_x = [np.median((f.xyxy[:, 0] + f.xyxy[:, 2]) / 2) if len(f) else np.nan
                    for f in sframes]
        crop_x = follow_x(ball_xy, np.array(people_x), W, round(H_ * vw / vh), meta.fps,
                          vc["follow_seconds"], vc["max_pan_px_s"] * s)
    t0 = time.perf_counter()
    with H264Writer(out_path, ow, oh, meta.fps) as w:
        held = None  # last radar, shown dimmed while the camera is on a close-up
        for k, frame in enumerate(_source_frames(clip, meta.fps, first, n, out_h)):
            i = first + k
            img = frame.copy()
            if wide is None or wide[i]:  # close-ups and replays keep the plain broadcast picture
                for where, layer in per_frame:
                    if where == "under":
                        img = layer(img, i)
                img = boxes(img, sframes[i])
                for where, layer in per_frame:
                    if where == "over":
                        img = layer(img, i)
                if dash and radar:
                    held = radar.image(i)
            if dash:
                img = dash.compose(img, i, held if held is not None else
                                   (radar.blank() if radar else None),
                                   int(crop_x[i]) if crop_x is not None else None)
            w.write(img)
    return n / (time.perf_counter() - t0)


def _load_teams(d: Path) -> dict[int, int] | None:
    """tracker_id -> team (0/1), or None if team classification hasn't run."""
    import json

    p = d / "teams.json"
    if not p.exists():
        return None
    teams = {int(k): v for k, v in json.loads(p.read_text())["track_team"].items()}
    sides = d / "sides.json"
    if sides.exists() and sides.stat().st_mtime >= p.stat().st_mtime:
        teams |= {int(k): v for k, v in json.loads(sides.read_text())["goalkeepers"].items()}
    return teams


def _write_sides(d: Path, tid, xy, use, length: float) -> None:
    """sides.json: which team defends the x = 0 goal, and goalkeepers' teams from their end."""
    import json

    import numpy as np

    from fv import offside as fo

    tj = json.loads((d / "teams.json").read_text())
    teams = {int(k): v for k, v in tj["track_team"].items()}
    gks = {int(k): v for k, v in tj["goalkeepers"].items()}
    ok = use & np.isfinite(xy).all(axis=1)
    x_of = {t: xy[ok & (tid == t), 0] for t in teams}
    gk_x = {k: [float(x) for g, t in gks.items() if t == k for x in x_of[g]] for k in (0, 1)}
    team_x = {k: [float(x) for p, t in teams.items() if t == k and p not in gks for x in x_of[p]]
              for k in (0, 1)}
    low = fo.defending_low(gk_x, team_x, length / 2)
    (d / "sides.json").write_text(json.dumps({
        "defends_low": {str(k): v for k, v in low.items()},
        "goalkeepers": {str(g): t for g, t in fo.keepers_by_end(
            {g: x_of[g] for g in gks}, low, length / 2).items()}}, indent=2))


def _load_low(d: Path) -> dict[int, bool]:
    import json

    return {int(k): v for k, v in json.loads((d / "sides.json").read_text())["defends_low"].items()}


def run_teams(cfg: dict, clip: Path, device: str, max_frames: int | None = None,
              force: bool = False) -> Path:
    """SigLIP -> UMAP -> KMeans team per track, majority-voted; goalkeepers by proximity."""
    import json
    import os
    from collections import defaultdict

    import numpy as np

    from fv import teams as ft

    d = clip_dir(cfg, clip, max_frames)
    track_path, out = d / "tracks.npz", d / "teams.json"
    tracks = cache.load_frames(track_path)
    tcfg = cfg["teams"]
    params = {**tcfg, "model": cfg["models"]["siglip"], "seed": cfg["seed"]}
    if not force and _fresh(out, len(tracks), params, track_path):
        return out
    cls = cfg["models"]["player"]["classes"]
    samples, track_class = ft.sample_tracks(
        tracks, {cls["player"], cls["goalkeeper"]}, tcfg["crops_per_track"])
    player_tracks = {t for t, c in track_class.items() if c == cls["player"]}
    gk_tracks = {t for t, c in track_class.items() if c == cls["goalkeeper"]}
    want = defaultdict(list)
    for t in player_tracks | gk_tracks:
        for s in samples[t]:
            want[s.frame].append(s)
    crops, crop_tids = [], []
    for f, frame in enumerate(read_frames(clip, len(tracks))):
        for s in want.get(f, []):
            c = ft.torso_crop(frame, s.xyxy, tcfg)
            if c is not None:
                crops.append(c)
                crop_tids.append(s.track_id)
    os.environ.setdefault("HF_HOME", str(resolve(cfg["paths"]["hf_home"])))
    t0 = time.perf_counter()
    emb = ft.SiglipEmbedder(cfg["models"]["siglip"], device, cfg["inference"]["siglip_batch"])(crops)
    embed_s = time.perf_counter() - t0
    # goalkeepers wear a third kit, so only outfield crops decide the two clusters
    field = np.array([t in player_tracks for t in crop_tids])
    labels = np.full(len(crops), -1)
    labels[field] = ft.cluster(emb[field], tcfg, cfg["seed"])
    f_tids = [t for t, ok in zip(crop_tids, field, strict=True) if ok]
    f_crops = [c for c, ok in zip(crops, field, strict=True) if ok]
    team, agree = ft.vote(f_tids, labels[field])
    team, kit_bgr = ft.order_by_brightness(team, f_crops, f_tids)
    colours = defaultdict(list)
    for c, t in zip(crops, crop_tids, strict=True):
        colours[t].append(ft.kit_colour(c))
    kit = {t: np.median(v, axis=0) for t, v in colours.items()}
    team, gk_tracks, neither = ft.check_kits(team, kit, gk_tracks, tcfg["kit_max_team"],
                                             tcfg["kit_min_other"])
    gk_team = ft.assign_goalkeepers(tracks, team, gk_tracks)
    np.savez_compressed(out.with_suffix(".npz"), emb=emb, labels=labels,
                        track_id=np.array(crop_tids))
    meta = {
        "stage": "teams", "params": params, "n_frames": len(tracks),
        "n_crops": len(crops), "embed_seconds": round(embed_s, 2),
        "crops_per_second": round(len(crops) / embed_s, 1),
        "kit_bgr_median": kit_bgr,
        "track_team": {**{str(t): v for t, v in team.items()},
                       **{str(t): v for t, v in gk_team.items()}},
        "neither_team": sorted(neither),
        "goalkeepers": {str(t): v for t, v in gk_team.items()},
        "track_agreement": {str(t): round(a, 2) for t, a in agree.items()},
        "mean_agreement": round(float(np.mean(list(agree.values()))), 3) if agree else None,
    }
    out.write_text(json.dumps(meta, indent=2))
    return out



def run_pitch(cfg: dict, clip: Path, device: str, max_frames: int | None = None,
              force: bool = False) -> Path:
    """Pitch keypoints (cached) -> RANSAC homography per frame -> temporal smoothing; plus pitch
    positions (metres) of every tracked person and the ball."""
    import json

    import numpy as np
    import supervision as sv

    from fv import pitch as fp

    d = clip_dir(cfg, clip, max_frames)
    kp_path, out = d / "keypoints.npz", d / "homography.npz"
    track_path = d / "tracks.npz"
    tracks = cache.load_frames(track_path)
    n = len(tracks)
    pcfg = cfg["pitch"]
    kp_params = {"weights": cfg["models"]["pitch"]["weights"], "imgsz": pcfg["imgsz"]}
    if force or not _fresh(kp_path, n, kp_params):
        det = fp.KeypointDetector(str(resolve(cfg["models"]["pitch"]["weights"])), device,
                                  pcfg["imgsz"])
        xys, confs, t0 = [], [], time.perf_counter()
        for batch in tqdm(_batched(read_frames(clip, n), 4), total=-(-n // 4), desc="pitch"):
            xy, c = det(batch)
            xys.append(xy)
            confs.append(c)
        secs = time.perf_counter() - t0
        np.savez_compressed(kp_path, xy=np.concatenate(xys), conf=np.concatenate(confs))
        kp_path.with_suffix(".json").write_text(json.dumps({
            "stage": "keypoints", "params": kp_params, "n_frames": n, "device": device,
            "infer_fps": round(n / secs, 2)}, indent=2))
    kp = dict(np.load(kp_path))
    kp["conf"][:, [k - 1 for k in pcfg["ignore_keypoints"]]] = 0.0
    pc = fp.pitch_config(cfg)
    verts = fp.vertices_m(pc)
    vmeta = probe(clip)
    wh = (vmeta.width, vmeta.height)
    fits = [fp.fit_homography(kp["xy"][i], kp["conf"][i], verts, pcfg["kp_min_conf"],
                              pcfg["min_points"], pcfg["ransac_px_720"] * wh[1] / 720, wh) for i in range(n)]
    cuts = cache.load_meta(track_path).get("cuts", [])
    smoothed = fp.smooth_homographies([f.H for f in fits], verts, pcfg["smooth_window"], wh, cuts)
    H = np.full((n, 3, 3), np.nan)
    rejected = 0
    for i, h in enumerate(smoothed):
        if h is None:
            continue
        m = fp.usable_keypoints(kp["xy"][i], kp["conf"][i], pcfg["kp_min_conf"], wh)
        off = (np.median(np.linalg.norm(fp.to_image(h, verts[m]) - kp["xy"][i][m], axis=1))
               if m.any() else 0.0)
        if off <= pcfg["max_error_px_720"] * wh[1] / 720:
            H[i] = h
        else:  # the mapped pitch doesn't land on the lines in the picture: no map for this frame
            smoothed[i] = None
            rejected += 1
    # pitch positions of people (bottom-centre of the box) and the ball
    ball = np.load(d / "ball.npz") if (d / "ball.npz").exists() else None
    person_xy, ball_xy = [], np.full((n, 2), np.nan)
    for i, det in enumerate(tracks):
        feet = det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        person_xy.append(fp.to_pitch(H[i], feet) if smoothed[i] is not None
                         else np.full((len(det), 2), np.nan))
        if ball is not None and smoothed[i] is not None and not np.isnan(ball["xy"][i, 0]):
            ball_xy[i] = fp.to_pitch(H[i], ball["xy"][i][None])[0]
    # reprojection error of the smoothed H against the detected keypoints (quality check)
    errs, raw_errs = [], []
    for i in range(n):
        if fits[i].H is not None:
            m = fp.usable_keypoints(kp["xy"][i], kp["conf"][i], pcfg["kp_min_conf"], wh)
            raw_errs.append(float(np.median(np.linalg.norm(
                fp.to_image(fits[i].H, verts[m]) - kp["xy"][i][m], axis=1))))
        if smoothed[i] is None:
            continue
        m = fp.usable_keypoints(kp["xy"][i], kp["conf"][i], pcfg["kp_min_conf"], wh)
        if m.sum():
            proj = fp.to_image(H[i], verts[m])
            errs.append(float(np.median(np.linalg.norm(proj - kp["xy"][i][m], axis=1))))
    raw_ok = np.array([f.H is not None for f in fits])
    np.savez_compressed(out, H=H, raw_ok=raw_ok,
                        person_xy=np.concatenate(person_xy) if person_xy else np.zeros((0, 2)),
                        ball_xy=ball_xy)
    stats = {
        "stage": "homography", "params": dict(pcfg), "n_frames": n, "rejected_frames": rejected,
        "frames_with_raw_fit": round(float(raw_ok.mean()), 3),
        "frames_with_homography": round(float(np.mean([h is not None for h in smoothed])), 3),
        "mean_keypoints_used": round(float(np.mean([f.n_points for f in fits])), 1),
        "mean_ransac_inliers": round(float(np.mean([f.n_inliers for f in fits])), 1),
        "raw_reproj_px": round(float(np.nanmean([f.reproj_px for f in fits])), 2),
        "raw_median_reproj_px": round(float(np.mean(raw_errs)), 2) if raw_errs else None,
        "smoothed_median_reproj_px": round(float(np.mean(errs)), 2) if errs else None,
        "keypoint_fps": cache.load_meta(kp_path).get("infer_fps"),
    }
    out.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    return out


def analysable_frames(cfg: dict, clip: Path, d: Path):
    """Per frame: is it in a wide shot that the analysis can use (see `shots` in the config)?"""
    import json

    import numpy as np

    from fv.export import wide_shots

    tracks = cache.load_frames(d / "tracks.npz")
    H = np.load(d / "homography.npz")["H"]
    cuts = json.loads((d / "tracks.json").read_text()).get("cuts", [])
    meta, sc = probe(clip), cfg["shots"]
    looks = many_small_people(cfg, tracks, meta.height) & ~np.isnan(H).any(axis=(1, 2))
    return wide_shots(cuts, looks, round(sc["window_s"] * meta.fps), sc["min_frac"])


def many_small_people(cfg: dict, frames: list, frame_h: int):
    """Per frame: are there enough people in view, all small (wide camera)?"""
    import numpy as np

    sc, ball_id = cfg["shots"], cfg["models"]["player"]["classes"]["ball"]
    out = np.zeros(len(frames), bool)
    for i, f in enumerate(frames):
        h = (f.xyxy[:, 3] - f.xyxy[:, 1])[f.class_id != ball_id]
        out[i] = (len(h) >= sc["min_people"]
                  and np.median(h) / frame_h < sc["max_player_height_frac"])
    return out


def run_metrics(cfg: dict, clip: Path, max_frames: int | None = None) -> Path:
    """Speeds, distances and possession from cached tracks, homography and teams (seconds)."""
    import json

    import numpy as np

    from fv import metrics as fm

    d = clip_dir(cfg, clip, max_frames)
    tracks = cache.load_frames(d / "tracks.npz")
    hom = np.load(d / "homography.npz")
    teams = _load_teams(d) or {}
    fps = probe(clip).fps
    mc, pcfg = cfg["metrics"], cfg["possession"]
    cls = cfg["models"]["player"]["classes"]
    counts = np.cumsum([0] + [len(f) for f in tracks])
    frame_idx = np.repeat(np.arange(len(tracks)), np.diff(counts))
    tid = np.concatenate([f.tracker_id for f in tracks])
    cid = np.concatenate([f.class_id for f in tracks])
    xy = hom["person_xy"]
    wide = analysable_frames(cfg, clip, d)
    is_player = np.isin(cid, [cls["player"], cls["goalkeeper"]]) & wide[frame_idx]
    if teams:
        _write_sides(d, tid, xy, is_player, cfg["pitch"]["length_cm"] / 100)
        teams = _load_teams(d)
    window = round(mc["smooth_seconds"] * fps) | 1
    paths = fm.group_tracks(frame_idx, tid, xy, is_player)
    motions = {t: fm.motion(p, fps, window, mc["smooth_poly"], mc["max_speed_kmh"])
               for t, p in paths.items()}
    # per-detection speed and smoothed pitch position, aligned with the tracks rows
    speed = np.full(len(tid), np.nan)
    sm_xy = np.full((len(tid), 2), np.nan)
    row_of = {(int(f), int(t)): r for r, (f, t) in enumerate(zip(frame_idx, tid, strict=True))}
    for t, m in motions.items():
        for k, f in enumerate(m.frames):
            r = row_of[(int(f), t)]
            speed[r], sm_xy[r] = m.speed_kmh[k], m.xy[k]
    people = []
    for i in range(len(tracks)):
        rows = np.arange(counts[i], counts[i + 1])
        rows = rows[is_player[rows] & np.isin(tid[rows], list(teams))]
        people.append((tid[rows], np.array([teams[int(t)] for t in tid[rows]]), sm_xy[rows]))
    ball_xy = np.where(wide[:, None], hom["ball_xy"], np.nan)
    pos = fm.possession(ball_xy, people, pcfg["radius_m"], pcfg["confirm_frames"])
    pos = fm.drop_touches(pos, round(pcfg["min_spell_s"] * fps))
    pos.player[~wide], pos.team[~wide] = -1, -1
    pos = fm.split_unseen(pos, wide)
    carrier = fm.last_carrier(pos, wide)
    pos.player = fm.close_gaps(pos.player, carrier)
    share = fm.possession_share(pos.team)
    np.savez_compressed(d / "metrics.npz", wide=wide, speed_kmh=speed, pitch_xy_smooth=sm_xy,
                        carrier=carrier, possession_player=pos.player, possession_team=pos.team)
    min_frames = mc["min_track_seconds"] * fps
    long_tracks = {t: m for t, m in motions.items() if len(m.frames) >= min_frames}
    all_speeds = np.concatenate([m.speed_kmh for m in long_tracks.values()]) if long_tracks \
        else np.zeros(0)
    all_speeds = all_speeds[np.isfinite(all_speeds)]
    summary = {
        "stage": "metrics", "n_frames": len(tracks), "fps": fps,
        "possession_share": {cfg["overlay"]["team_names"][k]: round(v, 3)
                             for k, v in share.items()},
        "possession_changes": pos.events,
        "frames_with_player_in_possession": round(float((pos.player >= 0).mean()), 3),
        "wide_shot_frames": round(float(wide.mean()), 3),
        "players_reported": len(long_tracks),
        "speed_kmh": {"median": round(float(np.median(all_speeds)), 1) if len(all_speeds) else None,
                      "p95": round(float(np.percentile(all_speeds, 95)), 1)
                      if len(all_speeds) else None},
        "invalid_speed_frames": int(sum(m.invalid_frames for m in motions.values())),
        "total_speed_frames": int(sum(len(m.frames) for m in motions.values())),
        "tracks": {str(t): {"team": teams.get(t), "seconds": round(len(m.frames) / fps, 1),
                            "distance_m": round(m.distance_m, 1),
                            "max_speed_kmh": round(m.max_speed_kmh, 1)}
                   for t, m in sorted(long_tracks.items())},
    }
    (d / "metrics.json").write_text(json.dumps(summary, indent=2))
    _write_moments(cfg, d, fps, motions, teams, pos, ball_xy)
    return d / "metrics.npz"


def _write_moments(cfg, d, fps, motions, teams, pos, ball_xy) -> None:
    import json
    from dataclasses import asdict

    from fv import moments as fmo

    mc = cfg["moments"]
    found = fmo.won_ball(pos.events) + fmo.long_passes(pos.events, pos.player, ball_xy,
                                                        mc["long_pass_m"])
    for t, m in motions.items():
        if t in teams:
            found += fmo.sprints(m.frames, m.speed_kmh, t, teams[t], mc["sprint_kmh"],
                                 round(mc["sprint_seconds"] * fps))
    kept = fmo.schedule(found, round(mc["show_seconds"] * fps), round(mc["cooldown_seconds"] * fps))
    (d / "moments.json").write_text(json.dumps({
        "found": {k: sum(m.kind == k for m in found) for k in fmo.PRIORITY},
        "shown": [asdict(m) for m in kept]}, indent=2))


def run_offside(cfg: dict, clip: Path, max_frames: int | None = None) -> Path:
    """Offside line per frame from the defending team's visible players (see fv.offside)."""
    import json

    import numpy as np

    from fv import offside as fo

    d = clip_dir(cfg, clip, max_frames)
    tracks = cache.load_frames(d / "tracks.npz")
    hom = np.load(d / "homography.npz")
    met = np.load(d / "metrics.npz")
    teams = _load_teams(d) or {}
    gks = {int(k) for k in json.loads((d / "teams.json").read_text())["goalkeepers"]}
    oc, pc = cfg["offside"], cfg["pitch"]
    length, width = pc["length_cm"] / 100, pc["width_cm"] / 100
    meta = probe(clip)
    counts = np.cumsum([0] + [len(f) for f in tracks])
    tid = np.concatenate([f.tracker_id for f in tracks])
    xy = met["pitch_xy_smooth"]
    known = np.isfinite(xy).all(axis=1) & np.isin(tid, list(teams))
    team_of = np.array([teams.get(int(t), -1) for t in tid])
    is_gk = np.isin(tid, list(gks))
    low = _load_low(d)
    n = len(tracks)
    line = np.full(n, np.nan)
    defending = np.full(n, -1)
    flagged = np.zeros(len(tid), bool)
    for i in range(n):
        att = int(met["possession_team"][i])
        if att < 0 or not low:
            continue
        dfd = 1 - att
        rows = np.arange(counts[i], counts[i + 1])
        rows = rows[known[rows]]
        dr, ar = rows[team_of[rows] == dfd], rows[team_of[rows] == att]
        lx, fl = fo.frame_offside(xy[dr, 0], is_gk[dr], xy[ar, 0], hom["ball_xy"][i, 0],
                                  low[dfd], length)
        line[i], defending[i] = lx, dfd
        flagged[ar] = fl
    line_s = fo.smooth_line(line, oc["smooth_window"])
    confident = np.zeros(n, bool)
    wide = met["wide"]
    for i in range(n):
        if wide[i] and np.isfinite(line_s[i]) and not np.isnan(hom["H"][i]).any():
            depth = fo.visible_depth(hom["H"][i], (meta.width, meta.height), length, width,
                                     low[defending[i]])
            dl = low[defending[i]]
            behind = (line_s[i] - depth) if dl else (depth - line_s[i])
            # depth measured from the defending goal line (0 = camera sees the goal line)
            to_goal = depth if dl else length - depth
            ball_x = hom["ball_xy"][i, 0]
            ball_in_half = np.isfinite(ball_x) and ((ball_x < length / 2) if dl
                                                    else (ball_x > length / 2))
            confident[i] = (np.isfinite(behind) and behind >= oc["min_view_behind_m"]
                            and to_goal <= pc["penalty_box_length_cm"] / 100
                            and ball_in_half)
    # Offside is judged when a team-mate plays the ball, for the player who receives it. So the
    # line shows only around passes (from the pass to the reception plus `show_after_seconds`),
    # and only the receiver can be flagged, using positions at the moment of the pass.
    events = json.loads((d / "metrics.json").read_text())["possession_changes"]
    player = met["possession_player"]
    after = round(oc["show_after_seconds"] * meta.fps)
    show = np.zeros(n, bool)
    flagged = np.zeros(len(tid), bool)
    passes = 0
    for e in events:
        if e["from_team"] != e["to_team"] or e["from_player"] < 0:
            continue
        held = np.flatnonzero(player[:e["frame"]] == e["from_player"])
        if not len(held):
            continue
        p = int(held[-1])
        if not confident[p]:
            continue
        passes += 1
        end = min(n, e["frame"] + after)
        show[p:end] = True
        rows = np.arange(counts[p], counts[p + 1])
        hit = rows[(tid[rows] == e["to_player"]) & known[rows]]
        if len(hit) and fo.receiver_offside(xy[hit[0], 0], line_s[p], hom["ball_xy"][p, 0],
                                            low[defending[p]], length):
            for i in range(p, end):
                r = np.arange(counts[i], counts[i + 1])
                flagged[r[tid[r] == e["to_player"]]] = True
    confident &= show
    out = d / "offside.npz"
    np.savez_compressed(out, line_x=line_s, confident=confident, defending_team=defending,
                        flagged=flagged)
    names = cfg["overlay"]["team_names"]
    out.with_suffix(".json").write_text(json.dumps({
        "stage": "offside", "n_frames": n,
        "defends_low_goal": {names[k]: v for k, v in low.items()},
        "frames_with_line": round(float(np.isfinite(line_s).mean()), 3),
        "frames_line_drawn": round(float(confident.mean()), 3),
        "passes_judged": passes,
        "frames_with_flagged_attacker": int(sum(flagged[counts[i]:counts[i + 1]].any()
                                                for i in range(n))),
        "flagged_tracks": sorted({int(t) for t in tid[flagged]}),
    }, indent=2))
    return out


def match_clock(cfg: dict, clip: Path) -> float | None:
    """Match clock (seconds) at frame 0 of the clip, if the match config and clip source allow."""
    c0 = cfg.get("match", {}).get("clock_at_source_start_s")
    src = clip_source(clip)
    if c0 is None or src is None:
        return None
    return float(c0) + src[1]


def run_live(cfg: dict, clip: Path, max_frames: int | None = None) -> Path:
    """Running per-team stats and the event feed (fv.live), from cached metrics and offside."""
    import json

    import numpy as np

    from fv import live, space
    from fv import shape as fs

    d = clip_dir(cfg, clip, max_frames)
    tracks = cache.load_frames(d / "tracks.npz")
    met = np.load(d / "metrics.npz")
    hom = np.load(d / "homography.npz")
    mj = json.loads((d / "metrics.json").read_text())
    teams = _load_teams(d) or {}
    low = _load_low(d)
    fps = probe(clip).fps
    counts = np.cumsum([0] + [len(f) for f in tracks])
    row_frame = np.repeat(np.arange(len(tracks)), np.diff(counts))
    tid = np.concatenate([f.tracker_id for f in tracks])
    row_team = np.array([teams.get(int(t), -1) for t in tid])
    ball = np.where(met["wide"][:, None], hom["ball_xy"], np.nan)
    pc, mc = cfg["pitch"], cfg["moments"]
    st = live.compute(len(tracks), fps, met["possession_team"], mj["possession_changes"],
                      row_frame, row_team, met["speed_kmh"], ball, low,
                      (pc["length_cm"] / 100, pc["width_cm"] / 100),
                      (pc["penalty_box_length_cm"] / 100, pc["penalty_box_width_cm"] / 100),
                      mc["sprint_kmh"], round(mc["sprint_seconds"] * fps), tid)
    moments = json.loads((d / "moments.json").read_text())
    feed = st.feed + [{"frame": m["frame"], "team": m["team"], "kind": "long_pass",
                       "value": m["value"]} for m in moments["shown"] if m["kind"] == "long_pass"]
    if any(e["kind"] == "long_pass" for e in feed):  # one line per pass, not two
        long_at = [(e["frame"], e["team"]) for e in feed if e["kind"] == "long_pass"]
        feed = [e for e in feed if e["kind"] != "pass" or not any(
            t == e["team"] and 0 <= e["frame"] - f < 4 * fps for f, t in long_at)]
    feed.sort(key=lambda e: e["frame"])
    sc = cfg["space"]
    L, Wm = pc["length_cm"] / 100, pc["width_cm"] / 100
    cells, shape = space.grid(L, Wm, sc["grid_m"])
    xy = met["pitch_xy_smooth"]
    vel = space.velocities(row_frame, tid, xy, fps)
    meta = probe(clip)
    ctrl = np.full((len(tracks), *shape), space.UNSEEN, np.uint8)
    share = np.full(len(tracks), np.nan)
    for i in np.flatnonzero(met["wide"]):
        r = slice(counts[i], counts[i + 1])
        c = space.control(cells, xy[r], vel[r], row_team[r], sc["lookahead_s"], sc["softness_m"])
        c[~space.visible(cells, hom["H"][i], (meta.width, meta.height))] = np.nan
        ctrl[i] = space.pack(c).reshape(shape)
        if np.isfinite(c).any():
            share[i] = np.nanmean(c)
    dc = cfg["dashboard"]
    win = round(dc["steady_seconds"] * fps)
    gks = {int(k) for k in json.loads((d / "teams.json").read_text())["goalkeepers"]}
    seen_rows = [np.arange(counts[i], counts[i + 1]) if met["wide"][i] else np.arange(0)
                 for i in range(len(tracks))]
    shp = {k: fs.steady(v, win) for k, v in fs.team_shape(
        seen_rows, xy, met["speed_kmh"], row_team, np.isin(tid, list(gks)), low, L).items()}
    share_steady = fs.steady(share[:, None], win)[:, 0]
    feed += fs.space_leads(share_steady, dc["space_lead_margin"])
    feed += fs.line_moves(shp["line_m"], round(dc["line_move_seconds"] * fps), dc["line_move_m"],
                          L / 2)
    feed.sort(key=lambda e: e["frame"])
    np.savez_compressed(d / "live.npz", control=ctrl, space_share=share_steady,
                        **{f"shape_{k}": v for k, v in shp.items()}, **st.values)
    final = {k: [round(float(x), 3) for x in v[-1]] for k, v in st.values.items()}
    (d / "live.json").write_text(json.dumps({
        "clock_start_s": match_clock(cfg, clip), "fps": fps, "final": final, "feed": feed},
        indent=2))
    return d / "live.npz"
