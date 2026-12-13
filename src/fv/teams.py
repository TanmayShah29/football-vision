"""Team classification: SigLIP embeddings of player torso crops -> UMAP -> KMeans(k=2).

Per track: up to `crops_per_track` crops spread over the track's life are embedded and clustered;
the track's team is the majority vote of its crops. Goalkeepers join the team whose players are
closest on average; referees are left out.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
import supervision as sv


def torso_crop(frame: np.ndarray, xyxy: np.ndarray, cfg: dict) -> np.ndarray | None:
    """Shirt region: drops the head, legs and most of the grass around the player."""
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    if h < cfg["min_box_height"]:
        return None
    t, b = cfg["torso_top"], cfg["torso_bottom"]
    m = (1 - cfg["torso_width"]) / 2
    cx1, cx2 = int(x1 + m * w), int(x2 - m * w)
    cy1, cy2 = int(y1 + t * h), int(y1 + b * h)
    crop = frame[max(cy1, 0):cy2, max(cx1, 0):cx2]
    return crop if crop.size else None


def majority_class(classes: list[int]) -> int:
    return Counter(classes).most_common(1)[0][0]


@dataclass
class TrackSample:
    track_id: int
    frame: int
    xyxy: np.ndarray


def sample_tracks(tracks: list[sv.Detections], person_ids: set[int], k: int
                  ) -> tuple[dict[int, list[TrackSample]], dict[int, int]]:
    """Up to k samples per track, evenly spread over its frames; plus each track's majority class."""
    seen: dict[int, list[TrackSample]] = defaultdict(list)
    classes: dict[int, list[int]] = defaultdict(list)
    for f, d in enumerate(tracks):
        for xyxy, c, t in zip(d.xyxy, d.class_id, d.tracker_id, strict=True):
            if t >= 0 and c in person_ids:
                seen[int(t)].append(TrackSample(int(t), f, xyxy))
                classes[int(t)].append(int(c))
    picked = {}
    for t, s in seen.items():
        idx = np.unique(np.linspace(0, len(s) - 1, min(k, len(s))).round().astype(int))
        picked[t] = [s[i] for i in idx]
    return picked, {t: majority_class(c) for t, c in classes.items()}


class SiglipEmbedder:
    def __init__(self, model_id: str, device: str, batch: int, folder: str) -> None:
        import torch
        from transformers import AutoImageProcessor, SiglipVisionModel

        self.torch = torch
        self.device = device
        self.model = SiglipVisionModel.from_pretrained(model_id, cache_dir=folder).to(device).eval()
        self.proc = AutoImageProcessor.from_pretrained(model_id, cache_dir=folder)
        self.batch = batch

    def __call__(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(crops_bgr), self.batch):
                rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops_bgr[i:i + self.batch]]
                inputs = self.proc(images=rgb, return_tensors="pt").to(self.device)
                out.append(self.model(**inputs).pooler_output.float().cpu().numpy())
        return np.concatenate(out)


def cluster(emb: np.ndarray, cfg: dict, seed: int) -> np.ndarray:
    import umap
    from sklearn.cluster import KMeans

    reduced = umap.UMAP(n_components=cfg["umap_dims"], n_neighbors=min(15, len(emb) - 1),
                        random_state=seed).fit_transform(emb)
    return KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(reduced)


def vote(track_ids: list[int], labels: np.ndarray) -> tuple[dict[int, int], dict[int, float]]:
    """Majority team per track and the share of its crops that agree."""
    per: dict[int, list[int]] = defaultdict(list)
    for t, lab in zip(track_ids, labels, strict=True):
        per[t].append(int(lab))
    team, agree = {}, {}
    for t, labs in per.items():
        top, n = Counter(labs).most_common(1)[0]
        team[t], agree[t] = top, n / len(labs)
    return team, agree


def order_by_brightness(team: dict[int, int], crops: list[np.ndarray], track_ids: list[int]
                        ) -> tuple[dict[int, int], list[list[int]]]:
    """Relabel so team 0 is the lighter kit (stable colours across runs). Returns the median
    BGR kit colour of each team too."""
    by_team: dict[int, list[np.ndarray]] = defaultdict(list)
    for c, t in zip(crops, track_ids, strict=True):
        if t in team:
            by_team[team[t]].append(np.median(c.reshape(-1, 3), axis=0))
    kit = {k: np.median(v, axis=0) for k, v in by_team.items()}
    light = max(kit, key=lambda k: kit[k].mean()) if kit else 0
    remap = {light: 0, 1 - light: 1}
    return ({t: remap[v] for t, v in team.items()},
            [kit.get(k, np.zeros(3)).round().astype(int).tolist() for k in (light, 1 - light)])


def assign_goalkeepers(tracks: list[sv.Detections], team: dict[int, int], gk_ids: set[int]
                       ) -> dict[int, int]:
    """Each goalkeeper track joins the team whose players' centroid is closer, averaged over frames."""
    dist: dict[int, list[np.ndarray]] = defaultdict(list)
    for d in tracks:
        anchors = d.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        tids = d.tracker_id
        cents = []
        for k in (0, 1):
            m = np.array([int(t) in team and team[int(t)] == k for t in tids], dtype=bool)
            cents.append(anchors[m].mean(axis=0) if m.any() else None)
        if cents[0] is None or cents[1] is None:
            continue
        for a, t in zip(anchors, tids, strict=True):
            if int(t) in gk_ids:
                dist[int(t)].append(np.array([np.linalg.norm(a - cents[0]),
                                              np.linalg.norm(a - cents[1])]))
    return {t: int(np.argmin(np.mean(v, axis=0))) for t, v in dist.items()}


def kit_colour(crop_bgr: np.ndarray) -> np.ndarray:
    """Median shirt colour in CIELAB, lightness halved so shade matters less than hue."""
    lab = cv2.cvtColor(np.float32(crop_bgr) / 255, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.median(lab, axis=0) * [0.5, 1.0, 1.0]


def check_kits(team: dict[int, int], kit: dict[int, np.ndarray], gk_ids: set[int],
               max_team: float, min_other: float) -> tuple[dict[int, int], set[int], set[int]]:
    """Use shirt colour to correct the detector's roles. Returns (team per outfield track,
    goalkeeper tracks, tracks in neither kit).

    A "goalkeeper" whose shirt is within `max_team` of a team's colour is an outfield player of
    that team. A "player" further than `min_other` from both teams (usually a referee) is in
    neither."""
    ref = {}
    for k in (0, 1):
        own = [kit[t] for t, v in team.items() if v == k and t in kit]
        if not own:
            return dict(team), set(gk_ids), set()
        ref[k] = np.median(own, axis=0)
    out, gks, neither = dict(team), set(), set()
    for t in gk_ids | set(team):
        d = [float(np.linalg.norm(kit[t] - ref[k])) for k in (0, 1)] if t in kit else None
        if t in gk_ids:
            if d and min(d) <= max_team:
                out[t] = int(np.argmin(d))
            else:
                gks.add(t)
        elif d and min(d) > min_other:
            neither.add(t)
            del out[t]
    return out, gks, neither
