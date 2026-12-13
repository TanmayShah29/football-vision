"""Player / goalkeeper / referee / ball detection."""

from __future__ import annotations

import numpy as np
import supervision as sv


def split_ball(dets: sv.Detections, ball_id: int) -> tuple[sv.Detections, sv.Detections]:
    """Return (people, ball) detections."""
    is_ball = dets.class_id == ball_id
    return dets[~is_ball], dets[is_ball]


def postprocess(dets: sv.Detections, ball_id: int, nms_iou: float) -> sv.Detections:
    """Class-agnostic NMS over people (a box can't be both player and referee); ball kept as is."""
    people, ball = split_ball(dets, ball_id)
    people = people.with_nms(threshold=nms_iou, class_agnostic=True)
    return sv.Detections.merge([people, ball])


class YoloDetector:
    """Ultralytics YOLO weights (the roboflow/sports player model by default)."""

    def __init__(self, weights: str, device: str, imgsz: int, conf: float, nms_iou: float,
                 ball_id: int, batch: int = 1) -> None:
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.name = str(weights).rsplit("/", 1)[-1]
        self.kw = {"imgsz": imgsz, "conf": conf, "device": device, "verbose": False}
        self.nms_iou, self.ball_id, self.batch = nms_iou, ball_id, batch

    def __call__(self, frames: list[np.ndarray]) -> list[sv.Detections]:
        results = self.model.predict(frames, **self.kw)
        return [postprocess(sv.Detections.from_ultralytics(r), self.ball_id, self.nms_iou)
                for r in results]


def build_detector(cfg: dict, device: str) -> YoloDetector:
    from fv.config import resolve

    inf, m = cfg["inference"], cfg["models"]["player"]
    return YoloDetector(str(resolve(m["weights"])), device, inf["imgsz"], inf["conf"],
                        inf["nms_iou"], m["classes"]["ball"], inf["detect_batch"])
