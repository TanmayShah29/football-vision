"""Player / goalkeeper / referee / ball detection."""

from __future__ import annotations

from typing import Any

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
    """Local Ultralytics weights (the roboflow/sports player model by default)."""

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


class RoboflowDetector:
    """Hosted Roboflow model via `inference-sdk` (needs ROBOFLOW_API_KEY). One request per frame."""

    def __init__(self, model_id: str, api_key: str, conf: float, nms_iou: float, ball_id: int,
                 api_url: str = "https://serverless.roboflow.com") -> None:
        try:
            from inference_sdk import InferenceHTTPClient
        except ImportError as e:  # optional dependency
            raise ImportError("pip install inference-sdk to use the roboflow backend") from e
        self.client = InferenceHTTPClient(api_url=api_url, api_key=api_key)
        self.name = model_id
        self.model_id, self.conf, self.nms_iou, self.ball_id, self.batch = (
            model_id, conf, nms_iou, ball_id, 1)

    def __call__(self, frames: list[np.ndarray]) -> list[sv.Detections]:
        out = []
        for f in frames:
            res: Any = self.client.infer(f, model_id=self.model_id)
            d = sv.Detections.from_inference(res)
            d = d[d.confidence >= self.conf]
            out.append(postprocess(d, self.ball_id, self.nms_iou))
        return out


def build_detector(cfg: dict, device: str):
    from fv.config import get_secret, resolve

    inf, m = cfg["inference"], cfg["models"]["player"]
    ball_id = m["classes"]["ball"]
    if cfg["detector"]["backend"] == "roboflow":
        if not m.get("roboflow_model_id"):
            raise RuntimeError("set models.player.roboflow_model_id (workspace/project/version)")
        key = get_secret("ROBOFLOW_API_KEY")
        if not key:
            raise RuntimeError("ROBOFLOW_API_KEY is not set in .env")
        return RoboflowDetector(m["roboflow_model_id"], key, inf["conf"], inf["nms_iou"], ball_id)
    return YoloDetector(str(resolve(m["weights"])), device, inf["imgsz"], inf["conf"],
                        inf["nms_iou"], ball_id, inf["detect_batch"])
