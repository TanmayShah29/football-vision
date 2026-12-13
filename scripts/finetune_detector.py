"""Fine-tune a small YOLO11 detector on the Roboflow Universe football-players dataset.

Meant for the Colab/Kaggle GPU notebook (slow on the M1). Removes the dependency on the
roboflow/sports weights and gives smaller, faster models for the Mac.

Usage (needs ROBOFLOW_API_KEY in .env or the environment, and `pip install roboflow`):
  python scripts/finetune_detector.py --dataset-version <N> --model yolo11s.pt --epochs 50
The version number is on the dataset's Universe page
(https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc).
Writes weights to weights/finetuned/<run>/best.pt; point models.player.weights at it.
"""

from __future__ import annotations

import argparse

from fv.config import get_secret, load_config, resolve
from fv.device import select_device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-version", type=int, required=True)
    ap.add_argument("--model", default="yolo11s.pt", help="yolo11n.pt | yolo11s.pt | yolo11m.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    from roboflow import Roboflow
    from ultralytics import YOLO

    cfg = load_config()
    key = get_secret("ROBOFLOW_API_KEY")
    if not key:
        raise SystemExit("ROBOFLOW_API_KEY is not set")
    ds_cfg = cfg["datasets"]
    project = Roboflow(api_key=key).workspace(ds_cfg["roboflow_workspace"]).project(ds_cfg["player"])
    dataset = project.version(args.dataset_version).download(
        "yolov8", location=str(resolve(cfg["paths"]["data"]) / "datasets" / ds_cfg["player"]))

    run = f"{args.model.removesuffix('.pt')}_{args.imgsz}_e{args.epochs}"
    YOLO(args.model).train(
        data=f"{dataset.location}/data.yaml", epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, device=select_device(cfg["device"]), mosaic=1.0, plots=True,
        project=str(resolve(cfg["paths"]["weights"]) / "finetuned"), name=run,
    )
    print(f"done: weights/finetuned/{run}/weights/best.pt")


if __name__ == "__main__":
    main()
