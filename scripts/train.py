"""Train YOLOv8n on the construction-safety (gsnvb) dataset.

Config is deliberately CPU-feasible and recorded in docs/training_config.json.
Transfer learning from the COCO-pretrained yolov8n weights.
"""
import json
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

CONFIG = {
    "model": "yolov8n.pt (COCO pretrained, transfer learning)",
    "epochs": 40,
    "imgsz": 416,
    "batch": 32,
    "workers": 2,
    "device": "cpu",
    "optimizer": "auto (ultralytics default)",
    "seed": 42,
    "dataset": "construction safety gsnvb, 997 train / 90 val / 119 test images",
    "note": "imgsz 416 chosen after a CPU speed benchmark at 640 (~0.5-0.7 s/image on this shared-vCPU VM made 640 impractical); full train split used, no subsetting.",
}


def main() -> None:
    model = YOLO("yolov8n.pt")
    t0 = time.time()
    results = model.train(
        data=str(ROOT / "data" / "yolo" / "data.yaml"),
        epochs=CONFIG["epochs"],
        imgsz=CONFIG["imgsz"],
        batch=CONFIG["batch"],
        workers=CONFIG["workers"],
        device=CONFIG["device"],
        seed=CONFIG["seed"],
        project=str(ROOT / "runs"),
        name="yolov8n_ppe",
        verbose=True,
    )
    wall = time.time() - t0
    CONFIG["wall_time_seconds"] = round(wall, 1)
    CONFIG["wall_time_minutes"] = round(wall / 60, 1)
    best = ROOT / "runs" / "yolov8n_ppe" / "weights" / "best.pt"
    CONFIG["best_weights"] = str(best)
    (ROOT / "docs" / "training_config.json").write_text(json.dumps(CONFIG, indent=2))
    print(f"TRAINING DONE in {wall/60:.1f} min. best.pt: {best} exists={best.exists()}")
    if results is not None and getattr(results, "results_dict", None):
        print(results.results_dict)


if __name__ == "__main__":
    main()
