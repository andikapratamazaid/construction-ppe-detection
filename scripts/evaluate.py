"""Evaluate the trained weights on the held-out TEST split.

Writes docs/metrics.json with overall and per-class precision / recall /
mAP@0.5 / mAP@0.5:0.95, and copies the ultralytics confusion matrix and
PR curve plots into charts/.
"""
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["helmet", "no-helmet", "no-vest", "person", "vest"]


def main() -> None:
    weights = ROOT / "models" / "best.pt"
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(ROOT / "data" / "yolo" / "data.yaml"),
        split="test",
        imgsz=416,
        batch=16,
        workers=2,
        device="cpu",
        project=str(ROOT / "runs"),
        name="eval_test",
        plots=True,
    )
    per_class = {}
    for i, name in enumerate(NAMES):
        per_class[name] = {
            "precision": round(float(metrics.box.p[i]), 4),
            "recall": round(float(metrics.box.r[i]), 4),
            "mAP50": round(float(metrics.box.ap50[i]), 4),
            "mAP50-95": round(float(metrics.box.ap[i]), 4),
        }
    out = {
        "split": "test (119 images, 715 annotated boxes)",
        "overall": {
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50-95": round(float(metrics.box.map), 4),
        },
        "per_class": per_class,
    }
    (ROOT / "docs" / "metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    run_dir = ROOT / "runs" / "eval_test"
    for src_name, dst_name in [
        ("confusion_matrix.png", "confusion_matrix.png"),
        ("confusion_matrix_normalized.png", "confusion_matrix_normalized.png"),
        ("BoxPR_curve.png", "pr_curve.png"),
        ("BoxF1_curve.png", "f1_curve.png"),
    ]:
        src = run_dir / src_name
        if src.exists():
            shutil.copy(src, ROOT / "charts" / dst_name)
            print("copied", dst_name)


if __name__ == "__main__":
    main()
