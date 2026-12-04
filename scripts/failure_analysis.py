"""Failure analysis on the test split.

Compares predictions (conf 0.25, IoU >= 0.5 matching) with ground truth,
counts misses (false negatives) and false alarms (false positives) per
class, and saves side-by-side GT-vs-prediction panels for the images with
the most errors into failure_gallery/.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["helmet", "no-helmet", "no-vest", "person", "vest"]
CONF = 0.25
IOU_T = 0.5


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(label_path: Path, w: int, h: int):
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().strip().splitlines():
        if not line.strip():
            continue
        c, xc, yc, nw, nh = line.split()
        xc, yc, nw, nh = float(xc), float(yc), float(nw), float(nh)
        boxes.append((int(c), ((xc - nw / 2) * w, (yc - nh / 2) * h, (xc + nw / 2) * w, (yc + nh / 2) * h)))
    return boxes


def draw(img, boxes, color, tag):
    out = img.copy()
    for c, (x1, y1, x2, y2) in boxes:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(out, NAMES[c], (int(x1), max(0, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    cv2.rectangle(out, (0, 0), (170, 26), (30, 30, 30), -1)
    cv2.putText(out, tag, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out


def main() -> None:
    model = YOLO(str(ROOT / "models" / "best.pt"))
    img_dir = ROOT / "data" / "yolo" / "test" / "images"
    lab_dir = ROOT / "data" / "yolo" / "test" / "labels"
    miss = Counter()
    false_alarm = Counter()
    gt_total = Counter()
    per_image_errors = []

    for img_path in sorted(img_dir.glob("*.jpg")):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt = load_gt(lab_dir / (img_path.stem + ".txt"), w, h)
        for c, _ in gt:
            gt_total[NAMES[c]] += 1
        res = model.predict(str(img_path), conf=CONF, imgsz=416, device="cpu", verbose=False)[0]
        preds = []
        for b in res.boxes:
            preds.append((int(b.cls[0]), tuple(float(v) for v in b.xyxy[0])))
        matched_gt = set()
        matched_pred = set()
        for pi, (pc, pb) in enumerate(preds):
            best, best_iou = -1, 0.0
            for gi, (gc, gb) in enumerate(gt):
                if gc != pc or gi in matched_gt:
                    continue
                v = iou(pb, gb)
                if v > best_iou:
                    best, best_iou = gi, v
            if best >= 0 and best_iou >= IOU_T:
                matched_gt.add(best)
                matched_pred.add(pi)
        img_miss = 0
        for gi, (gc, _) in enumerate(gt):
            if gi not in matched_gt:
                miss[NAMES[gc]] += 1
                img_miss += 1
        img_fa = 0
        for pi, (pc, _) in enumerate(preds):
            if pi not in matched_pred:
                false_alarm[NAMES[pc]] += 1
                img_fa += 1
        if img_miss + img_fa > 0:
            per_image_errors.append((img_miss + img_fa, img_miss, img_fa, img_path, gt, preds))

    per_image_errors.sort(reverse=True)
    gal = ROOT / "failure_gallery"
    gal.mkdir(parents=True, exist_ok=True)
    saved = []
    for total_err, m, fa, img_path, gt, preds in per_image_errors[:5]:
        img = cv2.imread(str(img_path))
        left = draw(img, gt, (0, 200, 0), "GROUND TRUTH")
        right = draw(img, preds, (0, 0, 235), "PREDICTION")
        panel = np.hstack([left, right])
        out = gal / f"fail_{img_path.name}"
        cv2.imwrite(str(out), panel)
        saved.append({"image": img_path.name, "missed": m, "false_alarms": fa})

    summary = {
        "conf_threshold": CONF,
        "iou_threshold": IOU_T,
        "gt_boxes_per_class": dict(gt_total),
        "missed_per_class (false negatives)": dict(miss),
        "false_alarms_per_class (false positives)": dict(false_alarm),
        "gallery": saved,
    }
    (ROOT / "docs" / "failure_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
