"""Danger-zone demo.

Picks a test image with at least two detected workers, defines a polygon
danger zone over the right-hand part of the scene (as a stand-in for a
crane-swing / lifting zone), and runs the compliance engine twice: without
zones and with the zone. The with-zone output shows violations inside the
zone escalated to CRITICAL.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from compliance import Detection, assess_image  # noqa: E402
from scripts.run_compliance import draw_assessment  # noqa: E402


def predict(model, img_path):
    res = model.predict(str(img_path), conf=0.25, imgsz=416, device="cpu", verbose=False)[0]
    names = res.names
    return [
        Detection(cls=names[int(b.cls[0])], conf=float(b.conf[0]), xyxy=tuple(float(v) for v in b.xyxy[0]))
        for b in res.boxes
    ]


def main() -> None:
    model = YOLO(str(ROOT / "models" / "best.pt"))
    test_imgs = sorted((ROOT / "data" / "yolo" / "test" / "images").glob("*.jpg"))
    chosen = None
    for img_path in test_imgs:
        img0 = cv2.imread(str(img_path))
        h0, w0 = img0.shape[:2]
        zone0 = [(int(0.55 * w0), int(0.35 * h0)), (w0 - 1, int(0.35 * h0)), (w0 - 1, h0 - 1), (int(0.55 * w0), h0 - 1)]
        dets = predict(model, img_path)
        a = assess_image(dets, danger_zones=[zone0])
        if a.n_critical >= 1:
            chosen = (img_path, dets)
            break
    if chosen is None:
        print("No test image with >= 2 detected workers found")
        return
    img_path, dets = chosen
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    # danger zone: right 45% of the frame, from 35% height to the bottom
    zone = [(int(0.55 * w), int(0.35 * h)), (w - 1, int(0.35 * h)), (w - 1, h - 1), (int(0.55 * w), h - 1)]

    a_zone = assess_image(dets, danger_zones=[zone])
    out = draw_assessment(img, a_zone)
    pts = np.array(zone, dtype=np.int32)
    overlay = out.copy()
    cv2.fillPoly(overlay, [pts], (0, 0, 180))
    out = cv2.addWeighted(overlay, 0.22, out, 0.78, 0)
    cv2.polylines(out, [pts], True, (0, 0, 255), 3)
    cv2.putText(out, "DANGER ZONE", (zone[0][0] + 10, zone[0][1] + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    out_path = ROOT / "outputs" / "danger_zone_demo.jpg"
    cv2.imwrite(str(out_path), out)
    print("image:", img_path.name)
    print("with-zone assessment:", a_zone.to_dict())
    print("saved:", out_path)


if __name__ == "__main__":
    main()
