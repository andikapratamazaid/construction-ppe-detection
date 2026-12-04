"""Run the trained model + compliance engine over test images.

Produces:
  outputs/annotated/*.jpg     - worker boxes coloured by compliance status
  outputs/compliance_log.csv  - one row per processed image
  outputs/sample_webhook_payload.json - example payload for the n8n webhook
"""
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from compliance import Detection, assess_image  # noqa: E402

STATUS_COLORS = {
    "compliant": (0, 180, 0),
    "minor": (0, 150, 255),
    "major": (0, 0, 235),
    "critical": (160, 0, 200),
}
CONF = 0.25


def predict(model, img_path: Path):
    res = model.predict(str(img_path), conf=CONF, imgsz=416, device="cpu", verbose=False)[0]
    names = res.names
    dets = []
    for b in res.boxes:
        dets.append(
            Detection(
                cls=names[int(b.cls[0])],
                conf=float(b.conf[0]),
                xyxy=tuple(float(v) for v in b.xyxy[0]),
            )
        )
    return dets, res


def draw_assessment(img, assessment):
    out = img.copy()
    for w in assessment.workers:
        x1, y1, x2, y2 = [int(v) for v in w.person.xyxy]
        col = STATUS_COLORS[w.status]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 3)
        label = f"W{w.worker_id} {w.status} r{w.risk}"
        cv2.rectangle(out, (x1, max(0, y1 - 22)), (x1 + 11 * len(label), y1), col, -1)
        cv2.putText(out, label, (x1 + 4, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    banner = f"workers {assessment.n_workers} | violations {assessment.n_violations} | compliance {assessment.compliance_rate:.0f}% | risk {assessment.risk_index:.0f}"
    cv2.rectangle(out, (0, out.shape[0] - 30), (out.shape[1], out.shape[0]), (30, 30, 30), -1)
    cv2.putText(out, banner, (8, out.shape[0] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out


def main() -> None:
    model = YOLO(str(ROOT / "models" / "best.pt"))
    test_imgs = sorted((ROOT / "data" / "yolo" / "test" / "images").glob("*.jpg"))
    ann_dir = ROOT / "outputs" / "annotated"
    ann_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    saved = 0
    now = datetime.now(timezone.utc).isoformat()
    for img_path in test_imgs:
        dets, _ = predict(model, img_path)
        assessment = assess_image(dets)
        if assessment.n_workers == 0:
            continue
        rows.append(
            {
                "timestamp": now,
                "site": "test-split",
                "image": img_path.name,
                "n_workers": assessment.n_workers,
                "n_violations": assessment.n_violations,
                "n_critical": assessment.n_critical,
                "compliance_rate": round(assessment.compliance_rate, 2),
                "risk_index": round(assessment.risk_index, 2),
            }
        )
        if saved < 8:
            img = cv2.imread(str(img_path))
            cv2.imwrite(str(ann_dir / img_path.name), draw_assessment(img, assessment))
            saved += 1

    with open(ROOT / "outputs" / "compliance_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"compliance_log.csv: {len(rows)} images with workers, {saved} annotated saved")

    # sample webhook payload: worst image by risk index
    worst = max(rows, key=lambda r: r["risk_index"])
    img_path = ROOT / "data" / "yolo" / "test" / "images" / worst["image"]
    dets, _ = predict(model, img_path)
    assessment = assess_image(dets)
    payload = {
        "site": "Site A - Tower Crane Zone",
        "timestamp": now,
        "image": worst["image"],
        "compliance_rate": round(assessment.compliance_rate, 2),
        "risk_index": round(assessment.risk_index, 2),
        "violations": [
            {
                "worker_id": w.worker_id,
                "severity": w.status,
                "risk": w.risk,
                "helmet_evidence": w.helmet_evidence,
                "vest_evidence": w.vest_evidence,
                "in_danger_zone": w.in_danger_zone,
            }
            for w in assessment.workers
            if w.status != "compliant"
        ],
    }
    (ROOT / "outputs" / "sample_webhook_payload.json").write_text(json.dumps(payload, indent=2))
    print("sample_webhook_payload.json:", json.dumps(payload)[:200], "...")


if __name__ == "__main__":
    main()
