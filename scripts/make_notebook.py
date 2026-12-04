"""Build notebook.ipynb (unexecuted). Execute it afterwards with:
    jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
The notebook never retrains: it loads models/best.pt and the artefacts in
docs/ produced by the build scripts.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


cells = [
    md(
        "# SafeSite Vision - Construction PPE Detection & Risk Scoring\n"
        "\n"
        "This notebook walks through the finished system **without retraining**: it loads the\n"
        "dataset audit, the trained YOLOv8 weights (`models/best.pt`), the recorded test-set\n"
        "metrics, and then runs the compliance engine live on test images.\n"
        "\n"
        "Pipeline: **detect** (YOLOv8) -> **associate** PPE to each worker -> **score** risk per\n"
        "worker -> **escalate** violations inside danger zones -> **report** compliance rate."
    ),
    code(
        "import json, sys\n"
        "from pathlib import Path\n"
        "\n"
        "ROOT = Path('.').resolve()\n"
        "sys.path.insert(0, str(ROOT))\n"
        "\n"
        "audit = json.loads((ROOT / 'docs/dataset_audit.json').read_text())\n"
        "for split, s in audit['splits'].items():\n"
        "    print(split, '| images:', s['images'], '| boxes:', s['boxes'], '| per class:', s['per_class'])\n"
        "print('classes:', audit['classes_yolo'])"
    ),
    md(
        "## 1. Data at a glance\n"
        "\n"
        "Dataset: *Construction Safety (gsnvb)*, Roboflow Universe, CC BY 4.0 - 1,206 images.\n"
        "Note the imbalance: `no-helmet` has 94 training boxes against 2,116 `helmet` boxes.\n"
        "That imbalance shows up later in the per-class metrics."
    ),
    code(
        "from IPython.display import Image as IPImage, display\n"
        "display(IPImage(filename=str(ROOT / 'charts/class_distribution.png')))\n"
        "display(IPImage(filename=str(ROOT / 'outputs/eda_samples/gt_train_00654.jpg')))"
    ),
    md("## 2. Training configuration (recorded during the build)"),
    code(
        "cfg = json.loads((ROOT / 'docs/training_config.json').read_text())\n"
        "for k, v in cfg.items():\n"
        "    print(f'{k}: {v}')"
    ),
    md(
        "## 3. Live inference on held-out test images\n"
        "\n"
        "The trained model runs on test photos it never saw in training."
    ),
    code(
        "import cv2\n"
        "from ultralytics import YOLO\n"
        "\n"
        "model = YOLO(str(ROOT / 'models/best.pt'))\n"
        "test_imgs = sorted((ROOT / 'data/yolo/test/images').glob('*.jpg'))[:3]\n"
        "for p in test_imgs:\n"
        "    res = model.predict(str(p), conf=0.25, imgsz=416, device='cpu', verbose=False)[0]\n"
        "    counts = {}\n"
        "    for b in res.boxes:\n"
        "        n = res.names[int(b.cls[0])]\n"
        "        counts[n] = counts.get(n, 0) + 1\n"
        "    print(p.name, '->', counts)"
    ),
    md("## 4. Recorded test-set metrics (scripts/evaluate.py)"),
    code(
        "metrics = json.loads((ROOT / 'docs/metrics.json').read_text())\n"
        "print('OVERALL:', metrics['overall'])\n"
        "print(f\"{'class':<12}{'P':>8}{'R':>8}{'mAP50':>9}{'mAP50-95':>10}\")\n"
        "for name, m in metrics['per_class'].items():\n"
        "    print(f\"{name:<12}{m['precision']:>8.3f}{m['recall']:>8.3f}{m['mAP50']:>9.3f}{m['mAP50-95']:>10.3f}\")\n"
        "display(IPImage(filename=str(ROOT / 'charts/confusion_matrix.png')))"
    ),
    md(
        "## 5. Compliance engine: from detections to worker risk scores\n"
        "\n"
        "Rules (see `compliance.py`): a helmet counts for a worker when its centre sits in the\n"
        "worker's head region (top 40% of the person box); a vest counts when its centre sits in\n"
        "the torso region; a `no-vest` box overlapping the worker means the vest is missing.\n"
        "Statuses: compliant (0) / minor, no vest (30) / major, no helmet (70) /\n"
        "critical, violation inside a danger zone (100)."
    ),
    code(
        "from compliance import Detection, assess_image\n"
        "\n"
        "def detections_for(path):\n"
        "    res = model.predict(str(path), conf=0.25, imgsz=416, device='cpu', verbose=False)[0]\n"
        "    return [Detection(cls=res.names[int(b.cls[0])], conf=float(b.conf[0]),\n"
        "                      xyxy=tuple(float(v) for v in b.xyxy[0])) for b in res.boxes]\n"
        "\n"
        "shown = 0\n"
        "for p in sorted((ROOT / 'data/yolo/test/images').glob('*.jpg')):\n"
        "    a = assess_image(detections_for(p))\n"
        "    if a.n_workers >= 2 and shown < 3:\n"
        "        print(p.name, '| workers:', a.n_workers, '| compliance:', round(a.compliance_rate, 1),\n"
        "              '% | risk index:', round(a.risk_index, 1),\n"
        "              '| statuses:', [w.status for w in a.workers])\n"
        "        shown += 1"
    ),
    md(
        "## 6. Danger-zone escalation\n"
        "\n"
        "A polygon over the right side of the scene stands in for a crane-swing zone. Any worker\n"
        "in violation whose feet fall inside the polygon is escalated to **critical**."
    ),
    code(
        "import numpy as np\n"
        "sys.path.insert(0, str(ROOT / 'scripts'))\n"
        "from run_compliance import draw_assessment\n"
        "\n"
        "for p in sorted((ROOT / 'data/yolo/test/images').glob('*.jpg')):\n"
        "    dets = detections_for(p)\n"
        "    if assess_image(dets).n_workers >= 2:\n"
        "        img = cv2.imread(str(p))\n"
        "        h, w = img.shape[:2]\n"
        "        zone = [(int(0.55*w), int(0.35*h)), (w-1, int(0.35*h)), (w-1, h-1), (int(0.55*w), h-1)]\n"
        "        a = assess_image(dets, danger_zones=[zone])\n"
        "        out = draw_assessment(img, a)\n"
        "        pts = np.array(zone, dtype=np.int32)\n"
        "        overlay = out.copy(); cv2.fillPoly(overlay, [pts], (0, 0, 180))\n"
        "        out = cv2.addWeighted(overlay, 0.22, out, 0.78, 0)\n"
        "        cv2.polylines(out, [pts], True, (0, 0, 255), 3)\n"
        "        cv2.imwrite('/tmp/danger_zone_nb.jpg', out)\n"
        "        print(p.name, '| statuses with zone:', [wk.status for wk in a.workers],\n"
        "              '| critical:', a.n_critical)\n"
        "        break\n"
        "display(IPImage(filename='/tmp/danger_zone_nb.jpg'))"
    ),
    md("## 7. ONNX edge benchmark (recorded during the build)"),
    code(
        "bench = json.loads((ROOT / 'docs/onnx_benchmark.json').read_text())\n"
        "for k, v in bench.items():\n"
        "    print(f'{k}: {v}')"
    ),
    md(
        "## Wrap-up\n"
        "\n"
        "- Detection quality is bounded by the dataset: `no-helmet` is rare in training data and\n"
        "  remains the weakest class - the metrics above are reported as measured, not rounded up.\n"
        "- The compliance layer is deliberately rule-based and auditable: every worker status can\n"
        "  be traced to a spatial rule, which matters for safety audits.\n"
        "- Next steps (not in this build): video tracking with per-worker IDs, a segmentation\n"
        "  model to verify helmets are worn rather than carried, and live CCTV ingestion feeding\n"
        "  the n8n alert workflow in `n8n/`."
    ),
]

nb = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3.12"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = ROOT / "notebook.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("written", out, "cells:", len(cells))
