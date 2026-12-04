"""EDA: class distribution chart + sample images with ground-truth boxes."""
import random
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["helmet", "no-helmet", "no-vest", "person", "vest"]
COLORS = {
    "helmet": (0, 200, 0),
    "no-helmet": (0, 0, 255),
    "no-vest": (0, 140, 255),
    "person": (255, 180, 0),
    "vest": (200, 0, 200),
}


def draw_gt(img_path: Path, label_path: Path):
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    for line in label_path.read_text().strip().splitlines():
        if not line.strip():
            continue
        c, xc, yc, nw, nh = line.split()
        c = int(c)
        xc, yc, nw, nh = float(xc), float(yc), float(nw), float(nh)
        x1 = int((xc - nw / 2) * w)
        y1 = int((yc - nh / 2) * h)
        x2 = int((xc + nw / 2) * w)
        y2 = int((yc + nh / 2) * h)
        col = COLORS[NAMES[c]]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(img, NAMES[c], (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    return img


def main() -> None:
    import json

    audit = json.loads((ROOT / "docs" / "dataset_audit.json").read_text())
    splits = audit["splits"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, split in zip(axes, ["train", "val", "test"]):
        counts = [splits[split]["per_class"].get(n, 0) for n in NAMES]
        ax.bar(NAMES, counts, color=["#2e7d32", "#c62828", "#ef6c00", "#1565c0", "#6a1b9a"])
        ax.set_title(f"{split} ({splits[split]['images']} images)")
        ax.tick_params(axis="x", rotation=30)
        for i, v in enumerate(counts):
            ax.text(i, v + 40, str(v), ha="center", fontsize=8)
    axes[0].set_ylabel("annotated boxes")
    fig.suptitle("Construction Safety (gsnvb) - annotated boxes per class")
    fig.tight_layout()
    fig.savefig(ROOT / "charts" / "class_distribution.png", dpi=130)
    print("charts/class_distribution.png")

    out_dir = ROOT / "outputs" / "eda_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted((ROOT / "data" / "yolo" / "train" / "images").glob("*.jpg"))
    random.seed(42)
    picks = random.sample(imgs, 4)
    for p in picks:
        lab = ROOT / "data" / "yolo" / "train" / "labels" / (p.stem + ".txt")
        drawn = draw_gt(p, lab)
        out = out_dir / f"gt_{p.name}"
        cv2.imwrite(str(out), drawn)
        print(out)


if __name__ == "__main__":
    main()
