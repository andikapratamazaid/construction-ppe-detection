"""
Convert the 'construction safety gsnvb' dataset (Roboflow Universe,
Hugging Face mirror: Francesco/construction-safety-gsnvb, parquet files)
into YOLO format and write a dataset audit.

Source classes (ClassLabel names in the parquet):
    0 construction-safety (supercategory, unused by objects)
    1 helmet, 2 no-helmet, 3 no-vest, 4 person, 5 vest

YOLO class mapping used by this project:
    0 helmet, 1 no-helmet, 2 no-vest, 3 person, 4 vest

Bounding boxes in the parquet are COCO-style [x_min, y_min, width, height]
in absolute pixels; they are converted to normalised YOLO xywh.
"""
import io
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PARQUET = {
    "train": "train-00000-of-00001-363ce03539eb0073.parquet",
    "val": "validation-00000-of-00001-fc7c3e3c4e5acfa5.parquet",
    "test": "test-00000-of-00001-2a010722bb743ffa.parquet",
}
SRC_NAMES = ["construction-safety", "helmet", "no-helmet", "no-vest", "person", "vest"]
YOLO_MAP = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}  # src idx -> yolo idx
YOLO_NAMES = ["helmet", "no-helmet", "no-vest", "person", "vest"]


def main() -> None:
    audit = {"splits": {}, "classes_yolo": YOLO_NAMES}
    for split, fname in PARQUET.items():
        df = pd.read_parquet(ROOT / "data" / "parquet" / fname)
        img_dir = ROOT / "data" / "yolo" / split / "images"
        lab_dir = ROOT / "data" / "yolo" / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        class_counter: Counter = Counter()
        n_boxes = 0
        skipped_degenerate = 0
        for row in df.itertuples(index=False):
            img_bytes = row.image["bytes"] if isinstance(row.image, dict) else row.image
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            w, h = img.size
            stem = f"{split}_{int(row.image_id):05d}"
            img.save(img_dir / f"{stem}.jpg", quality=92)
            lines = []
            objs = row.objects
            cats = objs["category"]
            bboxes = objs["bbox"]
            for cat, bb in zip(cats, bboxes):
                if int(cat) == 0:
                    continue  # supercategory placeholder, not a real object
                x, y, bw, bh = [float(v) for v in bb]
                if bw <= 1 or bh <= 1:
                    skipped_degenerate += 1
                    continue
                xc = (x + bw / 2) / w
                yc = (y + bh / 2) / h
                nw = bw / w
                nh = bh / h
                xc = min(max(xc, 0.0), 1.0)
                yc = min(max(yc, 0.0), 1.0)
                nw = min(max(nw, 0.0), 1.0)
                nh = min(max(nh, 0.0), 1.0)
                yolo_cls = YOLO_MAP[int(cat)]
                lines.append(f"{yolo_cls} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
                class_counter[YOLO_NAMES[yolo_cls]] += 1
                n_boxes += 1
            (lab_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        audit["splits"][split] = {
            "images": int(len(df)),
            "boxes": n_boxes,
            "per_class": dict(class_counter),
            "skipped_degenerate_boxes": skipped_degenerate,
        }
        print(split, audit["splits"][split])

    yaml_text = (
        f"path: {(ROOT / 'data' / 'yolo').as_posix()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        f"names:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(YOLO_NAMES))
    )
    (ROOT / "data" / "yolo" / "data.yaml").write_text(yaml_text)
    (ROOT / "docs" / "dataset_audit.json").write_text(json.dumps(audit, indent=2))
    print("data.yaml and docs/dataset_audit.json written")


if __name__ == "__main__":
    main()
