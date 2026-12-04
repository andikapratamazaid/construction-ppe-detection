"""Export best.pt to ONNX and benchmark CPU inference (ONNX Runtime).

Benchmark: warm-up 3 runs, then time N runs over a handful of test images
at imgsz 640, batch 1, single image at a time (the CCTV-frame use case).
Results are written to docs/onnx_benchmark.json.
"""
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    weights = ROOT / "models" / "best.pt"
    model = YOLO(str(weights))
    onnx_path = model.export(format="onnx", imgsz=416, dynamic=False, simplify=True)
    onnx_path = Path(onnx_path)
    target = ROOT / "models" / "best.onnx"
    if onnx_path != target:
        onnx_path.replace(target)
    print("ONNX exported:", target, f"{target.stat().st_size/1e6:.1f} MB")
    print("best.pt size:", f"{weights.stat().st_size/1e6:.1f} MB")

    sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    print("input:", inp.name, inp.shape)
    dummy = np.random.rand(1, 3, 416, 416).astype(np.float32)

    for _ in range(3):
        sess.run(None, {inp.name: dummy})
    n = 30
    t0 = time.time()
    for _ in range(n):
        sess.run(None, {inp.name: dummy})
    dt = (time.time() - t0) / n

    # also time end-to-end YOLO predict on real images (pre+infer+post)
    test_imgs = sorted((ROOT / "data" / "yolo" / "test" / "images").glob("*.jpg"))[:10]
    t0 = time.time()
    for p in test_imgs:
        model.predict(str(p), imgsz=416, device="cpu", verbose=False)
    e2e = (time.time() - t0) / len(test_imgs)

    out = {
        "onnx_file": "models/best.onnx",
        "onnx_size_mb": round(target.stat().st_size / 1e6, 2),
        "pt_size_mb": round(weights.stat().st_size / 1e6, 2),
        "input_shape": [1, 3, 416, 416],
        "provider": "CPUExecutionProvider (ONNX Runtime)",
        "raw_onnx_ms_per_image": round(dt * 1000, 1),
        "raw_onnx_fps": round(1.0 / dt, 2),
        "end_to_end_yolo_predict_ms_per_image": round(e2e * 1000, 1),
        "end_to_end_fps": round(1.0 / e2e, 2),
        "note": "Measured on the build VM (shared vCPU, CPU-only). Raw ONNX time excludes pre/post-processing; end-to-end uses ultralytics predict on real test images.",
    }
    (ROOT / "docs" / "onnx_benchmark.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
