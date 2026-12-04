"""SafeSite Vision - Streamlit demo.

Upload a construction-site photo and get:
  * the annotated image (worker boxes coloured by compliance status),
  * a per-worker compliance table,
  * the image-level compliance rate and risk index.

Run:  streamlit run app.py
Requires models/best.pt (produced by scripts/train.py).
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from compliance import Detection, assess_image  # noqa: E402

STATUS_COLORS = {
    "compliant": (0, 180, 0),
    "minor": (0, 150, 255),
    "major": (0, 0, 235),
    "critical": (160, 0, 200),
}


@st.cache_resource
def load_model():
    return YOLO(str(ROOT / "models" / "best.pt"))


def draw(img, assessment):
    out = img.copy()
    for w in assessment.workers:
        x1, y1, x2, y2 = [int(v) for v in w.person.xyxy]
        col = STATUS_COLORS[w.status]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 3)
        label = f"W{w.worker_id} {w.status} risk {w.risk}"
        cv2.putText(out, label, (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    return out


st.set_page_config(page_title="SafeSite Vision - PPE Compliance", layout="wide")
st.title("SafeSite Vision - Construction PPE Compliance Audit")
st.write(
    "Upload a site photo. The YOLOv8 model detects workers and their PPE, "
    "and the compliance engine scores every worker: compliant (green), "
    "minor - no vest (orange), major - no helmet (red), critical - violation "
    "inside a danger zone (purple)."
)

conf = st.slider("Detection confidence threshold", 0.10, 0.90, 0.25, 0.05)
uploaded = st.file_uploader("Site photo", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    model = load_model()
    res = model.predict(img, conf=conf, imgsz=416, device="cpu", verbose=False)[0]
    names = res.names
    dets = [
        Detection(cls=names[int(b.cls[0])], conf=float(b.conf[0]), xyxy=tuple(float(v) for v in b.xyxy[0]))
        for b in res.boxes
    ]
    assessment = assess_image(dets)

    col1, col2 = st.columns([3, 2])
    with col1:
        st.image(cv2.cvtColor(draw(img, assessment), cv2.COLOR_BGR2RGB), caption="Annotated result", use_container_width=True)
    with col2:
        st.metric("Workers detected", assessment.n_workers)
        st.metric("Compliance rate", f"{assessment.compliance_rate:.0f}%")
        st.metric("Risk index (0-100)", f"{assessment.risk_index:.0f}")
        st.metric("Violations", assessment.n_violations)
        if assessment.workers:
            df = pd.DataFrame(
                [
                    {
                        "worker": w.worker_id,
                        "status": w.status,
                        "risk": w.risk,
                        "helmet": w.helmet_evidence,
                        "vest": w.vest_evidence,
                        "confidence": round(w.person.conf, 2),
                    }
                    for w in assessment.workers
                ]
            )
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No workers detected in this photo at the current threshold.")
else:
    st.info("No photo uploaded yet.")
