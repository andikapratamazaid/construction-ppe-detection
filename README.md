# SafeSite Vision — Construction PPE Detection & Risk Scoring

An end-to-end computer-vision project that detects personal protective
equipment (PPE) on construction sites, decides **per worker** whether that
worker is compliant, scores the risk of each photo, and can push violation
alerts into an automation workflow (n8n).

```
photo ──► YOLOv8 detection ──► compliance engine ──► per-worker verdicts
(person, helmet, no-helmet,     (association rules,     compliance rate
 vest, no-vest)                  severity, danger zones) risk index
                                                              │
                                                              ▼
                                              n8n webhook ──► alert + audit log
```

> **Build status (4 Dec 2026): complete.** All numbers below are from
> the actual training run and test-set evaluation of this repository
> (`docs/metrics.json`, `docs/failure_summary.json`,
> `docs/onnx_benchmark.json`). One honest footnote: the build machine
> restarted during epoch 33, so training was resumed from the last
> checkpoint and completed all 40 epochs (total wall time 130 minutes
> across both segments, recorded in `docs/training_config.json`).

## Why this project

PPE non-compliance is one of the most common and most preventable causes
of construction accidents worldwide. A camera-based system that flags a
missing helmet in near real time, and escalates automatically when the
violation happens inside a danger zone, is directly useful to site
safety officers. The same pipeline (detect → assess → alert) transfers
to factories, warehouses, and mining sites.

## Dataset

**Construction Safety (gsnvb)** — a Roboflow Universe project, licence
**CC BY 4.0**, exported 25 July 2022.

- 1,206 images: train 997, validation 90, test 119
- 5 classes: `person`, `helmet`, `no-helmet`, `vest`, `no-vest`
- Downloaded from its Hugging Face mirror (`Francesco/construction-safety-gsnvb`),
  a byte-level export of the same Roboflow project. The build machine has
  no Kaggle API credentials, so the Kaggle copy of this dataset family
  could not be fetched directly; the source project is identical.
- A second candidate dataset was downloaded, audited, and **rejected**:
  its `person` class was severely under-annotated (42 person boxes vs
  289 hardhat boxes), which makes per-worker compliance unreliable.
  Full reasoning in [`docs/DATASET_AUDIT.md`](docs/DATASET_AUDIT.md).

Annotation counts (train / val / test):

| class | train | val | test |
|---|---:|---:|---:|
| person | 2,361 | 214 | 241 |
| helmet | 2,116 | 195 | 232 |
| vest | 1,073 | 129 | 141 |
| no-vest | 741 | 61 | 90 |
| no-helmet | 94 | 24 | 11 |

**Known data issues, stated openly**

1. **Class imbalance.** `no-helmet` has 94 training examples vs 2,116
   for `helmet` (22:1). Expect it to be the weakest class, and its test
   metrics (11 instances) to be noisy.
2. Images were pre-resized to 640x640 (stretch) by the Roboflow export,
   so aspect ratios are not the originals.
3. `no-vest` boxes annotate the torso of a worker without a vest; the
   compliance engine's association rules are written for that style.

## Model

- **YOLOv8n** (COCO pretrained, transfer learning), trained with
  Ultralytics on CPU only.
- Configuration: 40 epochs, image size 416, batch 32, full train split
  (no subsetting). Image size 416 was chosen after a CPU speed benchmark:
  at 640 the shared-vCPU build machine needed ~0.5-0.7 s per image,
  which made 640 impractical for a 40-epoch run. This is a real
  accuracy/speed trade-off and it is stated, not hidden.
- Training script: [`scripts/train.py`](scripts/train.py); raw logs in
  `docs/training_log.txt` (+ `training_resume_log.txt`); final weights in
  `models/best.pt`. Best validation mAP@0.5 was **0.798** (epoch 33).

![Training curves](charts/training_curves.png)

### Results — final, held-out test split (119 images, 715 boxes)

| metric | value |
|---|---:|
| Precision | 0.896 |
| Recall | 0.775 |
| mAP@0.5 | **0.862** |
| mAP@0.5:0.95 | 0.480 |

Per class:

| class | precision | recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| person | 0.904 | 0.942 | 0.943 | 0.626 |
| helmet | 0.880 | 0.927 | 0.922 | 0.530 |
| vest | 0.890 | 0.809 | 0.899 | 0.490 |
| no-vest | 0.893 | 0.744 | 0.845 | 0.427 |
| no-helmet | 0.911 | **0.455** | 0.704 | 0.326 |

As predicted from the annotation counts, `no-helmet` is the weakest
class: when the model does fire it is usually right (precision 0.91),
but it misses over half of the instances (recall 0.45, 6 of 11 test
boxes). With only 11 test instances that estimate is noisy, but the
direction is exactly what the 22:1 training imbalance implies. The
compliance engine partially compensates: a worker with no helmet
evidence at all is flagged as a violation even when the `no-helmet`
box itself was missed.

![Confusion matrix](charts/confusion_matrix.png)

![Class distribution](charts/class_distribution.png)

### Failure analysis

`failure_gallery/` holds side-by-side ground-truth vs prediction panels
for the five worst test images; `docs/FAILURE_ANALYSIS.md` has the full
taxonomy. Headlines: dense group photos are the weakest scene type
(overlapping workers, IoU matching degrades), occluded torsos drive
most vest/no-vest misses (24 and 23 missed respectively), and duplicate
person/helmet boxes in crowds drive most false alarms (20 each).

![Worst failure case: a dense group photo](failure_gallery/fail_test_00041.jpg)

### ONNX edge benchmark

`models/best.pt` was exported to ONNX (`models/best.onnx`, 12.7 MB,
input 1x3x416x416) and benchmarked on this CPU-only machine with ONNX
Runtime:

| measure | value |
|---|---:|
| Raw ONNX inference | 69.9 ms / image (**14.3 FPS**) |
| End-to-end (ultralytics predict, incl. pre/post) | 250 ms / image (4.0 FPS) |

That is fast enough for near-real-time sampling of CCTV frames (e.g.
one frame per second per camera) on cheap edge hardware, which is the
intended deployment shape. Full record: `docs/onnx_benchmark.json`.

## Compliance engine

Detection alone does not say *who* is violating. [`compliance.py`](compliance.py)
(pure Python, standard library only) associates PPE items to individual
workers with simple, auditable spatial rules:

- a helmet / no-helmet box belongs to a worker if its centre falls inside
  the worker box, in the top 40% (the head region);
- a vest belongs to a worker if its centre falls inside the worker box
  below the head region;
- a no-vest box belongs to the worker it overlaps most.

Each worker is then classified:

| status | meaning | risk |
|---|---|---:|
| compliant | helmet and vest confirmed | 0 |
| minor | helmet confirmed, vest missing | 30 |
| major | helmet missing | 70 |
| critical | any violation inside a danger zone | 100 |

Danger zones are user-defined polygons; a worker is inside when the
bottom-centre of the person box (the feet) falls within the polygon.
The engine outputs a per-worker verdict list, an image-level
**compliance rate** (share of compliant workers), and a **risk index**
(0-100) aggregated from the per-worker severity scores.
`scripts/danger_zone_demo.py` demonstrates the zone escalation and
`scripts/run_compliance.py` runs the engine over the test split.

![Annotated compliance output](outputs/annotated/test_00002.jpg)

![Danger-zone escalation: a no-vest worker inside the zone becomes critical](outputs/danger_zone_demo.jpg)

Running the engine over all 119 test photos (`outputs/compliance_log.csv`):
248 workers assessed, 130 flagged with at least one violation, mean
compliance rate 46.4%, mean risk index 19.3. The engine is deliberately
strict: PPE that cannot be confirmed from the detections (occluded,
missed by the detector) counts as a violation, which is the safe
direction for an audit tool but inflates violation counts relative to
ground truth.

## Automation with n8n

[`n8n/ppe_alert_workflow.json`](n8n/ppe_alert_workflow.json) is an
importable n8n workflow. The vision model does not run inside n8n; the
inference side POSTs one JSON summary per photo to the workflow webhook:

```
POST /ppe-results ──► Evaluate Severity ──► Alert Needed?
   alert = any critical violation OR compliance_rate < 80
        true  ──► SEND ALERT (placeholder node: plug in Telegram,
        │         email, or WhatsApp) + LOG EVENT
        false ──► LOG EVENT        (every photo is logged, alert or not)
Daily 07:00 ──► DAILY SUMMARY (stub, point it at your log)
```

No credentials are stored in the exported workflow; the alert and
logging nodes are placeholders to connect inside your own n8n instance.
Setup instructions: [`n8n/README.md`](n8n/README.md).

## Demo app

```bash
streamlit run app.py
```

Upload a site photo and get the annotated image (worker boxes coloured
by compliance status), a per-worker table, and the image-level
compliance rate and risk index. Requires `models/best.pt`.

## Project structure

```
app.py                  Streamlit demo
compliance.py           PPE compliance & risk-scoring engine
notebook.ipynb          Walkthrough that runs without retraining (executed)
requirements.txt
models/                 best.pt (6.5 MB) and best.onnx (12.7 MB)
data/                   Dataset: parquet source + YOLO splits
docs/                   DATASET_AUDIT.md, FAILURE_ANALYSIS.md,
                        metrics.json, failure_summary.json,
                        onnx_benchmark.json, training_config.json, logs
n8n/                    ppe_alert_workflow.json + README.md
failure_gallery/        GT-vs-prediction panels for the 5 worst images
runs/                   Training run artefacts (results.csv, weights)
scripts/                prepare_dataset, eda, train, evaluate,
                        failure_analysis, run_compliance,
                        danger_zone_demo, onnx_benchmark, make_notebook,
                        make_n8n_workflow
outputs/                Annotated images, compliance_log.csv,
                        danger_zone_demo.jpg, sample_webhook_payload.json
charts/                 Class distribution, confusion matrix, PR/F1
                        curves, training curves
```

## Reproduce

```bash
pip install -r requirements.txt   # CPU-only PyTorch, see file header
python scripts/prepare_dataset.py # build the YOLO dataset from data/parquet
python scripts/train.py           # YOLOv8n, 40 epochs, imgsz 416, CPU
python scripts/evaluate.py        # test-set metrics + confusion matrix
python scripts/run_compliance.py  # compliance engine over the test split
python scripts/onnx_benchmark.py  # ONNX export + CPU FPS benchmark
```

## Model card

- **Model:** YOLOv8n fine-tuned from COCO pretrained weights
  (Ultralytics 8.4.226, PyTorch, CPU training at 416 px, 40 epochs).
- **Intended use:** decision support for PPE compliance audits on
  construction sites - triaging site photos so a human safety officer
  can review likely violations first; portfolio/research demonstration
  of an end-to-end detect-assess-alert pipeline.
- **Inputs / outputs:** still photos (JPEG/PNG); per-worker compliance
  verdicts, an image compliance rate and risk index, annotated images,
  and JSON summaries suitable for webhook automation.
- **Performance:** test mAP@0.5 0.862 overall; per-class figures in the
  Results section. Performance was measured only on the gsnvb test
  split, whose photos are 640x640 web-sourced images; expect different
  (likely lower) performance on real CCTV footage, night scenes, rain,
  or very different camera angles.
- **Limitations:** the `no-helmet` class is data-starved; dense crowds
  and occluded workers degrade both detection and the geometric
  association rules; the engine cannot verify PPE that is worn but not
  visible, nor distinguish a helmet worn correctly from one carried -
  it only sees boxes.
- **Out of scope / not for:** sole evidence for fines, discipline, or
  employment decisions; life-safety interlocks; identity recognition
  or tracking of individuals (the system deliberately has no face or
  identity component); any use as a certified safety device.

## Limitations

- Trained and benchmarked on CPU at image size 416; small or distant
  helmets are the first thing this configuration loses.
- The `no-helmet` class is data-starved (94 training boxes); treat its
  metrics as indicative, not settled.
- The association rules are deliberately simple geometry. Occlusion,
  crowding, and workers partially outside the frame will fool them;
  the failure gallery exists to show exactly that.
- This is a portfolio and prototyping project. It is **not** a certified
  safety system and must not be the sole basis for disciplinary or
  safety decisions on a real site.

## Roadmap

- ByteTrack-based video tracking so a worker keeps one identity, and
  one verdict, across frames
- Larger image size / YOLOv8s comparison once GPU time is available
- Oversampling / copy-paste augmentation for the `no-helmet` class
- A segmentation variant to verify a helmet is worn, not carried

## Licence and credits

Code: MIT. Dataset: CC BY 4.0, Construction Safety (gsnvb) by its
Roboflow Universe contributors. Model: YOLOv8 by Ultralytics (AGPL-3.0).
