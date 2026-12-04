# Dataset Audit

## Dataset used

**Construction Safety (gsnvb)** - Roboflow Universe project
`construction-safety-gsnvb` by Roboflow 100, exported via Roboflow on
25 July 2022, resized to 640x640, annotations originally in COCO format.

- Roboflow Universe: https://universe.roboflow.com/object-detection/construction-safety-gsnvb
- Hugging Face mirror used for the download: `Francesco/construction-safety-gsnvb`
  (parquet export of the same Roboflow project)
- License: **CC BY 4.0** (as stated on the dataset page)
- Size: **1,206 images** - train 997, validation 90, test 119
- Classes used (5): `helmet`, `no-helmet`, `no-vest`, `person`, `vest`
  (the parquet also carries a `construction-safety` supercategory label
  that no object uses; it was dropped in conversion)

### Why not Kaggle directly?

The same family of datasets is popular on Kaggle (e.g. "Construction Site
Safety"), but this build machine has **no Kaggle API credentials**
(`~/.kaggle/kaggle.json` absent; the Kaggle API returns HTTP 403 without
them), so the dataset was fetched from its Hugging Face mirror instead.
The mirror is a byte-level export of the same Roboflow Universe project.

### Candidate evaluated and rejected

`keremberke/construction-safety-object-detection` (Hugging Face, the
Roboflow "Construction Site Safety" v1 export, 398 images, 17 classes
including machinery) was downloaded and audited first, then rejected:
its `person` class is severely under-annotated (42 person boxes vs 289
hardhat boxes in train), which makes per-worker compliance assessment -
the core of this project - unreliable. Full counts are in the build
notes; the gsnvb export annotates persons consistently (2,361 person
boxes in train).

## Annotation counts (after conversion, from dataset_audit.json)

| class     | train | val | test |
|-----------|------:|----:|-----:|
| person    | 2,361 | 214 |  241 |
| helmet    | 2,116 | 195 |  232 |
| vest      | 1,073 | 129 |  141 |
| no-vest   |   741 |  61 |   90 |
| no-helmet |    94 |  24 |   11 |
| **total boxes** | **6,385** | **623** | **715** |

Splits: train 997 images, val 90 images, test 119 images (1,206 total).
One degenerate box (width or height <= 1 px) was skipped in train.

## Known data issues (stated, not hidden)

1. **Class imbalance.** `no-helmet` has only 94 training examples vs
   2,116 for `helmet` (22:1). Expect the no-helmet class to be the
   weakest, and its test metrics (11 instances) to be noisy.
2. **Images are pre-resized to 640x640 (stretch)** by the Roboflow
   export, so aspect ratios are not the originals.
3. Annotation style: `no-vest` boxes annotate the torso of a worker
   without a vest (they are not "absence" boxes in empty space). The
   compliance engine's association rules were written for this style.
4. A visual spot check of randomly sampled training images (labels drawn
   back onto the images, see `outputs/eda_samples/`) confirmed boxes sit
   on the correct objects.
