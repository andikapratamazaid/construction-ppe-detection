# Failure Analysis (test split)

Method: predictions at confidence 0.25 matched to ground truth at
IoU >= 0.5 (`scripts/failure_analysis.py`). Raw counts are in
`docs/failure_summary.json`; side-by-side panels for the five worst
images are in `failure_gallery/`.

## Error counts

| class     | GT boxes | missed (FN) | false alarms (FP) |
|-----------|---------:|------------:|------------------:|
| person    | 241 | 13 | 20 |
| helmet    | 232 | 17 | 20 |
| vest      | 141 | 23 |  9 |
| no-vest   |  90 | 24 | 10 |
| no-helmet |  11 |  6 |  1 |

## Taxonomy

1. **Dense crowds.** The single worst image (`fail_test_00041.jpg`,
   10 missed + 4 false alarms) is a group photo of ~15 workers standing
   shoulder to shoulder. Predicted boxes track the ground truth closely
   by eye, but small offsets in the crowd drop IoU below the 0.5 match
   threshold, and partly hidden workers are missed entirely. Group
   photos and dense work fronts are the model's weakest scene type.
2. **The rare class stays rare.** `no-helmet` has only 94 training
   boxes (vs 2,116 helmets). On the test split it reaches precision
   0.91 but recall only 0.45 (6 of 11 instances missed). With 11 test
   instances the estimate is noisy, but the direction matches the
   training imbalance: the model prefers predicting "helmet".
   Operationally this is the most important weakness, because a missed
   no-helmet is exactly the violation the system exists to catch.
   Mitigations for a v2: oversample no-helmet images, copy-paste
   augmentation of bare heads, or a lower confidence threshold for this
   class only (the compliance engine already treats "no helmet evidence"
   as a violation, which partially compensates: a worker whose head is
   not matched by any helmet box is flagged major even when the
   no-helmet box itself was missed).
3. **Occluded torsos.** vest (23 missed) and no-vest (24 missed) errors
   concentrate on workers whose torso is blocked by another worker, a
   barrier, or the frame edge - the vest region is simply not visible.
4. **Duplicate boxes in crowds.** person and helmet collect the most
   false alarms (20 each), mostly near-duplicates on the same worker in
   dense scenes that survive NMS at 416 px input resolution.

## What this means for deployment

- Trust per-worker verdicts in ordinary work-front photos (2-6 workers,
  little overlap); treat dense group photos as indicative only.
- Keep a human in the loop for critical escalations; the risk score is
  an audit aid, not proof of a violation.
