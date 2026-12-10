> Historical Phase 1 teaching notes. The original binary architecture and numerical results below describe that experiment. For current Grad-CAM, CNN comparison and implemented hierarchical subtype classification, use [the current technical guide](14_HIERARCHICAL_CLASSIFICATION.md) and [versioned results](../report_assets_v2/FINAL_RESULTS.md). Statements about future work below are historical, not current completion status.

# Results and metrics: what the files actually say

Evidence: [`outputs/metrics/training_history.json`](../outputs/metrics/training_history.json), [`outputs/metrics/test_metrics.json`](../outputs/metrics/test_metrics.json), the saved split CSV, checkpoint, and generated PNGs. The notebook displays these saved artifacts. No external or patient-level test results exist in this repository.

## Dataset and split represented by the result

| Source folder | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Benign | 353 | 76 | 75 | 504 |
| Early → ALL | 689 | 148 | 148 | 985 |
| Pre → ALL | 674 | 144 | 145 | 963 |
| Pro → ALL | 563 | 120 | 121 | 804 |
| **Total** | **2,279** | **488** | **489** | **3,256** |

The malignant/ALL images total 2,752, so the full dataset is imbalanced (about 84.5% ALL). The loss is **not class-weighted**. This is one reason accuracy alone is not enough.

## Recorded training history

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy | Elapsed |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.2444 | 90.48% | 0.1416 | 95.90% | 68.5 s |
| 2 | 0.1482 | 95.09% | 0.1064 | 96.52% | 65.8 s |
| 3 | 0.1076 | 96.45% | 0.0820 | 98.36% | 67.1 s |

**Training accuracy** is the fraction of training images correctly classified during each training epoch. **Validation accuracy** is the fraction of separate validation images correctly classified after that epoch. Loss measures the cross-entropy error; a lower value indicates better alignment between scores and labels under this loss. Both logged losses decreased over these three epochs. The checkpoint selection used the **lowest validation loss**, which occurred at epoch 3. See [`training_loss.png`](../outputs/plots/training_loss.png) and [`training_accuracy.png`](../outputs/plots/training_accuracy.png).

## Held-out test result from the saved checkpoint

| Measure | Saved value | Presentation rounding | Meaning with ALL positive |
|---|---:|---:|---|
| Accuracy | 0.9856850716 | **98.57%** | `(TP + TN) / all 489 images` |
| Precision | 0.9856801909 | **98.57%** | `TP / (TP + FP)` — how often predicted ALL was actually ALL |
| Recall / sensitivity | 0.9975845411 | **99.76%** | `TP / (TP + FN)` — fraction of actual ALL images detected |
| F1 | 0.9915966387 | **99.16%** | Harmonic balance of ALL precision and recall |

### Confusion matrix

Rows are actual labels and columns are predicted labels, ordered `Benign, ALL`:

| Actual \ Predicted | Benign | ALL |
|---|---:|---:|
| **Benign** | **69 TN** | **6 FP** |
| **ALL** | **1 FN** | **413 TP** |

- **True negative (69):** actual Benign, predicted Benign.
- **False positive (6):** actual Benign, predicted ALL. A benign image was flagged.
- **False negative (1):** actual ALL, predicted Benign. This is the especially concerning miss in an image-screening setting.
- **True positive (413):** actual ALL, predicted ALL.

The 489 test images comprise 75 Benign and 414 ALL. Correct classifications are `69 + 413 = 482`; `482/489 = 98.57%`. ALL recall is `413/414 = 99.76%`; ALL precision is `413/(413+6) = 98.57%`. [`confusion_matrix.png`](../outputs/plots/confusion_matrix.png) visualizes the same counts. [`sample_predictions.png`](../outputs/predictions/sample_predictions.png) shows selected test examples, including the false negative first.

**Why recall matters:** A low ALL recall would mean more dataset-labeled ALL images receive a Benign label. However, high image-level recall here does **not** establish patient safety. **Why accuracy is insufficient:** Because roughly 84.7% of this test set is ALL, a trivial “always ALL” rule would already score `414/489 ≈ 84.66%` accuracy while failing every Benign image. Precision, recall, F1, and the complete matrix show different aspects of error.

## The patient-level leakage limitation

[`create_splits`](../src/dataset.py) stratifies **individual images** by source folder, not by patient. The available folders contain no patient subdirectories, and filenames such as `WBC-Benign-014.jpg` and `WBC-Malignant-Early-009.jpg` encode class plus sequence, not a validated patient ID. No patient metadata file is in the repository or the inspected archive root. Therefore images from the same patient **may** occur in train, validation, and test. The repository cannot prove whether overlap actually occurred, cannot measure patient-wise accuracy, and cannot guarantee independence of those splits. Related cells may share staining or acquisition characteristics, making this image-level result optimistic for new patients.

Other limits: no external dataset, no independent clinical validation, no calibration of softmax confidence, one trained architecture, one 3-epoch run, and no per-patient decision rule. The `Original` images alone were evaluated. These results should be called **held-out image-level dataset results**, not clinical diagnostic accuracy.

## Two ways to explain the result

**Presentation-friendly:** “On 489 held-out images, the saved model correctly classified 482. It detected 413 of 414 ALL-labeled images, missing one, and incorrectly flagged six Benign images. The strong image-level result is preliminary because we could not separate images by patient.”

**Technical viva-friendly:** “The positive class is label 1, ALL. The matrix with rows actual and columns predicted is `[[69,6],[1,413]]`; hence sensitivity `413/(413+1)=0.9976`, positive predictive value `413/(413+6)=0.9857`, accuracy `482/489=0.9857`, and F1 `0.9916`. Validation loss selected epoch 3; the test set computed these numbers after checkpoint selection. The split was subtype-stratified at image level with seed 42. Without patient IDs, cross-patient generalization is unverified.”

## Likely faculty criticism — honest responses

| Criticism | Response grounded in this repository |
|---|---|
| “98% seems unusually high. Is there leakage?” | “Possibly at patient level. The manifest is image-level, and IDs are unavailable. I report this as image-level performance and would repeat with patient-group splitting once IDs are supplied.” |
| “Did you choose the model using the test set?” | “Checkpoint selection uses validation **loss** in `src/train.py::fit`. The test split is loaded by `main.py::evaluate` afterward. The repository does not implement repeated hyperparameter search.” |
| “Why not quote accuracy alone?” | “The test set has 414 ALL versus 75 Benign images. I report ALL recall, precision, F1, and all four confusion counts, including one false negative.” |
| “Does 99.76% recall mean safe screening?” | “No. It is recall on these 414 labeled images, without patient-wise separation, external validation, or clinical workflow testing.” |
| “Why did validation outperform training?” | “Train and validation run under different transforms and modes. That can explain the ordering, but the exact cause was not isolated experimentally.” |
| “Are the reported probabilities reliable medical risk estimates?” | “No. They are uncalibrated softmax scores for this model and dataset.” |
