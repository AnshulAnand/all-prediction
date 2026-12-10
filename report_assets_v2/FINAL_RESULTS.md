# Measured results: original binary work and hierarchical extension

## Dataset and immutable allocation

| Source | Binary | Subtype | Train | Validation | Test | Total |
| --- | --- | --- | --- | --- | --- | --- |
| Benign | 0 | N/A | 353 | 76 | 75 | 504 |
| Early | 1 | 0 | 689 | 148 | 148 | 985 |
| Pre | 1 | 1 | 674 | 144 | 145 | 963 |
| Pro | 1 | 2 | 563 | 120 | 121 | 804 |

Binary counts: 504 Benign (15.4791%), 2752 ALL (84.5209%). Overall splits: 2279 / 488 / 489. ALL-only splits: 1926 / 412 / 414. Manifest SHA-256: `a51889da07f7e07b350e0e1a9a0c2f4dcb7ed2c1ad8d9617de1d5c6f59e58b1b`.

## Separate evaluation tasks

| Task | Test denominator | Accuracy | Balanced accuracy | Macro F1 |
| --- | --- | --- | --- | --- |
| Binary EfficientNet | 489 | 98.5685% | 95.8792% | See historical binary positive-class definitions |
| Standalone subtype | 414 ground-truth ALL | 99.2754% | 99.3197% | 99.3174% |
| Complete hierarchy | 489 | 97.9550% | 97.3173% | 97.6941% |

These denominators and prediction tasks differ. The subtype classifier sees all 414 ground-truth ALL images, including the one Stage 1 misses. End-to-end inference invokes Stage 2 on 419 images: 413 true ALL and six Benign false positives.

### Subtype

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Early | 99.3197% | 98.6486% | 98.9831% | 148 |
| Pre | 98.6301% | 99.3103% | 98.9691% | 145 |
| Pro | 100.0000% | 100.0000% | 100.0000% | 121 |

### Hierarchy

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Benign | 98.5714% | 92.0000% | 95.1724% | 75 |
| Early | 96.6887% | 98.6486% | 97.6589% | 148 |
| Pre | 97.2789% | 98.6207% | 97.9452% | 145 |
| Pro | 100.0000% | 100.0000% | 100.0000% | 121 |

## Matrices, averaging and error propagation

Subtype order Early/Pre/Pro: `[[146, 2, 0], [1, 144, 0], [0, 0, 121]]`.

Hierarchy order Benign/Early/Pre/Pro: `[[69, 4, 2, 0], [0, 146, 2, 0], [1, 1, 143, 0], [0, 0, 0, 121]]`.

For class i, TP_i=C_ii, FN_i=sum_j(C_ij)-TP_i, FP_i=sum_j(C_ji)-TP_i. Precision=TP/(TP+FP), recall=TP/(TP+FN), and F1=2TP/(2TP+FP+FN). Macro averages weight classes equally; weighted averages weight by ground-truth support. Balanced accuracy is mean class recall. Undefined precision/F1 uses zero_division=0. Matrices use actual rows and predicted columns in the declared class order. These multiclass values are not binary ALL-positive specificity.

Subtype macro precision/recall/F1: {'precision': 0.9931662162581928, 'recall': 0.9931966449207829, 'f1-score': 0.9931737433746869, 'support': 414.0}. Weighted: {'precision': 0.9927702799735473, 'recall': 0.9927536231884058, 'f1-score': 0.9927537920130738, 'support': 414.0}.

Hierarchy macro precision/recall/F1: {'precision': 0.9813477046447718, 'recall': 0.9731733457595526, 'f1-score': 0.9769412053720242, 'support': 489.0}. Weighted: {'precision': 0.9797184681914586, 'recall': 0.9795501022494888, 'f1-score': 0.979417127498751, 'support': 489.0}.

Mutually exclusive outcome counts: {'stage1_false_positive': 6, 'stage1_false_negative': 1, 'stage2_subtype_error': 3, 'correct': 479}. Their sum is 489. The preserved binary gate contributes six false positives and one false negative; subtype classification cannot repair them. With c correct subtypes among 413 correctly routed ALL images, end-to-end accuracy=(69+c)/489. Its derived ceiling on these records is 482/489 (98.5685%).

## Hyperparameters and checkpoint selection

Seed 42; batch 16; workers 0; unweighted cross entropy; AdamW weight decay 0.01; ImageNet initialization. Head LR 0.001; up to ten total head epochs including the initial three. Fine-tuning unfreezes features.7 and features.8 plus the head at LR 0.00001 for at most five epochs. Early-stopping patience is three continuation epochs and two fine-tuning epochs, with significant improvement threshold 0.0001. Every strict validation-loss improvement remains eligible for selection.

Selected phase `fine_tune`, epoch 4, validation {'loss': 0.030862468086834093, 'accuracy': 0.9927184466019418}. Selection was frozen before test evaluation. Exact candidate records and hashes are in EXPERIMENT_DETAILS.json. Head continuation restores last-state optimizer/RNG; fine-tuning uses a new optimizer and resets seed 42.

## Actual training history

### head_initial

| Epoch | Train loss | Validation loss | Train accuracy | Validation accuracy | Seconds |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.44303366 | 0.27117704 | 88.5774% | 98.3010% | 51.3733 |
| 2 | 0.19128103 | 0.18203932 | 96.3136% | 98.0583% | 51.1926 |
| 3 | 0.13721235 | 0.13899778 | 96.9886% | 98.5437% | 50.2010 |

### head_continuation

| Epoch | Train loss | Validation loss | Train accuracy | Validation accuracy | Seconds |
| --- | --- | --- | --- | --- | --- |
| 4 | 0.11150039 | 0.10988442 | 97.1963% | 98.5437% | 50.4090 |
| 5 | 0.09992828 | 0.09678741 | 97.3001% | 98.5437% | 52.7160 |
| 6 | 0.08518100 | 0.08454796 | 97.9751% | 98.7864% | 57.0527 |
| 7 | 0.09835262 | 0.07963977 | 96.8328% | 98.7864% | 55.4521 |
| 8 | 0.09641514 | 0.05956328 | 97.1963% | 99.2718% | 52.1311 |
| 9 | 0.07859699 | 0.05378980 | 97.6636% | 99.7573% | 50.1506 |
| 10 | 0.08169502 | 0.05343805 | 97.6116% | 99.2718% | 51.9259 |

### fine_tune

| Epoch | Train loss | Validation loss | Train accuracy | Validation accuracy | Seconds |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.07551432 | 0.03616043 | 97.8712% | 99.7573% | 53.0371 |
| 2 | 0.06605244 | 0.04087493 | 97.8712% | 99.2718% | 52.9233 |
| 3 | 0.05663779 | 0.03562399 | 98.3385% | 99.7573% | 53.7883 |
| 4 | 0.05511929 | 0.03086247 | 98.4943% | 99.2718% | 52.6891 |
| 5 | 0.05047351 | 0.03642028 | 98.3904% | 99.2718% | 53.2059 |

## Computational resources

| Model | Total parameters | Saved checkpoint bytes |
| --- | --- | --- |
| Binary EfficientNet | 4010110 | 16361415 |
| Binary CNN | 23714 | 296371 |
| Subtype EfficientNet | 4011391 | 25424119 |

Subtype trainable parameters at selected training phase: 1133235. Loading for inference freezes feature parameters; that runtime flag count is separately recorded as 3843. Recorded subtype train+validation epoch seconds across all phases: 788.247915. Exact per-phase times and current execution environment are in the JSON. Checkpoint files contain optimizer state and metadata; bytes do not measure latency. No controlled latency, memory, energy or FLOPs benchmark was executed.

## Actual example scores

| Case | Image | Truth | Final | Binary confidence | Conditional subtype confidence |
| --- | --- | --- | --- | --- | --- |
| correct_benign | WBC-Benign-014.jpg | Benign | Benign | 96.9881% | Skipped |
| correct_early | WBC-Malignant-Early-009.jpg | Early | Early | 99.9425% | 61.8266% |
| correct_pre | WBC-Malignant-Pre-003.jpg | Pre | Pre | 98.6198% | 93.3002% |
| correct_pro | WBC-Malignant-Pro-008.jpg | Pro | Pro | 97.6243% | 92.6099% |
| stage1_false_positive | WBC-Benign-059.jpg | Benign | Early | 58.4051% | 64.6184% |
| stage1_false_negative | WBC-Malignant-Pre-153.jpg | Pre | Benign | 58.6592% | Skipped |
| subtype_error_early | WBC-Malignant-Early-316.jpg | Early | Pre | 99.6979% | 90.3931% |
| subtype_error_pre | WBC-Malignant-Pre-243.jpg | Pre | Early | 91.9189% | 40.4333% |

Unavailable example categories: [{'case': 'subtype_error_pro', 'status': 'unavailable: no matching measured prediction'}].

## Historical binary comparison

EfficientNet matrix `[[69,6],[1,413]]`; custom CNN `[[27,48],[1,413]]`. Both have ALL recall 413/414, but specificity is 69/75=92% versus 27/75=36%. Their false-negative images differ (Pre-153 versus Pre-414). Original metrics, histories and comparison figures remain unchanged. Three CNN epochs do not establish maximum achievable performance.

## Derived versus recorded values

Losses, epoch accuracies and times are recorded training observations. Per-image scores are actual model outputs. Classification metrics are deterministic mathematical derivations from measured predictions. Parameter counts are calculated from the actual architecture; file sizes are filesystem measurements. Majority baselines and the gate ceiling are analytical derivations, not trained models. Known-ALL majority Early accuracy is 148/414=35.7488%; final-category majority Early accuracy is 148/489=30.2658%. The original binary majority-ALL test baseline is 414/489=84.6626%.

## Scientific boundaries

- Splitting is image-level, not patient-level; patient overlap and optimistic performance cannot be ruled out.
- The same test set was reused from the mini-project; it is not a new independent dataset.
- Class imbalance requires class-specific and balanced metrics alongside accuracy.
- The experiments use one seed and short bounded budgets; neither architecture is shown to achieve its maximum performance.
- Architecture, pretraining and training budgets differ; comparisons are descriptive, not causal or patient-independent significance claims.
- Hard gating propagates Stage 1 errors and prevents subtype analysis of missed ALL images.
- Softmax and product scores are uncalibrated model outputs, not clinical certainty.
- Grad-CAM is model attribution, not validated malignant-cell localization or proof of medically meaningful features.
- No external dataset, patient-separated or clinical validation has been performed.
- Exact local archive version, license and patient membership are unverified; publisher abstract reports 3562 images versus 3256 local Original images.
- Historical binary EfficientNet CPU identity and detailed software versions were not recorded.
- This remains an academic microscopic-image screening prototype, not a clinical diagnostic system.
