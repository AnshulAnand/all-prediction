# Final measured experimental results

All model results below refer to held-out **images**, not patients. Directly measured values are checkpoint/history/prediction artifacts. Rates computed from confusion counts, parameter counts counted from loaded models, file sizes, class percentages and time sums are derived quantities. No new training was run for this audit.

## Dataset and unchanged split

| Source | Binary label | Train | Validation | Test | Total |
| --- | --- | --- | --- | --- | --- |
| Benign | 0 | 353 | 76 | 75 | 504 |
| Early | 1 | 689 | 148 | 148 | 985 |
| Pre | 1 | 674 | 144 | 145 | 963 |
| Pro | 1 | 563 | 120 | 121 | 804 |
| Total | — | 2279 | 488 | 489 | 3256 |

Binary totals: Benign 504 (15.479115%); ALL 2752 (84.520885%). The test has 75 Benign and 414 ALL; validation has 76/412 and training 353/1,926. Requested ratios are 70/15/15; integer rounding produces 2,279/488/489. Source-folder stratification uses seed 42. The manifest hash is `a51889da07f7e07b350e0e1a9a0c2f4dcb7ed2c1ad8d9617de1d5c6f59e58b1b`. No reliable patient IDs are present, so patient independence is not established.

## Hyperparameters and selection

Both runs used seed 42, batch size 16, LR 0.001, unweighted CrossEntropyLoss, AdamW, zero workers and 224x224 normalized RGB images. AdamW checkpoint groups verify weight decay 0.01, betas (0.9,0.999), epsilon 1e-8 and amsgrad=False. There is no scheduler, class weighting or validation-driven learning-rate change in these runs. Training augmentation is resize 240, random resized crop to 224 (scale 0.9–1.0, aspect ratio 0.75–1.3333), horizontal flip p=0.5, rotation ±10 degrees (nearest, zero fill). Validation/test have deterministic bilinear resize and ImageNet normalization.

EfficientNet uses ImageNet IMAGENET1K_V1 features with frozen feature parameters and a new 1,280-to-2 head. CNN uses random initialization and all parameters train. Both completed three epochs. Only minimum validation loss selects the checkpoint; epoch 3 is selected in each history. Patience 4 exists but did not trigger. The code default of ten epochs for a future EfficientNet invocation is not the saved completed budget.

## Consolidated test results and efficiency

| Statistic | EfficientNet-B0 | Custom CNN |
| --- | --- | --- |
| Accuracy | 98.5685% | 89.9796% |
| ALL precision | 98.5680% | 89.5879% |
| ALL recall/sensitivity | 99.7585% | 99.7585% |
| ALL F1 | 99.1597% | 94.4000% |
| Specificity/Benign recall | 92.0000% | 36.0000% |
| Balanced accuracy | 95.8792% | 67.8792% |
| False-positive rate | 8.0000% | 64.0000% |
| False-negative rate | 0.2415% | 0.2415% |
| TN / FP / FN / TP | 69 / 6 / 1 / 413 | 27 / 48 / 1 / 413 |
| Best epoch / completed epochs | 3 / 3 | 3 / 3 |
| Total parameters | 4,010,110 | 23,714 |
| Trainable parameters | 2,562 | 23,714 |
| Recorded epoch time (s) | 201.349905 | 91.828176 |
| Fit wall time (s) | Unavailable | 91.840501 |
| Checkpoint bytes | 16,361,415 | 296,371 |

Confusion matrices use actual rows / predicted columns in Benign, ALL order:

```text
EfficientNet-B0: [[69, 6], [1, 413]]
Custom CNN:     [[27,48], [1, 413]]
```

## Definitions and derived rates

For ALL as positive: accuracy=(TP+TN)/N; precision=TP/(TP+FP); recall=TP/(TP+FN); F1=2TP/(2TP+FP+FN); specificity=TN/(TN+FP); balanced accuracy=(recall+specificity)/2; FPR=FP/(TN+FP); FNR=FN/(TP+FN). The two models both have recall 413/414, while specificity is 69/75 versus 27/75. Thus identical recall masks 42 additional CNN false positives. FPR is 8% versus 64%; FNR is 1/414 = 0.241546% for both. Accuracy differs by 42/489 = 8.588957 percentage points, and balanced accuracy by 28 percentage points.

Equal false-negative **counts do not mean equal missed images**: EfficientNet misses `WBC-Malignant-Pre-153.jpg`; CNN misses `WBC-Malignant-Pre-414.jpg`. On the paired saved predictions, both are correct on 439 images, only EfficientNet is correct on 43, only CNN is correct on one, and both are wrong on six. These are derived descriptive statistics. No patient-independent p-value, confidence interval, repeated-seed variance or causal significance claim is supplied.

## Majority-class baseline

An always-ALL rule gives full-dataset accuracy 2,752/3,256 = 84.5209%, and test accuracy 414/489 = 84.6626%. Its test matrix is [[0,75],[0,414]], recall 100%, specificity 0%, balanced accuracy 50%, precision 414/489 and F1 828/903. This is an arithmetic comparator, not a trained third model. It illustrates why accuracy and ALL recall alone are inadequate.

## Selected actual EfficientNet prediction scores

| Case | Image | Dataset truth | Predicted / explained | Confidence |
| --- | --- | --- | --- | --- |
| Correct Benign | WBC-Benign-014.jpg | Benign | Benign / Benign | 96.9881% |
| Correct ALL | WBC-Malignant-Early-009.jpg | ALL | ALL / ALL | 99.9425% |
| False positive | WBC-Benign-059.jpg | Benign | ALL / ALL | 58.4051% |
| False negative | WBC-Malignant-Pre-153.jpg | ALL | Benign / Benign | 58.6592% |

Both class probabilities and all 489 per-model prediction rows are available in `source_data/` and `EXPERIMENT_DETAILS.json`. Confidence is the larger softmax score; it is not calibrated disease probability.

## EfficientNet-B0: epoch-wise directly recorded history

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy | Seconds |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.244393651 | 90.4783% | 0.141554953 | 95.9016% | 68.476491 |
| 2 | 0.148236023 | 95.0856% | 0.106365744 | 96.5164% | 65.782707 |
| 3 | 0.107632088 | 96.4458% | 0.082005792 | 98.3607% | 67.090707 |

## Custom CNN: epoch-wise directly recorded history

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy | Seconds |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.424927737 | 84.5108% | 0.414716689 | 84.4262% | 32.411590 |
| 2 | 0.403688121 | 84.5108% | 0.391528307 | 84.4262% | 29.677870 |
| 3 | 0.331575396 | 88.1088% | 0.288134202 | 88.9344% | 29.738716 |

## Hardware and execution environment

Both recorded runs used CPU. CNN metadata records Windows 11 build 26200, processor `AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD`, Python 3.13.2, torch 2.14.0+cpu and six Torch threads. The saved EfficientNet notebook confirms CPU and Python 3.13.2; exact historical CPU identity, thread count and package versions were not logged. Current audit versions are explicitly separate: `{"torch": "2.14.0+cpu", "torchvision": "0.29.0+cpu", "numpy": "2.5.2", "pandas": "2.3.3", "scikit-learn": "1.9.1", "matplotlib": "3.11.2", "Pillow": "12.3.0", "notebook": "7.6.3"}`.

Recorded training time sums include training plus validation passes, excluding a separately measured end-to-end benchmark. EfficientNet sums to 201.349905000 s; CNN sums to 91.828176300 s, with CNN fit wall time 91.840500900 s including checkpoint saves. The raw epoch-time ratio is 2.1927, but different sessions/hardware recording and optimization regimes prevent a controlled speedup claim. Inference latency, FLOPs, peak RAM and energy were not measured.

Checkpoint sizes are actual bytes, including optimizer state and metadata, not pure weight footprints. EfficientNet has 169.1031 times as many total parameters but fewer trainable parameters in this head-training regime. A smaller model and a shorter recorded time do not by themselves imply better clinical utility.

## Boundaries of the conclusion

The three-epoch CNN run is an initial baseline, not its maximum achievable performance. No optimal hyperparameter, architecture or training-budget search was performed. The split is image-level, not patient-level. Potential patient overlap cannot be ruled out, so the reported classification performance may be optimistic for unseen patients. The dataset is substantially imbalanced; accuracy alone is insufficient. Both experiments use one seed and three completed epochs. Architecture, trainable parameter count and external pretraining differ, preventing a causal claim that pretraining alone explains the gap. Softmax confidence is uncalibrated. Grad-CAM is model attribution, not validated malignant-cell localization or proof of medically meaningful features. There is no independent clinical, external-dataset or patient-separated validation. These results describe an academic image-screening prototype, not a clinical diagnostic system.
