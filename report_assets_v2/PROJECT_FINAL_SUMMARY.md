# Project summary: hierarchical B-ALL dataset classification

## Abstract

This academic project studies microscopic-image classification using preserved binary transfer learning, a from-scratch CNN baseline, native Grad-CAM and a new two-stage dataset-subtype extension. The binary EfficientNet-B0 gate predicts Benign or ALL; a separate ImageNet-initialized EfficientNet-B0 predicts Early, Pre or Pro only for predicted ALL inputs. The existing 3256-image Original manifest is reused without repartitioning. Standalone subtype accuracy is 99.2754% on 414 ground-truth ALL test images; hard-gated end-to-end accuracy is 97.9550% on 489 images. These are image-level observations with possible patient leakage, not patient-level diagnostic accuracy. Separate model attributions support inspection without claiming validated localization.

## Problem statement and motivation

The original binary task merges three malignant source folders. The extension asks whether a second learned classifier can distinguish their dataset categories while preserving the established binary screening experiment. It also measures how gate errors propagate into final-category predictions. The goal is a reproducible undergraduate experiment and explainable CLI demonstration, not clinical diagnosis or a claim of research novelty.

## Objectives and completed scope

Preserve the original three completed phases: binary EfficientNet preparation/training/evaluation/inference; Grad-CAM; and binary CNN comparative analysis. Extend them with a separate three-class model, validation-selected bounded training, standalone and gated evaluations, paired attribution, error accounting and versioned evidence. Optional subtype CNN and direct four-class comparators were not executed.

## Background and CNN foundations

ALL is a malignancy of immature lymphoid cells. Dataset source names correspond to B-ALL subtype categories; Early, Pre and Pro are not chronological cancer-progression stages. Image classification cannot replace clinical, immunophenotypic or laboratory evaluation. A convolution learns local filters, nonlinear activations enable nonlinear representations, pooling reduces spatial dimensions and adaptive average pooling produces a fixed-dimensional feature vector. Classification assigns a file-level category; localization estimates positions; segmentation assigns spatial masks. This dataset experiment implements classification and attribution, not validated localization or segmentation.

## Dataset, provenance and labels

| Source | Binary | Subtype | Train | Validation | Test | Total |
| --- | --- | --- | --- | --- | --- | --- |
| Benign | 0 | N/A | 353 | 76 | 75 | 504 |
| Early | 1 | 0 | 689 | 148 | 148 | 985 |
| Pre | 1 | 1 | 674 | 144 | 145 | 963 |
| Pro | 1 | 2 | 563 | 120 | 121 | 804 |

Use only Original images. The binary mapping remains Benign=0 and Early/Pre/Pro=ALL=1. The separate subtype mapping is Early=0, Pre=1, Pro=2; the final mapping is Benign=0, Early=1, Pre=2, Pro=3. No reliable patient IDs exist in filenames. The public dataset citation matches the local structure and counts, but archive byte identity/version/license and patient membership are not verified. The associated publisher abstract states 3562 images; local counts are 3256. The discrepancy remains unresolved.

## Split, preprocessing and augmentation

The fixed seed-42 source-stratified image allocation is reused unchanged. Subtype frames filter ground-truth ALL rows and replace labels only in a copy. RGB images are resized to 224x224, tensorized and ImageNet-normalized for validation/test/inference. Training reuses Resize240, RandomResizedCrop224 with scale 0.9–1.0, horizontal flip probability 0.5 and rotation ±10 degrees. These augmentations are applied on access; they do not add unique source images. Batch size is 16 with zero workers. Image-level splitting permits unknown same-patient overlap.

## Architectures and transfer learning

Stage 1 remains the original two-output EfficientNet-B0 checkpoint. Stage 2 is a separate ImageNet-pretrained EfficientNet-B0 with spatial features 1280x7x7, adaptive average pooling, dropout 0.2 and Linear(1280,3). It starts from ImageNet rather than inheriting binary weights. The original custom CNN uses Conv/ReLU/MaxPool blocks with channels 16,32,64; 224x224 becomes 112x112,56x56,28x28 before adaptive pooling and Linear(64,2). Its 23714 trainable parameters and binary comparison are retained.

## Optimization, freezing and validation selection

CrossEntropyLoss receives logits and integer targets; softmax is not manually applied before the loss. AdamW updates only trainable parameters. Initially feature parameters are frozen, while BatchNorm running statistics can update under the existing train-mode policy. Head continuation restores last checkpoint state, optimizer and random generators. Fine-tuning enables the final two feature blocks and the classifier at a lower rate. Validation loss, never test accuracy, selects among recorded checkpoints. Exact budgets, stopping rules and histories are in FINAL_RESULTS.md.

## Evaluation methodology and measured results

| Task | Test denominator | Accuracy | Balanced accuracy | Macro F1 |
| --- | --- | --- | --- | --- |
| Binary EfficientNet | 489 | 98.5685% | 95.8792% | See historical binary positive-class definitions |
| Standalone subtype | 414 ground-truth ALL | 99.2754% | 99.3197% | 99.3174% |
| Complete hierarchy | 489 | 97.9550% | 97.3173% | 97.6941% |

For class i, TP_i=C_ii, FN_i=sum_j(C_ij)-TP_i, FP_i=sum_j(C_ji)-TP_i. Precision=TP/(TP+FP), recall=TP/(TP+FN), and F1=2TP/(2TP+FP+FN). Macro averages weight classes equally; weighted averages weight by ground-truth support. Balanced accuracy is mean class recall. Undefined precision/F1 uses zero_division=0. Matrices use actual rows and predicted columns in the declared class order. These multiclass values are not binary ALL-positive specificity.

The standalone subtype experiment uses every ground-truth ALL test image, independent of gate output. The hierarchical experiment uses all 489 images with hard routing. Save every prediction and all stage-relevant scores, so aggregate metrics can be independently recomputed. Accuracy alone obscures class imbalance; per-class and balanced metrics are central.

## Error propagation and comparison

Observed end-to-end outcome counts are {'stage1_false_positive': 6, 'stage1_false_negative': 1, 'stage2_subtype_error': 3, 'correct': 479}. Stage 1 routes six Benign images to a subtype model trained only on ALL and stops one Pre image as Benign. These seven final-category errors cannot be repaired by Stage 2. Additional errors arise only when correctly routed ALL receives the wrong subtype. The old EfficientNet/CNN experiment remains a descriptive binary comparison, with identical ALL recall but substantially different Benign specificity. Binary, subtype and hierarchical accuracies have different meanings and denominators.

## Grad-CAM mathematics and implementation

For activation channel A_k and selected model logit z_c, alpha_k is the spatial mean of dz_c/dA_k. The attribution is ReLU(sum_k alpha_k A_k), followed by zero-safe normalization and bilinear resizing to original dimensions. Both EfficientNet models use features.8, a post-activation 1280x7x7 output. Input tensors require gradients so frozen backbones still support attribution. Evaluation mode stays active; inference_mode/no_grad is not used inside the attribution computation. autograd.grad avoids accumulating parameter gradients, and hooks are removed in finally. No weights or optimizer states are updated.

## Unified inference and probability semantics

A path or PIL image is prepared once. Stage 1 produces binary logits/scores. Benign stops immediately; predicted ALL invokes Stage 2. Conditional subtype scores remain distinct from binary confidence. Optional products P(ALL)*P(subtype|ALL) and P(Benign) sum approximately to one when Stage 2 runs. The primary decision is the hard gate, which can differ from the maximum product score. A Benign result has no computed subtype distribution. Existing binary APIs and commands remain usable without a subtype checkpoint.

## Actual attribution examples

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

The figure index links paired maps and their exact predictions. Each map is normalized independently, so color intensity cannot be compared as an absolute cross-model importance scale. A bright region indicates positive attribution to a selected logit; it does not establish that the region contains malignant cells or that the model used medically meaningful features. Unavailable error categories are reported rather than fabricated.

## Computational efficiency

Hierarchy stores two EfficientNet models and invokes the second for 419/489 observed test images. Total recorded subtype epoch time is 788.247915 seconds. Historical binary timings came from separate sessions and are not a controlled speed comparison. Parameter and checkpoint-size figures are actual counts/bytes; no latency or energy benefit is inferred from them.

## Achievements, limitations and future research

The extension adds reproducible conditional subtype prediction while retaining every original experiment artifact. It exposes stage-specific scores and attribution, distinguishes standalone recognition from end-to-end performance, and makes errors traceable to a stage. Priorities for stronger research are authoritative patient-group splits, independent external validation, calibration, repeated seeds and expert attribution assessment. Optional task-matched CNN and direct four-class experiments may compare approaches, but are not completed here.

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

## Conclusion

The measured subtype model and hard-gated hierarchy execute as separate, auditable tasks. Their observed performance is summarized above and in the numerical source files. The hierarchy expands dataset-category output without establishing clinical usefulness, patient-independent generalization or validated localization.
