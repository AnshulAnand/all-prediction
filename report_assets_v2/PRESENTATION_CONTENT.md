# Presentation content: 18 slides

## Slide 1 — Project title and scope

**Content and statistics:** Original binary mini-project plus a separately evaluated hierarchical subtype extension.

**Figure:** `figures/architecture_11_hierarchical_inference.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 2 — Problem and motivation

**Content and statistics:** Distinguish dataset subtypes after screening, while measuring gate-error propagation.

**Figure:** `figures/dataset_samples.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 3 — Objectives

**Content and statistics:** Preserve binary evidence; train subtype model; evaluate standalone and gated tasks; inspect paired attribution.

**Figure:** `figures/architecture_10_hierarchical_system.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 4 — Dataset and mappings

**Content and statistics:** 3256 Original images; binary ALL=2752; subtype order Early/Pre/Pro; no progression-stage interpretation.

**Figure:** `figures/subtype_class_distribution.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 5 — Fixed split and preprocessing

**Content and statistics:** 1926/412/414 ALL images; no resplitting; RGB224 and existing augmentation.

**Figure:** `figures/subtype_split_distribution.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 6 — Original binary EfficientNet

**Content and statistics:** Preserved checkpoint: 98.5685% image accuracy, matrix [[69,6],[1,413]].

**Figure:** `figures/efficientnet_confusion_matrix.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 7 — Original custom CNN comparison

**Content and statistics:** Three from-scratch epochs; 89.9796% accuracy; same ALL recall but lower specificity.

**Figure:** `figures/comparison_metrics.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 8 — Hierarchical architecture

**Content and statistics:** Hard binary gate; subtype classifier invoked only for predicted ALL.

**Figure:** `figures/architecture_11_hierarchical_inference.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 9 — Subtype EfficientNet

**Content and statistics:** Separate ImageNet initialization; 1280x7x7 features; dropout and Linear(1280,3).

**Figure:** `figures/architecture_12_subtype_architecture.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 10 — Training and selection

**Content and statistics:** Bounded protocol; selected fine_tune epoch 4; validation loss only.

**Figure:** `figures/subtype_training_curves.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 11 — Standalone subtype results

**Content and statistics:** 414 known-ALL images; accuracy 99.2754%; macro F1 99.3174%.

**Figure:** `figures/subtype_confusion_matrix.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 12 — End-to-end results

**Content and statistics:** 489 images; accuracy 97.9550%; macro F1 97.6941%.

**Figure:** `figures/hierarchical_confusion_matrix.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 13 — Error propagation

**Content and statistics:** {'stage1_false_positive': 6, 'stage1_false_negative': 1, 'stage2_subtype_error': 3, 'correct': 479}; 419 subtype calls.

**Figure:** `figures/hierarchical_error_propagation.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 14 — Grad-CAM methodology

**Content and statistics:** Raw-logit gradients at features.8; input gradient flow; safe hook cleanup.

**Figure:** `figures/architecture_16_paired_gradcam.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 15 — Actual attribution examples

**Content and statistics:** Separate binary/subtype maps; labels and model scores are actual predictions.

**Figure:** `figures/hierarchical_gradcam_report_cases.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 16 — Unified CLI demonstration

**Content and statistics:** predict --image PATH remains binary; add --subtype --gradcam --selection PATH for the hierarchy.

**Figure:** `figures/architecture_11_hierarchical_inference.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 17 — Limitations and future research

**Content and statistics:** Image-level leakage risk, reused test, one seed, uncalibrated scores, no external validation; optional comparators unexecuted.

**Figure:** `figures/hierarchical_computational_resources.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.

## Slide 18 — Conclusion and references

**Content and statistics:** Report separate task results; preserve clinical and attribution limitations. Cite dataset, EfficientNet, Grad-CAM, PyTorch and AdamW.

**Figure:** `figures/subtype_per_class_metrics.png`

**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.
