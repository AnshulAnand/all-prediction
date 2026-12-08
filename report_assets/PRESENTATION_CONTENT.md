# Presentation outline: 18 slides

Use a consistent academic layout, readable labels and actual figures from `figures/`. This is content for a future deck, not an assertion that a deck file has already been produced. All percentages below are image-level test results. Bibliography identifiers refer to `REFERENCES.md`.

## Slide 1 — Project title

- Deep Learning-Based Detection of Acute Lymphoblastic Leukemia from Microscopic Blood Smear Images.
- Seventh-semester BTP mini-project.
- Three completed phases: EfficientNet-B0; Grad-CAM; comparative CNN analysis.
- Add student, guide and institution details only when supplied; they are not inferred.

**Figure:** `architecture_01_end_to_end.png` as a small overview if space permits. **Speaker point:** the output unit is one image, not a patient diagnosis.

## Slide 2 — Problem and motivation

- Binary microscopic-image screening: Benign or ALL.
- Evaluate actual error patterns rather than quote accuracy alone.
- Expose class attribution to inspect model behavior.
- Clinical interpretation requires evidence beyond this image classifier [R2].

**Figure:** `dataset_samples.png`. **Speaker point:** visible image patterns may include staining and background, so explanation and limitations matter.

## Slide 3 — Objectives and completed scope

- Reproducible source-stratified image split and shared preprocessing.
- Train/evaluate EfficientNet-B0 and an independent random-initialization CNN.
- Integrate native Grad-CAM into unified single-image CLI inference.
- Compare metrics, error counts, parameters and recorded training time.

**Figure:** `architecture_01_end_to_end.png`. **Statistic:** all checkpoints selected by validation loss; test is held out from training/selection.

## Slide 4 — Dataset and binary mapping

- Original images only: 3,256.
- Benign 504; Early 985; Pre 963; Pro 804.
- Benign→0; Early/Pre/Pro→ALL=1; source metadata retained.
- Binary balance: 15.48% Benign, 84.52% ALL.

**Figure:** `dataset_class_distribution.png`. **Speaker point:** matching public dataset citation [R1] has a documented local provenance caveat; no patient identities are asserted.

## Slide 5 — Split and preprocessing

- Seed 42; 2,279 train / 488 validation / 489 test.
- Source-folder-stratified image split; not a patient split.
- RGB 224×224 tensors; ImageNet normalization.
- Training only: crop, flip and ±10° rotation.

**Figures:** `dataset_split_distribution.png`, `architecture_02_dataset.png`. **Speaker point:** related images may cross partitions because patient IDs are unavailable.

## Slide 6 — Complete system architecture

- Shared manifest and DataLoaders feed both models.
- Training uses train/validation, followed by held-out metrics and prediction records.
- EfficientNet's saved checkpoint also powers single-image prediction and Grad-CAM.

**Figure:** `architecture_01_end_to_end.png`. **Speaker point:** the diagram contains implemented components only.

## Slide 7 — EfficientNet-B0 and transfer learning

- Torchvision architecture, ImageNet IMAGENET1K_V1 weights [R3,R8].
- Feature parameters frozen; final Linear(1280,2) trains.
- Final feature tensor [B,1280,7,7]; pooling, Dropout and classifier.
- 4,010,110 total / 2,562 trainable parameters.

**Figure:** `architecture_03_efficientnet.png`. **Speaker point:** BatchNorm running statistics were not separately fixed during training.

## Slide 8 — Training methodology

- Both completed runs: seed 42, batch 16, LR 0.001, three epochs.
- CrossEntropyLoss and AdamW; weight decay 0.01.
- Lowest validation loss selects checkpoint; epoch 3 for both.
- Test images are not used for optimization or selection.

**Figures:** `architecture_05_training.png`, `efficientnet_loss.png`. **Statistic:** validation loss 0.082006 for EfficientNet, 0.288134 for CNN.

## Slide 9 — EfficientNet measured result

- Accuracy 98.57%; ALL precision 98.57%; ALL recall 99.76%; F1 99.16%.
- Specificity 92.00%; balanced accuracy 95.88%.
- 69 TN, 6 FP, 1 FN, 413 TP on 489 images.

**Figure:** `efficientnet_confusion_matrix.png`; optional `efficientnet_accuracy.png`. **Speaker point:** these are image-level dataset estimates with potential patient leakage.

## Slide 10 — Custom CNN baseline

- Randomly initialized 16/32/64-channel Conv–ReLU–MaxPool blocks.
- Adaptive average pooling and Linear(64,2).
- [B,3,224,224]→[B,64,28,28]→[B,64]→[B,2].
- All 23,714 parameters train; no pretraining, BatchNorm or Dropout.

**Figure:** `architecture_04_cnn.png`. **Speaker point:** it is a deliberately small initial baseline, not a claimed optimal CNN.

## Slide 11 — CNN measured result and imbalance

- Accuracy 89.98%; precision 89.59%; recall 99.76%; F1 94.40%.
- Specificity 36.00%; balanced accuracy 67.88%.
- Matrix [[27,48],[1,413]].
- Always-ALL arithmetic baseline: 84.66% accuracy, 0% specificity.

**Figures:** `cnn_confusion_matrix.png`, `cnn_loss.png`. **Speaker point:** high ALL recall can conceal weak Benign recognition; three epochs do not establish maximum CNN capability.

## Slide 12 — Comparative model analysis

- Same ALL recall, 42 additional CNN false positives.
- Accuracy difference 8.589 percentage points; specificity difference 56 points.
- Paired outcomes: 439 both correct; 43 only EfficientNet; one only CNN; six both wrong.
- CNN is smaller; recorded epoch times 91.83 s versus 201.35 s from separate CPU sessions.

**Figures:** `comparison_metrics.png`, `comparison_confusion_matrices.png`, optionally `computational_efficiency.png`. **Speaker point:** architecture/pretraining/budget differences prevent causal conclusions or controlled speedup claims.

## Slide 13 — Grad-CAM mathematics and implementation

- Selected-logit gradients: alpha_k=mean_ij(d y_c/d A_kij).
- Positive map: ReLU(sum_k alpha_k A_k).
- Target `features.8`: 1,280 channels on a 7×7 grid.
- Eval mode; input gradients enabled through frozen features; no optimizer step.
- One forward supplies predictions and attribution; hooks removed in finally.

**Figure:** `architecture_07_gradcam.png`. **Reference:** R4. **Speaker point:** gradient computation is not retraining.

## Slide 14 — Actual Grad-CAM examples and errors

- Correct Benign: Benign-014, 96.99%.
- Correct ALL: Early-009, 99.94%.
- False positive: Benign-059→ALL, 58.41%.
- False negative: Pre-153→Benign, 58.66%.
- The explained class is the model's predicted class in these four examples.

**Figure:** `gradcam_four_cases.png`; use individual `gradcam_true_negative.png`, `gradcam_true_positive.png`, `gradcam_false_positive.png`, `gradcam_false_negative.png` for larger panels if needed. **Speaker point:** bright coarse regions may be peripheral/background and do not validate malignant-cell localization.

## Slide 15 — Unified CLI demonstration

```powershell
python main.py predict --image "PATH_TO_TEST_IMAGE.jpg"
python main.py predict --image "PATH_TO_TEST_IMAGE.jpg" --gradcam
python main.py predict --image "PATH_TO_TEST_IMAGE.jpg" --gradcam --target-class Benign
```

- Restore the existing checkpoint, reuse the same transforms, and show both class scores.
- Export original, heatmap, overlay, combined visualization and prediction JSON.
- Explicit target changes explanation while preserving classification.

**Figure:** `architecture_08_cli.png` and one actual Grad-CAM figure. **Speaker point:** use prediction commands only for a live demo, not prepare/train/evaluate/all.

## Slide 16 — Limitations and future research

- Image-level split; patient leakage cannot be ruled out.
- Significant class imbalance, short single-seed experiments and no external/clinical validation.
- Pretraining and architecture differ; attribution is not biological proof.
- Future: patient-group/external validation, multiple seeds, controlled budgets, calibration and expert explanation assessment.

**Figure:** no new figure required. **Speaker point:** softmax scores do not quantify clinical certainty, whether a prediction is correct or incorrect.

## Slide 17 — Conclusion

- All three core ML phases are complete with preserved, auditable artifacts.
- EfficientNet outperformed this initial CNN on overall and Benign-specific metrics.
- Identical sensitivity does not mean identical errors or specificity.
- Unified CLI Grad-CAM supports inspection without changing model weights.
- Conclusions apply to these image-level experiments; no diagnostic or localization validation is claimed.

**Figure:** `comparison_metrics.png` as the final evidence anchor.

## Slide 18 — References

- R1 Aria et al., dataset citation (2021), DOI 10.34740/KAGGLE/DSV/2175623; local provenance caveat.
- R2 National Cancer Institute, ALL definition.
- R3 Tan and Le, EfficientNet, ICML 2019.
- R4 Selvaraju et al., Grad-CAM, ICCV 2017.
- R5 Paszke et al., PyTorch, NeurIPS 2019.
- R6 Yosinski et al., transfer learning, NeurIPS 2014.
- R7 Loshchilov and Hutter, AdamW, ICLR 2019.
- R8 Torchvision implementation documentation; R9 dataset-citation corroboration.

**Figure:** none. **Speaker point:** cite published methods for foundations and saved local artifacts for the project's actual results; full verified metadata are in `REFERENCES.md`.
