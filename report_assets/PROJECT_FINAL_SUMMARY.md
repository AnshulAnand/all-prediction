# Project final academic summary

**Title:** Deep Learning-Based Detection of Acute Lymphoblastic Leukemia from Microscopic Blood Smear Images  
**Level:** Seventh-semester BTP mini-project  
**Final demonstration:** Unified command-line image prediction with optional Grad-CAM

## Abstract

This project studies binary classification of microscopic blood-smear images as Benign or acute lymphoblastic leukemia (ALL). It completes three linked phases: EfficientNet-B0 transfer learning, native PyTorch Grad-CAM integrated into prediction, and a custom CNN baseline with comparative evaluation. The unchanged source-stratified image-level manifest assigns 3,256 Original images to 2,279 training, 488 validation and 489 test images. Early, Pre and Pro source folders are merged into ALL while retaining their provenance. Both models use the same RGB 224x224 preprocessing and three-epoch, seed-42 experimental budget; validation loss alone selects checkpoints. EfficientNet obtains 98.5685% accuracy, 99.7585% ALL recall and 92% specificity. The custom CNN obtains 89.9796% accuracy with the same ALL recall but 36% specificity. The respective confusion matrices are [[69,6],[1,413]] and [[27,48],[1,413]]. Grad-CAM computes logit gradients through a frozen backbone and exports original/heatmap/overlay figures from the existing classifier without retraining. The findings are preliminary image-level results: patient identities are unavailable, classes are imbalanced, experiments are short and single-seed, and no external or clinical validation exists.

## 1. Problem statement

Given one dataset-like microscopic RGB image, predict which of two dataset labels has the larger model score, retain both scores, and expose a class-specific attribution map for inspection. This is image classification, not a patient decision rule. The research question is whether the selected EfficientNet transfer-learning configuration and a deliberately small from-scratch CNN produce different measured error patterns on an identical held-out image set. A second engineering objective is to connect explanation to the exact prediction being displayed, rather than loading another model or using a mismatched transform.

## 2. Introduction, motivation and ALL background

ALL is a rapidly progressing cancer involving immature lymphoid blood cells; it can affect blood and bone marrow. Medical diagnosis requires professional interpretation and clinical/laboratory evidence beyond this model's input. The NCI background reference [R2] establishes the disease context; this project makes no treatment recommendation or clinical claim. Microscopy offers visible morphology, but acquisition, staining, cell density and background can also affect a learned classifier. A reproducible experiment should therefore expose both performance and errors, and distinguish relative model attribution from medically validated explanation.

The final three phases are: **Phase 1 — EfficientNet-B0**, implementing data preparation, train/validation/test separation, transfer learning, checkpoint selection, evaluation and inference; **Phase 2 — Explainable AI using Grad-CAM**, implementing class-logit attribution and unified CLI visualization; **Phase 3 — Comparative Model Analysis**, implementing a small CNN and descriptive comparison on the same manifest. These are completed core ML capabilities.

## 3. Objectives

1. Retain original image provenance and fixed seed-42 source-stratified splits.
2. Train and evaluate EfficientNet-B0 with a two-class head using real checkpoints and measured results.
3. Compare a randomly initialized CNN using identical split and evaluation definitions.
4. Report ALL precision, recall and F1 alongside Benign specificity, balanced accuracy and complete confusion counts.
5. Explain the selected class logit with native PyTorch Grad-CAM while preserving model state and prediction semantics.
6. Produce an auditable CLI demonstration, reproducible artifacts and transparent limitations.

## 4. Deep learning and CNN fundamentals

A neural network composes parameterized operations to map tensors to scores. A convolution shares a learned local kernel across spatial positions, allowing the same pattern detector to respond at many image locations. Channels represent different learned responses. Stride and pooling reduce resolution, while padding controls border size. ReLU computes max(0,x) and supplies a nonlinear transformation; stacking linear convolutions without nonlinearities would severely restrict the represented function. Max pooling retains the largest activation in each local window. Adaptive average pooling summarizes each channel to a chosen spatial size independently of its input extent.

For a batch B, inputs are float tensors [B,3,224,224]. Each model outputs two raw logits [B,2], not probabilities. Training applies cross-entropy directly to logits and integer labels. Inference applies softmax to produce two normalized relative scores. Backpropagation uses the chain rule to compute derivatives, while an optimizer uses those derivatives to update permitted parameters. Model evaluation mode changes operations such as Dropout and BatchNorm; gradient tracking is a separate control, so eval mode can still support Grad-CAM derivatives.

## 5. Dataset, binary mapping and provenance

The repository reads `C:\Users\anand\Downloads\archive\Original`; the separate Segmented subset is not used in these experiments. The observed counts and split are:

| Source | Binary label | Train | Validation | Test | Total |
| --- | --- | --- | --- | --- | --- |
| Benign | 0 | 353 | 76 | 75 | 504 |
| Early | 1 | 689 | 148 | 148 | 985 |
| Pre | 1 | 674 | 144 | 145 | 963 |
| Pro | 1 | 563 | 120 | 121 | 804 |
| Total | — | 2279 | 488 | 489 | 3256 |

Benign=0; Early=Pre=Pro=ALL=1. ALL has 2,752 images (84.5209%), compared with 504 Benign (15.4791%). Early/Pre/Pro are retained source labels; the trained binary model does not predict subtypes or clinical disease stages. An input image may contain multiple cells; a file label is not a localized cell annotation.

Public candidate [R1] has the same name, class counts and Original/Segmented organization. Its DOI resolves to a Kaggle dataset version, and published data-availability statements corroborate authors and year. However, the local archive has no source manifest, download receipt, license record or archive-version checksum. Exact byte-level linkage of this local download to that version cannot be independently proven. The evidence therefore documents both the matching public citation and this provenance gap, without inventing patient counts or asserting identities for local images.

## 6. Splitting and preprocessing

`src.dataset.create_splits` originally used two source-class-stratified train_test_split operations with seed 42 and requested proportions 70/15/15. The completed manifest is reused, not regenerated. Sequential class filenames supply no validated patient ID. Distinct image paths across partitions do not establish distinct patients, and related images may inflate validation/test performance.

Pillow converts images to RGB. Deterministic validation/test and single-image inference resize directly to 224x224 with bilinear interpolation and antialiasing, convert pixels to float CHW tensors in [0,1], then normalize by ImageNet mean (0.485,0.456,0.406) and standard deviation (0.229,0.224,0.225). Training first resizes to 240x240, randomly crops to 224x224 with scale 0.9–1.0 and aspect ratio 0.75–1.3333, flips horizontally with probability 0.5 and rotates within ±10 degrees using nearest interpolation and zero fill. Transform randomness is applied on access; augmentation does not increase the number of unique source images. DataLoaders use batch 16, training-only shuffling and zero workers for Windows stability.

## 7. EfficientNet-B0 architecture and transfer learning

Torchvision supplies the architecture with ImageNet IMAGENET1K_V1 weights; the project does not implement EfficientNet's architecture search. The original EfficientNet work balances depth, width and resolution through compound scaling [R3]. Its B0 implementation uses MBConv blocks, depthwise convolution and squeeze-and-excitation to build visual representations. The observed final features are [B,1280,7,7]; adaptive global average pooling produces [B,1280], and Dropout(0.2) precedes the replacement Linear(1280,2) layer.

Feature **parameters** have requires_grad=False and the optimizer filters on requires_grad. Only 2,562 head parameters train out of 4,010,110 total. The full model still enters train mode, so BatchNorm running statistics are not separately frozen and could update. This distinction prevents the inaccurate statement that all internal backbone state was immutable. No later-block fine-tuning experiment was run. Transfer learning imports external visual knowledge; it is a practical initialization strategy, not proof that ImageNet features encode clinically relevant morphology [R6].

## 8. Custom CNN implementation

The from-scratch baseline has three Conv2d(3x3,padding=1,stride=1,bias=True) blocks with 16,32,64 channels, each followed by ReLU and MaxPool2d(2). Spatial dimensions are 224→112→56→28 after successive pools. AdaptiveAvgPool2d(1), flattening and Linear(64,2) produce logits. There is no pretrained initialization, BatchNorm or Dropout in this baseline. All 23,714 parameters are trainable. Runtime hooks verified its tensor dimensions; the detailed diagram is `figures/architecture_04_cnn.png`.

## 9. Loss, optimization and training methodology

For an image with logits z and true label y, cross-entropy is `-z_y + log(sum_j exp(z_j))`; batch loss averages image losses. This is unweighted despite class imbalance. AdamW uses LR 0.001, betas (0.9,0.999), epsilon 1e-8 and decoupled weight decay 0.01, verified in checkpoint optimizer groups [R7]. Each training batch clears previous gradients, computes logits and loss, backpropagates, then applies an optimizer step. Validation runs after the epoch in eval mode without updates. The test loader is not used by fit.

Both saved runs completed three epochs with seed 42 and batch 16. Epoch 3 has the lowest recorded validation loss: 0.082006 for EfficientNet and 0.288134 for CNN. Patience 4 is implemented but did not stop these three-epoch runs. Best validation loss, not test performance or maximum validation accuracy, is the actual selection rule. Histories and durations are in `FINAL_RESULTS.md` and machine-readable JSON. Short training budgets are not optimized or convergence-proven budgets, especially for random initialization.

## 10. Evaluation and descriptive statistical comparison

Evaluation loads selected weights, uses only the 489 test rows with deterministic transforms, disables training behavior and computes class scores. The positive class is ALL. Metrics are derived from TN,FP,FN,TP with actual rows / predicted columns ordered Benign, ALL. The audit checked exact path and ground-truth alignment and recomputed saved metrics from both per-image prediction files.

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

EfficientNet correctly classifies 482/489 images, compared with 440/489 for CNN. Both detect 413/414 ALL images; their one missed ALL image is different (`Pre-153` versus `Pre-414`). Of 75 Benign images, EfficientNet recognizes 69 and CNN recognizes 27. Consequently identical ALL recall conceals a 56-percentage-point specificity gap and 42 additional CNN false positives. Paired records show 439 both-correct, 43 EfficientNet-only-correct, one CNN-only-correct and six both-wrong images. This is a descriptive single-test-set statistical analysis; no patient-independent significance test, causal effect or repeated-seed uncertainty estimate is claimed.

## 11. Class imbalance and majority baseline

An always-ALL rule attains 84.6564% test accuracy because 414 of 489 test images are ALL, but it recognizes no Benign images and has 50% balanced accuracy. The CNN's 89.9796% accuracy exceeds this arithmetic baseline, yet its 36% specificity remains poor in this run. EfficientNet's stronger accuracy is accompanied by substantially better Benign recognition. The complete matrix is necessary to distinguish a useful error balance from majority-class behavior; high recall alone can be achieved by predicting ALL for every input.

## 12. False-positive and false-negative analysis

| Case | Image | Dataset truth | Predicted / explained | Confidence |
| --- | --- | --- | --- | --- |
| Correct Benign | WBC-Benign-014.jpg | Benign | Benign / Benign | 96.9881% |
| Correct ALL | WBC-Malignant-Early-009.jpg | ALL | ALL / ALL | 99.9425% |
| False positive | WBC-Benign-059.jpg | Benign | ALL / ALL | 58.4051% |
| False negative | WBC-Malignant-Pre-153.jpg | ALL | Benign / Benign | 58.6592% |

These are observed EfficientNet scores, not selected idealized outcomes. The false positive is dataset-labeled Benign but predicted ALL; the false negative is dataset-labeled ALL but predicted Benign. Different screening errors have different practical meanings, but this project has no clinical utility or cost study. Scores around 58% for the selected errors do not make the errors negligible, and other errors may have higher confidence. No claim is made that expert review confirmed the underlying dataset labels or established a biological cause of each mistake.

## 13. Grad-CAM foundations and actual implementation

For activation channel A_k and selected raw logit y_c, Grad-CAM computes `alpha_k^c = mean_ij(d y_c / d A_kij)` and `L^c = ReLU(sum_k alpha_k^c A_k)`. It is a class-attribution procedure [R4]. The target `features.8` is the post-activation output of EfficientNet's final Conv2dNormActivation block: Conv2d(320,1280,1), BatchNorm2d and in-place SiLU. Capturing the entire block avoids an earlier tensor that is subsequently modified by the in-place activation. Its 7x7 grid offers late semantic features with remaining spatial structure.

The model remains in eval mode. Input gradients are enabled on a detached clone, allowing derivatives through frozen feature parameters without changing their requires_grad flags. A temporary forward hook records activations, and the same single forward supplies both prediction and attribution logits. `autograd.grad` differentiates the selected logit with respect to those maps without accumulating parameter gradients. There is no loss optimization or optimizer step. A finally clause removes hooks even on errors. Numerical checks reject non-finite logits, features, gradients and maps; zero/constant maps safely become zero. The positive map is min-shifted and max-normalized, bilinearly resized to original dimensions and clamped to [0,1]. Inferno colors and a 40% heatmap/60% original blend form the RGB overlay. Different images have independently normalized maps, so colors are not cross-image effect sizes.

## 14. Actual attribution examples and interpretation

`figures/gradcam_four_cases.png` shows the four cases above with the explanation targeting the **predicted** class. Thus the false negative explains Benign, not ALL. `--target-class` can inspect the alternative logit while leaving prediction and both probabilities unchanged. The correct ALL example includes relatively bright peripheral/background attribution; this warns against equating confidence with medically meaningful focus. In the false-positive example, bright response appears near a peripheral image region. In the false-negative example, bright attribution does not form an accurate cell boundary. These are visual observations, not causal diagnoses of model errors.

The 7x7 attribution grid is coarse; interpolation smooths the display without adding localization evidence. No expert localization labels, overlap scores, segmentation masks or validated malignant-cell localization result exists. High-quality rendering does not turn attribution into a biological explanation.

## 15. Unified single-image CLI pipeline

`python main.py predict --image PATH` retains its original four JSON fields: predicted class, integer label, confidence and both probabilities. Adding `--gradcam` loads the same checkpoint, opens/preprocesses the image once and uses one forward for prediction and attribution. `--target-class Benign` or `ALL` selects an explicit explanatory class. A fresh collision-resistant directory stores original.png, heatmap.png, overlay.png, visualization.png and prediction.json. Optional `--show` opens the saved figure using the Windows image viewer independently of Matplotlib Agg. Core `infer_image` also accepts PIL images, but the final user-facing academic demonstration is the CLI.

## 16. Computational efficiency

The custom CNN has 23,714 total parameters versus 4,010,110 in EfficientNet. Recorded train-plus-validation epoch time is 91.828176 s versus 201.349905 s. CNN fit wall time is separately recorded as 91.840501 s. Checkpoints occupy 296,371 versus 16,361,415 bytes and include optimizer state, so they are not model-only storage measurements. These statistics favor CNN's compactness and lower recorded time, while EfficientNet's transfer-learning head updates fewer parameters. Historical EfficientNet hardware details were not logged, and times are from separate sessions; no controlled inference-latency, FLOPs, memory or energy benchmark was executed.

## 17. Achievements and audit evidence

The completed work provides fixed data lineage, both strict-loading checkpoints, measured histories and per-image predictions, reproducible metric definitions, a compact baseline, native logit-gradient explanations and a unified CLI. Core unit tests cover checkpoint selection, shape/gradient flow, numerical edge cases, repeated attribution, hook cleanup, prediction invariance and model-state preservation. An independent linear-head activation-map calculation verifies Grad-CAM at the chosen global-pooling/linear layer. The audit inspects saved notebook outputs without executing preparation or training cells. The evidence package contains all report figures with captions and structured values; original experimental files remain intact.

## 18. Limitations

The split is image-level, not patient-level. Potential patient overlap cannot be ruled out, so the reported classification performance may be optimistic for unseen patients. The dataset is substantially imbalanced; accuracy alone is insufficient. Both experiments use one seed and three completed epochs. Architecture, trainable parameter count and external pretraining differ, preventing a causal claim that pretraining alone explains the gap. Softmax confidence is uncalibrated. Grad-CAM is model attribution, not validated malignant-cell localization or proof of medically meaningful features. There is no independent clinical, external-dataset or patient-separated validation. These results describe an academic image-screening prototype, not a clinical diagnostic system.

Additional unknowns are exact dataset archive version/license and detailed historical EfficientNet hardware/software configuration. Sequential filenames cannot reconstruct patient membership. Neither three epochs nor one seed establishes optimal or robust model performance. A source-folder-stratified image split is reproducible but cannot compensate for missing patient groups.

## 19. Future research

Obtain authoritative patient IDs and create group-separated development/external evaluation sets. Evaluate multiple seeds and validation-selected budgets without tuning on the current test set. Study calibration, uncertainty, subgroup/source performance and decision thresholds using proper held-out validation. Compare architecture and initialization under controlled compute if the aim is causal attribution to pretraining. Audit stain/background shortcuts and assess explanations with expert annotations and appropriate controls. A separate segmented-image study must avoid leakage between paired original/segmented images. These are proposed studies, not completed experiments or claimed improvements.

## 20. Conclusion

The completed three-phase project demonstrates a reproducible academic image-classification and explanation pipeline. On the fixed held-out image set, EfficientNet-B0 has better overall and Benign-specific performance than the initial custom CNN, although their ALL recall is identical. Grad-CAM is integrated without retraining or altering classification results and supports explicit class inspection. The defensible conclusion concerns these measured image-level experiments; stronger patient-generalization, localization and clinical claims require new evidence.

## Evidence navigation

Use `FINAL_RESULTS.md` for exact statistics, `ARCHITECTURE.md` for nine diagrams, `FIGURE_INDEX.md` for captions, `EXPERIMENT_DETAILS.json` for full-precision values, `VIVA_GUIDE.md` for oral preparation and `REFERENCES.md` for verified bibliography and provenance caveats. Bibliographic identifiers [R1]–[R9] refer to that reference list. See `COMPLETION_CHECKLIST.md` for final verification and unresolved information.
