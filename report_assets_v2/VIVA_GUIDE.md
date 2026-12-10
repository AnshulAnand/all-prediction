# Viva guide: hierarchical extension

## 1. What changed in the major-project extension?

**Short answer:** A separate three-class EfficientNet predicts Early/Pre/Pro only for predicted ALL images. The original binary experiments remain intact.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 2. Are Early, Pre and Pro cancer progression stages?

**Short answer:** No. They are categorical source labels for B-ALL subtype classification; do not interpret them as chronological progression.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 3. Why two models?

**Short answer:** The preserved binary model supplies the gate, and an independent subtype model learns conditional distinctions without replacing the completed experiment.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 4. How are subtype labels derived?

**Short answer:** Filter ground-truth ALL rows from the fixed manifest and map Early=0, Pre=1, Pro=2 in a copy. No split is regenerated.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 5. Why are there 414 standalone versus 489 hierarchical test images?

**Short answer:** Standalone evaluation conditions on known ALL. Hierarchical evaluation includes Benign and gate errors.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 6. How many times does Stage 2 run?

**Short answer:** On the recorded test set, 419 times: 413 true ALL and six Benign false positives.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 7. Can Stage 2 repair a binary false negative?

**Short answer:** No. Hard routing stops a Benign prediction before subtype inference.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 8. What are the actual new results?

**Short answer:** Standalone subtype accuracy 99.2754%, macro F1 99.3174%; hierarchy accuracy 97.9550%, macro F1 97.6941%. These are image-level measurements.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 9. What selects the checkpoint?

**Short answer:** Lowest validation loss across the declared phases selected fine_tune epoch 4. Test metrics do not select it.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 10. What is the bounded training strategy?

**Short answer:** Three initial head epochs, continuation to at most ten head epochs, then at most five low-rate final-block fine-tuning epochs. Early stopping and selection rules were declared in protocol.json.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 11. Are frozen features entirely unchanged during training?

**Short answer:** Feature parameters are frozen, but the existing train-mode policy allows BatchNorm running-statistic updates. Inference and Grad-CAM do not update buffers.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 12. How does continuation differ from fine-tuning?

**Short answer:** Continuation restores the last state, optimizer and RNG at the next head epoch. Fine-tuning starts from the best head, unfreezes two final blocks and creates a new lower-rate optimizer.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 13. What is macro F1?

**Short answer:** The arithmetic mean of per-class F1. It gives each subtype equal weight; weighted F1 instead uses actual supports.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 14. What is multiclass balanced accuracy?

**Short answer:** Mean class recall; it prevents the largest class from dominating a simple accuracy summary.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 15. What if a class is never predicted?

**Short answer:** Keep its matrix row/column and support; use zero_division=0 for undefined precision/F1 and explicitly list the missing predicted class.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 16. What are the conditional score semantics?

**Short answer:** Stage 2 estimates uncalibrated softmax scores over Early/Pre/Pro conditional on the ALL task. They are not patient-level disease probabilities.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 17. Why can hard decisions and product-score argmax differ?

**Short answer:** The gate commits to ALL before subtype selection. P(Benign) can exceed each individual subtype product even when P(ALL)>P(Benign). The implementation retains the hard decision.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 18. Why are product scores absent for a Benign gate?

**Short answer:** Computing the subtype distribution would require running Stage 2, which the hard gate deliberately skips.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 19. How does multiclass Grad-CAM differ?

**Short answer:** The same class-logit gradient computation is applied to the appropriate model and one of its valid target indices. Binary and subtype explanations remain separate.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 20. Why can gradients be computed with frozen parameters?

**Short answer:** The input requires gradients, so autograd records operations through the frozen backbone and differentiates the selected logit with respect to spatial activations.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 21. Can a target override routing or classification?

**Short answer:** No. A target changes attribution only. A requested subtype target does not invoke Stage 2 for a Benign gate.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 22. Do two heatmaps establish medical reasoning?

**Short answer:** No. The models have different learned logits and independently normalized maps; visual plausibility is not localization or clinical validation.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 23. What were the original binary comparison findings?

**Short answer:** Both models detect 413/414 ALL images, but EfficientNet specificity is 92% versus 36% for the three-epoch CNN. The missed Pre images differ.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 24. Is the reused test set independent new evidence?

**Short answer:** No. It is the existing image-level test allocation, already inspected in the mini-project. No independent clinical or external validation is claimed.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 25. What optional research was not executed?

**Short answer:** A subtype custom CNN and direct four-class EfficientNet comparator remain optional. Neither is required for the completed hard hierarchy.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 26. What provenance discrepancy remains?

**Short answer:** The publisher abstract states 3562 images; the local Original folders and preserved manifest contain 3256. Exact local version and patient membership are unavailable.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 27. How is reproducibility checked?

**Short answer:** Task-specific checkpoint metadata, manifest/checkpoint hashes, saved per-image scores, declared training protocol, metric recomputation and historical preservation checks.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## 28. What is the most important next validation?

**Short answer:** Obtain authoritative patient identities for group-separated evaluation and test on an independent external cohort before any clinical claim.

**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.

## Original binary foundations

The following foundation questions refer to the preserved binary experiment. Its two-output architecture and three-epoch budget remain historically accurate; the extension above adds a separate task.

# Viva guide: three completed ML phases

Start with the short answer, then use the technical explanation if asked. Exact numbers are in `FINAL_RESULTS.md`; full precision and provenance are in `EXPERIMENT_DETAILS.json`. All performance statements concern images, not patients.

## Problem, disease background and scope

### 1. What is the project problem?

**Short:** Classify an individual microscopic blood-smear image as Benign or ALL and inspect the model's class attribution.

**Technical:** It is binary supervised image classification with dataset labels 0 and 1. It does not integrate patient history, flow cytometry, genomic findings or a patient-level decision rule.

### 2. What is ALL?

**Short:** Acute lymphoblastic leukemia is a fast-growing leukemia involving immature lymphoid blood cells.

**Technical:** The NCI background reference describes excess lymphoblasts in blood and bone marrow. Our code predicts dataset image labels; medical diagnosis requires appropriate clinical and laboratory assessment [R2].

### 3. What are the three completed phases?

**Short:** EfficientNet-B0 classification, Grad-CAM explainability, and custom-CNN comparative analysis.

**Technical:** Phase 1 establishes reproducible data loading, training, selected weights and metrics. Phase 2 adds native logit-gradient attribution to the same CLI predictor. Phase 3 trains a deliberately small CNN on the same manifest and compares recorded errors and computational characteristics.

### 4. What is the novelty or contribution?

**Short:** A reproducible, integrated academic experiment with honest comparison and explanation evidence.

**Technical:** EfficientNet and Grad-CAM are established methods. The contribution is the project-specific binary pipeline, preserved split, measured baseline comparison, reusable implementation, actual error examples and transparent limitations—not a new network family or clinically validated method.

### 5. Can this diagnose a patient?

**Short:** No. It is an academic image-screening prototype.

**Technical:** There is no patient-separated validation, external dataset, calibration study or clinical evaluation. Image-level accuracy cannot be renamed diagnostic accuracy.

## Dataset, preprocessing and imbalance

### 6. What data were used?

**Short:** The Original subset has 3,256 images: 504 Benign, 985 Early, 963 Pre and 804 Pro.

**Technical:** Original is read from the external dataset directory. Segmented is excluded. Counts are verified against the existing manifest and readable source images; no new split was generated.

### 7. How are labels mapped?

**Short:** Benign is 0; Early, Pre and Pro all map to ALL, label 1.

**Technical:** The preserved binary classifier emits two logits. The extension separately predicts subtype using three logits, only after an ALL gate decision.

### 8. Is the exact dataset provenance verified?

**Short:** The matching public citation is verified, but exact local archive provenance is incomplete.

**Technical:** The Kaggle title/DOI and published citation match the observed folders/counts. The local archive lacks a download receipt, version/checksum and primary license record. We do not invent patient identities or a license [R1,R9].

### 9. What is the split?

**Short:** 2,279 training, 488 validation and 489 test images, with seed 42.

**Technical:** The original procedure requested 70/15/15 and stratified by four source folders. Integer rounding gives these totals. The manifest is reused for every model and checked by hash.

### 10. Why separate train, validation and test?

**Short:** Training updates weights, validation selects the checkpoint, and test measures the selected model.

**Technical:** `fit` receives train/validation loaders for iteration and never iterates its test loader. The selected checkpoint minimizes validation loss. Using test performance for tuning would compromise final evaluation.

### 11. Why stratify by four sources instead of two labels?

**Short:** To preserve all malignant source categories in each split.

**Technical:** Binary class balance alone could hide subtype allocation differences. Source-stratification retains Benign/Early/Pre/Pro proportions while training remains binary.

### 12. Is this patient-wise splitting?

**Short:** No. It is image-level.

**Technical:** Sequential filenames do not establish patient membership. A lack of duplicate paths across splits does not establish independent patients. Same-patient or acquisition-related images may cross partitions.

### 13. What is the class imbalance?

**Short:** 504 Benign versus 2,752 ALL, about 15.48% versus 84.52%.

**Technical:** In test, 414/489 are ALL. A majority-class strategy already scores 84.6564% accuracy while missing every Benign image. This motivates specificity, balanced accuracy and confusion counts.

### 14. What preprocessing occurs before the model?

**Short:** RGB conversion, 224×224 input, tensor conversion and ImageNet normalization.

**Technical:** Validation, test and inference directly resize using bilinear interpolation with antialiasing. ToTensor scales pixels to [0,1], then subtracts channel means and divides by channel standard deviations. The transform is shared in `src.dataset.get_transforms`.

### 15. Are you using Torchvision's weight-default transforms?

**Short:** No; the repository defines its own deterministic evaluation transform.

**Technical:** The weight enum documents resize-256/bicubic/center-crop behavior, while this experiment uses direct 224×224 bilinear resize. Reproduction must use the saved experiment's transform, not substitute the enum default [R8].

### 16. What augmentation is used?

**Short:** Resize to 240, mild random crop, horizontal flip and rotation within ±10 degrees.

**Technical:** Crop scale is 0.9–1.0 and aspect ratio 0.75–1.3333; flip probability is 0.5. Rotations use nearest interpolation and zero fill. Only training is randomized; no color normalization experiment or stain correction was run.

### 17. Does augmentation add new source images?

**Short:** No. It creates transformed views while loading existing training images.

**Technical:** The number of unique files remains fixed. Reusing stochastic views across epochs does not increase the number of independent patients or solve class imbalance.

### 18. Why NUM_WORKERS=0?

**Short:** Stable CPU-first execution on Windows.

**Technical:** The DataLoader avoids worker subprocess issues in scripts/notebooks. This is an implementation choice, not a measured claim that zero workers is universally fastest.

## CNN and EfficientNet fundamentals

### 19. What is a convolution?

**Short:** A shared learned local filter applied across spatial image positions.

**Technical:** Each output channel combines local neighborhoods and input channels with the same kernel weights at different locations. Parameter sharing reduces the number of weights compared with a dense mapping of all pixels.

### 20. What are kernel, stride and padding?

**Short:** Kernel is the filter extent, stride is its movement, and padding extends the border.

**Technical:** The custom CNN uses 3×3 kernels, stride 1 and padding 1, preserving spatial dimensions until pooling. These settings were inspected in code and verified through runtime shapes.

### 21. Why use ReLU?

**Short:** It introduces nonlinearity with max(0,x).

**Technical:** ReLU allows stacked layers to represent nonlinear functions. The custom CNN uses ReLU; Torchvision EfficientNet uses SiLU in its feature blocks, so do not claim both use identical activations.

### 22. What does max pooling do?

**Short:** It downsamples by selecting the largest local response.

**Technical:** Each 2×2 pooling operation in the custom CNN halves height and width: 224→112→56→28. It reduces spatial detail and computation in following blocks.

### 23. What is adaptive average pooling?

**Short:** It summarizes channels into a specified spatial size.

**Technical:** A 1×1 adaptive output gives one mean per channel. CNN's 64-channel output then feeds Linear(64,2); EfficientNet's pooled 1,280 channels feed Linear(1280,2).

### 24. Why EfficientNet-B0?

**Short:** It provides a compact established pretrained architecture for the initial CPU experiment.

**Technical:** Its suitability is an experimental choice. The repository does not prove B0 is optimal or compare B1–B7. The original paper introduces balanced scaling of width, depth and resolution [R3].

### 25. What is MBConv?

**Short:** A mobile inverted bottleneck block used in EfficientNet.

**Technical:** It combines channel expansion, depthwise spatial convolution, channel attention and projection, with residual connections where shapes permit. This project uses Torchvision's implementation rather than reimplementing MBConv.

### 26. What are depthwise convolution and squeeze-and-excitation?

**Short:** Depthwise convolution filters channels separately; squeeze-and-excitation reweights channels.

**Technical:** Depthwise spatial filtering reduces arithmetic relative to full spatial convolution. Squeeze-and-excitation summarizes channel responses and learns channel-dependent weighting. Their presence does not prove medical interpretability.

### 27. What is transfer learning?

**Short:** Reusing pretrained visual representations for a new classification task.

**Technical:** EfficientNet starts from ImageNet IMAGENET1K_V1 and receives a newly initialized two-output head. Domain differences remain; a head-trained natural-image representation is not guaranteed to capture disease morphology [R6].

### 28. What exactly is frozen?

**Short:** EfficientNet feature parameters do not receive optimizer updates.

**Technical:** `requires_grad=False` applies to `model.features`, while the optimizer includes only trainable parameters. The whole model enters train mode during training, so BatchNorm running statistics were not separately locked.

### 29. What exactly was trained in EfficientNet?

**Short:** The replacement final linear layer's 2,562 weights and biases.

**Technical:** There are 1,280×2 weights plus two biases. Dropout has no trainable parameters. Total model parameters are 4,010,110, but only 2,562 are optimized in this regime.

### 30. What is the custom CNN architecture?

**Short:** Three 16/32/64-channel Conv–ReLU–MaxPool blocks, global average pooling and two-class output.

**Technical:** All 23,714 parameters train from scratch. After the third pool the tensor is [B,64,28,28], then [B,64,1,1], [B,64] and [B,2]. There is no CNN BatchNorm, Dropout or external pretraining.

## Training and optimization

### 31. What is a forward pass?

**Short:** Computing model scores from an input tensor.

**Technical:** The network composes convolutions, nonlinearities, pooling and a head to produce two logits. During training, the computation graph retains information required to differentiate the loss.

### 32. What is backpropagation?

**Short:** Computing loss derivatives by applying the chain rule backward through the graph.

**Technical:** `.backward()` populates trainable parameter gradients; AdamW then updates those parameters. Gradient computation and weight updates are separate operations, a distinction also central to Grad-CAM.

### 33. What loss is used?

**Short:** Unweighted cross-entropy on two logits and integer labels.

**Technical:** For label y, `loss=-z_y+log(sum_j exp(z_j))`, averaged across the batch. Softmax is not manually applied before CrossEntropyLoss. The experiments did not use class-weighted loss.

### 34. What is AdamW?

**Short:** An adaptive optimizer with decoupled weight decay.

**Technical:** Checkpoint groups verify LR 0.001, betas (0.9,0.999), epsilon 1e-8 and weight decay 0.01. These are actual settings, not an optimization result proving they are best [R7].

### 35. Why clear gradients each batch?

**Short:** To avoid accumulating the previous batch's gradients unintentionally.

**Technical:** The implementation calls `optimizer.zero_grad(set_to_none=True)` before forward/backward. Gradient accumulation would otherwise change the optimization procedure.

### 36. What are batch and epoch?

**Short:** A batch is up to 16 images; an epoch is one pass through training images.

**Technical:** Training shuffles batch membership. Final batches may be smaller. Each recorded epoch includes a separate validation pass after training.

### 37. How was the checkpoint selected?

**Short:** Lowest validation loss; epoch 3 for both runs.

**Technical:** EfficientNet's minimum is 0.08200579 and CNN's 0.28813420. A higher validation accuracy would not override a worse validation loss. Test predictions do not determine selection.

### 38. Were ten epochs trained or early stopping triggered?

**Short:** No; both saved runs completed three epochs.

**Technical:** Ten is a default for a future EfficientNet invocation. The implementation has early-stopping patience four, but a three-epoch run did not exhaust four stale epochs.

### 39. Why might validation accuracy exceed training accuracy?

**Short:** Training and validation use different transforms and modes.

**Technical:** Training has augmentation and active Dropout; validation is deterministic with Dropout disabled. Different image samples also matter. The precise cause was not experimentally isolated.

### 40. Has overfitting been ruled out?

**Short:** No.

**Technical:** Both losses decrease over three recorded epochs, but this short history cannot establish generalization to new patients. Related images across splits remain a separate possible source of optimism.

## Metrics and comparative findings

### 41. Which class is positive?

**Short:** ALL, label 1.

**Technical:** ALL precision, recall and F1 are class-specific. Specificity is Benign recall. Confusion matrices order classes as Benign then ALL.

### 42. What do the confusion matrices show?

**Short:** EfficientNet: 69 TN, 6 FP, 1 FN, 413 TP; CNN: 27 TN, 48 FP, 1 FN, 413 TP.

**Technical:** Rows are actual and columns predicted. A false negative is an ALL image assigned Benign; a false positive is Benign assigned ALL. Both test supports are fixed at 75 Benign and 414 ALL.

### 43. Define accuracy and precision.

**Short:** Accuracy is overall correctness; precision is correctness among predicted ALL images.

**Technical:** Accuracy=(TP+TN)/N; precision=TP/(TP+FP). EfficientNet accuracy=482/489 and precision=413/419. CNN accuracy=440/489 and precision=413/461.

### 44. Define recall and F1.

**Short:** Recall is the fraction of actual ALL images detected; F1 balances precision and recall.

**Technical:** Recall=TP/(TP+FN); F1=2TP/(2TP+FP+FN). Both recalls are 413/414=99.7585%, while F1 is 99.1597% versus 94.4000%.

### 45. Define specificity and balanced accuracy.

**Short:** Specificity measures Benign recognition; balanced accuracy gives equal weight to both class recalls.

**Technical:** Specificity=TN/(TN+FP); balanced accuracy=(specificity+ALL recall)/2. Values are 92%/95.8792% for EfficientNet and 36%/67.8792% for CNN.

### 46. Define false-positive and false-negative rates.

**Short:** They are error rates within actual Benign and actual ALL images respectively.

**Technical:** FPR=FP/(TN+FP), giving 8% versus 64%. FNR=FN/(TP+FN), giving 1/414=0.241546% for both. Do not divide these rates by all test images.

### 47. Why identical recall but different specificity?

**Short:** Both find 413 ALL images, but the CNN wrongly flags many more Benign images.

**Technical:** Recall ignores TN and FP. Specificity depends on the 75 Benign images, of which EfficientNet gets 69 right and CNN 27. The 42 extra CNN false positives explain its lower accuracy, precision and balanced accuracy.

### 48. Do they miss the same ALL image?

**Short:** No.

**Technical:** EfficientNet misses `WBC-Malignant-Pre-153.jpg`; CNN misses `WBC-Malignant-Pre-414.jpg`. Equal aggregate counts do not establish identical sample-level behavior.

### 49. What are the paired comparison counts?

**Short:** 439 correct for both, 43 only EfficientNet correct, one only CNN correct, six wrong for both.

**Technical:** These are derived by one-to-one path alignment of saved predictions and shared labels. They are descriptive; patient correlation prevents treating image-level independence as established.

### 50. Does the comparison prove pretraining caused the improvement?

**Short:** No; architecture and learning regime also differ.

**Technical:** EfficientNet is larger and externally pretrained with head-only updates; CNN is smaller and learns all weights. A causal pretraining study would compare otherwise controlled architectures, budgets and initialization across multiple seeds.

### 51. Is this the best possible CNN result?

**Short:** No; it is one initial three-epoch baseline.

**Technical:** Validation loss was still falling, and no budget/architecture/hyperparameter search was run. Further research should use validation data for development rather than tune on these test outcomes.

### 52. What does the majority baseline show?

**Short:** Always predicting ALL scores 84.6564% test accuracy while detecting no Benign images.

**Technical:** Its balanced accuracy is 50% and specificity 0%, despite recall 100%. High accuracy or sensitivity alone cannot demonstrate useful discrimination on this imbalance.

### 53. Which model is computationally lighter?

**Short:** The custom CNN has fewer total parameters and smaller serialized checkpoint.

**Technical:** Counts are 23,714 versus 4,010,110, and checkpoints 296,371 versus 16,361,415 bytes including optimizer state. Recorded epoch-time sums are 91.8282 versus 201.3499 seconds, but these are separate-session timings, not a controlled latency benchmark.

### 54. Were confidence intervals or significance tests reported?

**Short:** No patient-independent inferential result is claimed.

**Technical:** There is one seed per model and no verified patient grouping. We report exact confusion statistics and paired descriptive counts without implying that an image-level p-value proves clinical or patient-level superiority.

## Grad-CAM and unified inference

### 55. What does Grad-CAM compute?

**Short:** A coarse spatial attribution map for a selected class logit.

**Technical:** It weights activation channels using spatially averaged gradients of that raw score, sums them and retains positive contributions with ReLU. It explains the model score, not medical truth [R4].

### 56. State the Grad-CAM equations.

**Short:** `alpha_k=mean_ij(d y_c/d A_kij)` and `L_c=ReLU(sum_k alpha_k A_k)`.

**Technical:** A is the chosen feature tensor, k indexes channels and c is predicted or explicitly selected. The derivative is of a logit, not softmax confidence or classification loss.

### 57. Which layer is targeted and why?

**Short:** EfficientNet `features.8`, the last spatial feature block.

**Technical:** Its post-SiLU output is [1,1280,7,7]. Capturing the full Conv–BatchNorm–SiLU block avoids an earlier tensor modified by in-place SiLU, and retains high-level spatial information before global pooling.

### 58. How can gradients flow when features are frozen?

**Short:** The input requires gradients; feature weights need not be trainable.

**Technical:** A detached input clone gets requires_grad=True. Autograd tracks operations through fixed parameters to the captured activations. Computing a derivative with respect to activations does not require changing the weights.

### 59. Is eval mode equivalent to no_grad?

**Short:** No; model behavior and gradient recording are separate.

**Technical:** Eval disables training behavior such as Dropout and BatchNorm updates. Grad-CAM still enables autograd. Plain prediction may use inference_mode, but Grad-CAM rejects an enclosing inference_mode context.

### 60. Does explanation retrain the model?

**Short:** No.

**Technical:** `autograd.grad` computes the selected derivative; no optimizer or `.step()` occurs and parameter `.grad` buffers are not accumulated. Tests compare parameters, buffers, requires_grad flags and retained hooks before/after repeated calls.

### 61. How many forward passes are needed?

**Short:** One for prediction plus Grad-CAM in the unified enabled path.

**Technical:** A temporary hook records activations during the same forward that produces logits. Those logits supply probabilities and the selected attribution target. The code avoids loading or forwarding a second classifier for explanation.

### 62. What happens to hooks after errors?

**Short:** They are removed in a finally block.

**Technical:** Cleanup runs even if finite-value checks or gradient computation fail. Repeated calls and forced failure tests confirm no accumulation of temporary hooks.

### 63. How is a heatmap made viewable?

**Short:** Normalize, resize to original dimensions, color and blend with the original.

**Technical:** Positive maps are min-shifted/max-scaled with zero protection; bilinear interpolation uses align_corners=False and values are clamped to [0,1]. Inferno colors are blended at 40% heatmap, 60% original. Constant/zero maps return an unchanged overlay.

### 64. What do bright colors mean?

**Short:** Higher relative positive attribution for the selected class in that image.

**Technical:** Colors are independently normalized, not calibrated evidence magnitudes or disease probability. A bright region may involve background or staining. A smooth resized 7×7 map is not a precise cell boundary.

### 65. What is the difference between classification, localization and segmentation?

**Short:** Classification assigns an image label, localization identifies a region, and segmentation assigns pixel labels.

**Technical:** This project performs classification and displays attribution. It has no trained cell-localization/segmentation head or expert mask-based validation. Grad-CAM does not supply validated malignant-cell localization.

### 66. What does target-class selection change?

**Short:** The explained score, not the predicted class or probabilities.

**Technical:** `--target-class Benign` can explain an ALL-predicted image's alternative logit. In an error figure the default explains the model decision; it does not silently switch to the true label.

### 67. What do actual error examples show?

**Short:** Benign-059 is predicted ALL at 58.4051%; Pre-153 is predicted Benign at 58.6592%.

**Technical:** These are EfficientNet's selected FP/FN examples from actual predictions. Their peripheral/background responses should trigger cautious inspection, not a claim that heatmaps prove the cause or medical basis of the mistake.

### 68. Is confidence clinical certainty?

**Short:** No; it is the larger uncalibrated softmax score.

**Technical:** Softmax normalizes two logits to sum to one. Calibration and out-of-distribution reliability require separate studies. The model can assign confident scores to inappropriate inputs or errors.

### 69. How do you demonstrate inference?

**Short:** Use `python main.py predict --image PATH --gradcam`.

**Technical:** The command restores the saved checkpoint without an ImageNet download, reuses deterministic transforms, returns predictions and writes a unique output directory with original, heatmap, overlay, combined PNG and JSON. Without the flag, the original four-field JSON remains unchanged.

### 70. What is safe to rerun during a viva?

**Short:** Prediction and selected core unit tests; display saved figures.

**Technical:** Do not run prepare, train, evaluate or all merely to show existing results, because those can train or rewrite artifacts. The saved notebook has a prepare cell even when training flags are false; do not use Run All for a presentation.

### 71. How was implementation correctness checked?

**Short:** Twelve core tests plus artifact, prediction and numerical audits.

**Technical:** Tests cover checkpoint selection, CNN gradient flow, prediction invariance, real Benign/ALL attribution, numerical edge cases and hook cleanup. At the selected GAP/linear layer, an independent activation map from classifier weights matches Grad-CAM within tolerance. This validates implementation consistency, not clinical interpretability.

### 72. What would most improve scientific validity?

**Short:** Obtain patient IDs and test on independent patients and external data.

**Technical:** Follow with multi-seed/budget-controlled experiments, calibration and expert-guided explanation assessment. More training alone cannot fix unverified patient independence or establish clinical utility.

### 73. What must you never claim?

**Short:** Patient-level diagnostic accuracy, optimal CNN performance, calibrated risk or validated malignant-cell localization.

**Technical:** For the historical binary experiment, subtype prediction was absent. Do not claim a completed segmented-image comparison, repeated-seed superiority, a controlled latency benchmark or medically meaningful attention. None was established by the recorded experiments.

## Thirty-second opening

“I built a three-phase academic pipeline for Benign-versus-ALL microscopic-image classification, Grad-CAM attribution and custom-CNN comparison. Both models use the same seed-42 image-level split and validation-selected checkpoints. On 489 held-out images EfficientNet reaches 98.57% accuracy and 92% specificity, while the initial CNN reaches 89.98% and 36%. Both detect 413 of 414 ALL images, but they miss different images. Grad-CAM is integrated into the same CLI prediction forward pass. Patient separation is unverified, so I report image-level experiment results rather than clinical diagnostic performance.”
