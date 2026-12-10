> Historical Phase 1 teaching notes. The original binary architecture and numerical results below describe that experiment. For current Grad-CAM, CNN comparison and implemented hierarchical subtype classification, use [the current technical guide](14_HIERARCHICAL_CLASSIFICATION.md) and [versioned results](../report_assets_v2/FINAL_RESULTS.md). Statements about future work below are historical, not current completion status.

# Presentation cheat sheet — read immediately before the viva

## 30-second summary

“This is an **academic image-screening** experiment for classifying individual microscopic blood-smear images as Benign or ALL. I combined Early, Pre, and Pro into the ALL class, used ImageNet-pretrained EfficientNet-B0 with a new two-class head, and evaluated the best validation checkpoint on 489 held-out images. The result was **98.57% image-level accuracy** and **99.76% ALL recall**, with **one ALL false negative**. An upload interface with Grad-CAM and a simple-CNN comparison are future phases. The split is image-level, so I do not claim patient-level or clinical accuracy.”

## One-minute architecture explanation

```text
Original image folders
  → verify/map labels → fixed train/val/test CSV
  → RGB + 224×224 tensor + ImageNet normalization
  → torchvision EfficientNet-B0 pretrained features
  → replacement Linear(1280,2) head
  → two logits for Benign and ALL
  ├─ training: CrossEntropyLoss + AdamW; choose checkpoint by val loss
  └─ inference: softmax → class and confidence
```

Training alone adds mild random crop/flip/rotation. Test and one-image inference use deterministic preprocessing. The completed model ran on CPU. Grad-CAM and a UI are **not in this diagram as current code**.

## Numbers to memorize

| Item | Value |
|---|---|
| Dataset | 3,256 **Original** images; 504 Benign, 985 Early, 963 Pre, 804 Pro |
| Binary mapping | Benign→0; Early/Pre/Pro→1/ALL |
| Split | Image-level, stratified by source folder, seed 42; 2,279 train / 488 validation / 489 test |
| Preprocessing | RGB; training resize 240 then random crop 224, flip, ±10°; val/test direct resize 224; ImageNet normalization |
| Model | Torchvision EfficientNet-B0 with ImageNet `IMAGENET1K_V1` weights; frozen feature **parameters**, new `Linear(1280,2)` |
| Training | CPU; 3 epochs **completed**, batch 16, LR 0.001, unweighted CrossEntropyLoss, AdamW |
| Checkpoint | Lowest validation loss; best was epoch 3 (`models/best_efficientnet_b0.pth`) |
| Test | 98.57% accuracy; 98.57% ALL precision; **99.76% ALL recall**; 99.16% F1 |
| Confusion matrix | Actual rows / predicted columns, Benign then ALL: `[[69,6],[1,413]]` |

**Matrix in words:** 69 Benign correct (TN); 6 Benign flagged ALL (FP); **1 ALL missed as Benign (FN)**; 413 ALL correct (TP). The biggest limitation is no reliable patient IDs: images from the same patient may be in more than one split.

## Phase status

- **Phase 1 implemented:** binary training/evaluation, checkpoint, plots, notebook, CLI image inference.
- **Phase 2 planned:** image upload UI, confidence display, Grad-CAM overlay; React/Next.js + FastAPI is a possible design, not present code.
- **Phase 3 planned:** basic CNN trained from scratch on the **same manifest** and compared with EfficientNet on accuracy, ALL precision/recall/F1, and confusion matrix. Training time and size could also be compared; no baseline results exist.

## 20 high-probability viva answers in one line each

1. **What is the task?** Two-class classification of individual microscopic images: Benign or ALL.
2. **What is ALL?** A rapidly growing blood cancer involving excess immature lymphoblasts; our code does not diagnose it clinically.
3. **Why binary?** Phase 1 groups Early, Pre, and Pro under malignant/ALL rather than predicting subtypes.
4. **How many images?** 3,256 original images: 504 Benign and 2,752 ALL-labeled.
5. **What split?** 70/15/15 image-level, source-folder stratified, seed 42; 2,279/488/489 images.
6. **Patient-wise split?** No; patient IDs are unavailable, so possible patient leakage is the key limitation.
7. **Who preprocesses?** Our `src/dataset.py::get_transforms`, before EfficientNet sees the tensor.
8. **Why 224×224?** It is the configured input size for this B0 experiment; no size comparison was run.
9. **Why augment?** Mild random crop, flip, and rotation introduce training variation; val/test remain deterministic.
10. **Why EfficientNet-B0?** A compact pretrained CNN suited to this CPU-first transfer-learning baseline.
11. **What is transfer learning?** Reusing ImageNet-trained visual features with a newly trained two-class head.
12. **What was frozen?** `model.features` parameters; BatchNorm running statistics may still update in train mode.
13. **What learns?** The replacement final linear layer's weights and biases.
14. **What does the final layer output?** Two raw logits, one per class; not probabilities yet.
15. **Why CrossEntropyLoss?** It accepts two logits and integer class labels 0/1.
16. **Why AdamW?** It is the optimizer chosen to update trainable parameters; no optimizer comparison exists.
17. **How many epochs?** Three in the saved run; ten is only the current code default for a new run.
18. **How choose checkpoint?** Lowest validation loss, achieved at epoch 3.
19. **Why recall?** It measures detection among ALL-labeled images; one of 414 test ALL images was missed.
20. **What comes next?** Grad-CAM/upload interface, then a same-split custom-CNN comparison; neither exists yet.

## Live demo command

```powershell
cd "C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection"
.\.venv\Scripts\python.exe main.py predict --image "C:\Users\anand\Downloads\archive\Original\Benign\WBC-Benign-014.jpg"
```

This verified held-out Benign example currently returns `Benign` at about `0.9699` confidence. Open the [executed notebook](../notebooks/01_efficientnet_experiment.ipynb) for saved curves/matrix; do not live-retrain.

## Things I must NEVER incorrectly claim

- Do **not** call 98.57% clinical diagnostic accuracy or patient-level accuracy.
- Do **not** say the split was patient-wise; it was stratified **image-wise**.
- Do **not** say Grad-CAM, an upload app, FastAPI, React, or a custom CNN comparison is implemented.
- Do **not** say 10 epochs were completed; the saved run has **3**.
- Do **not** say the model predicts Early/Pre/Pro subtypes; it predicts only Benign/ALL.
- Do **not** call softmax confidence a calibrated disease probability.
- Do **not** say the full backbone was fine-tuned; its parameters were frozen for this run.
- Do **not** say GitHub contains the checkpoint or dataset; both are excluded/not committed.
