# Future scope, separated from current implementation

## Status at a glance

| Capability | Status in this repository |
|---|---|
| Binary original-image EfficientNet-B0 training, best checkpoint, held-out image test, plots, CLI inference | **Implemented (Phase 1)** |
| `src.model.unfreeze_last_blocks` helper and `FINE_TUNE_LEARNING_RATE` constant | **Code hooks exist; no fine-tuning run recorded** |
| Upload UI / frontend / API | **Not implemented** (`app/README.md` is only a note) |
| Grad-CAM heatmap | **Not implemented** |
| Simple CNN trained from scratch and comparative results | **Not implemented** |
| Patient-wise split, subtype prediction, segmented-image comparison, deployment | **Not implemented** |

## Phase 2 — proposed application and explainability

**Proposed user flow:** upload JPG/JPEG/PNG → validate/open image → call the existing `src.predict` inference logic → show Benign/ALL, both class scores, and the displayed confidence → generate a Grad-CAM overlay → display original and overlay together with the academic-use disclaimer. The existing `predict_image` function returns structured predictions, so it is the reusable starting point. It does not currently accept an in-memory upload or return a heatmap; those would require new code.

One possible architecture is **React/Next.js frontend → FastAPI backend → PyTorch model service**. The frontend could handle upload and presentation; FastAPI could validate the uploaded file, call model inference, and return the prediction and overlay. A simpler Streamlit prototype is also mentioned in the project's planning context. **No such service or frontend exists in the current repository**, and the exact framework has not been selected by code.

### Grad-CAM, conceptually

Grad-CAM (gradient-weighted class activation mapping) is a post-hoc visualization method. For a chosen class and chosen late convolutional feature layer, it uses the **gradient of that class score** with respect to the layer's feature maps to weight those maps. The weighted maps are combined, usually passed through a positive-value operation, resized to the image, and overlaid as a heatmap. A late convolutional layer is usually chosen because it retains some spatial layout while representing high-level features. The **exact EfficientNet target layer is not selected anywhere in this repository**; that is an implementation decision for Phase 2. See the original [Grad-CAM paper](https://arxiv.org/abs/1610.02391).

For microscopic imaging, an overlay could help inspect whether the model reacts to the cell region or to background, staining, scale bars, or artifacts. It is an aid for examining a prediction, **not proof that the prediction is correct, that the highlighted area is medically meaningful, or that the model reasons like a clinician**. A coarse heatmap may miss fine cell details; visual plausibility is not clinical validation. Phase 2 would need evaluation of heatmap behavior and careful wording.

## Phase 3 — proposed fair model comparison

Train a deliberately basic CNN **from scratch** as a baseline, then compare it with the saved EfficientNet-B0 result. A simple sequence of convolution, activation, and pooling blocks followed by a two-class head is a candidate design, but no architecture or weights exist in code yet.

Why compare? EfficientNet uses a large external pretraining corpus and more sophisticated blocks. A smaller custom CNN tests whether that added transfer-learning machinery actually helps on **this** dataset. A fair experiment should reuse `data/splits/image_splits.csv`, the same Benign/ALL mapping, the same test labels, and the same metric definitions. Compare accuracy, ALL precision, ALL recall, F1, and confusion matrices. Training time and parameter count/model size are useful additional comparisons, but the repository has **not recorded a CNN run or these comparison measurements**. Report the training hardware and choices when those measurements are made.

## Optional future improvements, not current claims

- **Fine-tune later EfficientNet blocks:** `unfreeze_last_blocks` exists, and a smaller rate `1e-5` is configured. An actual second-stage loop, results, and comparison have not been run.
- **Segmented-image comparison:** repeat the same question using the external `Segmented/` images, with a clearly controlled split and no mixing that would leak paired images.
- **Augmentation refinement:** test whether changes improve validation and independent test performance; avoid unrealistic morphology or color changes.
- **Patient-wise split:** obtain authoritative patient IDs and group all of each patient's images into one split. This is the priority for stronger generalization evidence.
- **Subtype classification:** a separate multiclass research question after the binary baseline; no subtype output currently exists.
- **Deployment and validation:** package a reproducible model artifact and API/UI, add input checks, monitor performance, and obtain external/patient-level evaluation. Clinical deployment would require substantially more evidence and governance than this academic prototype.
