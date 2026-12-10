> Historical Phase 1 teaching notes. The original binary architecture and numerical results below describe that experiment. For current Grad-CAM, CNN comparison and implemented hierarchical subtype classification, use [the current technical guide](14_HIERARCHICAL_CLASSIFICATION.md) and [versioned results](../report_assets_v2/FINAL_RESULTS.md). Statements about future work below are historical, not current completion status.

# Architecture and exact data flow

**Scope:** This traces the implemented Phase 1 CLI. The values below come from [`src/config.py`](../src/config.py), the source functions, the saved manifest, and the checkpoint. Code in this file is short *excerpts* for explanation; the linked source is authoritative.

## End-to-end diagram

```text
Original/Benign, Early, Pre, Pro images
  ↓ discover, verify, map folders to labels
CSV rows: path, source_class, label, split
  ↓ load each image on demand; RGB and transforms
Tensor [3, 224, 224] (float, normalized)
  ↓ DataLoader batches
Tensor [B, 3, 224, 224] + integer labels [B]
  ↓ torchvision EfficientNet-B0 pretrained feature extractor
Features → pooling / existing classifier dropout
  ↓ replacement Linear(1280, 2)
Two logits [B, 2] for Benign and ALL
  ├─ training: CrossEntropyLoss → backward → AdamW update
  └─ evaluation/inference: softmax → two probabilities
                               → predicted class + confidence
```

`B` is normally 16 and can be smaller in the final batch. The checkpoint's saved classifier weight shape is `(2, 1280)`. The model returns **logits**, not probabilities; softmax is applied only by evaluation/inference code. The test metric's positive class is ALL.

## Execution trace: 26 stages

| # | Stage: concept and why | Exact implementation and small code excerpt |
|---:|---|---|
| 1 | **Raw location.** Keep the downloaded data outside Git. | `src/config.py`: `DATASET_ROOT = Path(r"C:\Users\anand\Downloads\archive\Original")`. `Segmented` is unused. |
| 2 | **Scanning.** Find supported, readable files; reject missing class folders. | `src/dataset.py::discover_images`: `for path in sorted(class_dir.rglob("*"))`; suffixes are `.jpg`, `.jpeg`, `.png`; `Image.open(path).verify()` checks readability. |
| 3 | **Labels.** Define output names and numbers consistently. | `src/config.py`: `CLASS_NAMES = ("Benign", "ALL")`; `FOLDER_LABELS = {"Benign": 0, "Early": 1, "Pre": 1, "Pro": 1}`. |
| 4 | **Binary conversion.** Three malignant source folders become one task class. | `src/dataset.py::discover_images`: `rows.append({"path": ..., "source_class": folder, "label": label})`; `label` comes from `FOLDER_LABELS`. The source folder is preserved separately. |
| 5 | **Split.** Separate model fitting, checkpoint choice, and final measurement. | `src/dataset.py::create_splits`: two `train_test_split(...)` calls, both `stratify=...["source_class"]`, `random_state=42`; `save_splits` writes `data/splits/image_splits.csv`. This is image-level, not patient-level. |
| 6 | **Training transform.** Create modest input variation on the fly, potentially different each epoch. | `src/dataset.py::get_transforms(True)`: `Resize((240,240))`, `RandomResizedCrop(224, scale=(0.90,1.0))`, `RandomHorizontalFlip()`, `RandomRotation(10)`, `ToTensor()`, `Normalize(IMAGENET_MEAN, IMAGENET_STD)`. |
| 7 | **Validation/test transform.** Keep measurement deterministic; inference reuses it. | `src/dataset.py::get_transforms(False)`: `Resize((224,224))`, `ToTensor()`, ImageNet `Normalize(...)`. No random augmentation. |
| 8 | **Dataset/DataLoader.** Load only the image requested by an index and apply the split's transform. | `src/dataset.py::BloodCellDataset.__getitem__`: `self.transform(image.convert("RGB"))`; `create_dataloaders` builds one `DataLoader` per split. |
| 9 | **Batch.** Group tensors and targets for efficient optimization. | `src/dataset.py::create_dataloaders`: `batch_size=16`, `shuffle=(split == "train")`, `num_workers=0`. Each batch is `(images, labels, paths)`. |
| 10 | **Backbone loading.** Reuse an existing CNN architecture. | `src/model.py::create_efficientnet_b0`: `model = efficientnet_b0(weights=weights)`. The architecture comes from torchvision; it is not coded by hand here. |
| 11 | **Pretrained weights.** Start from ImageNet visual features rather than random feature weights. | `src/model.py`: `weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None`; `main.py::train` calls with `pretrained=True`. |
| 12 | **Freeze.** Prevent gradient updates to feature parameters in head training. | `src/model.py`: `for parameter in model.features.parameters(): parameter.requires_grad = not freeze_features`; `main.py::train` uses `freeze_features=True`. The full model is still set to train mode in `run_epoch`, so BatchNorm running statistics are not separately frozen. |
| 13 | **Replace classifier.** Turn the ImageNet classifier into a binary head. | `src/model.py`: `input_features = model.classifier[-1].in_features`; `model.classifier[-1] = nn.Linear(input_features, 2)`. Saved head weight is `(2,1280)`. |
| 14 | **Input shape.** Give the CNN three normalized RGB channels at its configured size. | `src/dataset.py::get_transforms`, `BloodCellDataset.__getitem__`: sample float tensor `[3,224,224]`; DataLoader produces `[B,3,224,224]`. `ToTensor()` converts pixel values to floating-point channel tensors. |
| 15 | **Output shape/type.** Produce two unnormalized class scores. | `src/train.py::run_epoch`: `logits = model(images)` gives floating-point tensor `[B,2]`; columns correspond to Benign and ALL. |
| 16 | **Loss.** Compare raw two-class logits against integer labels 0/1. | `src/train.py::fit`: `criterion = nn.CrossEntropyLoss()`. It is unweighted; no manually applied softmax precedes this loss. |
| 17 | **Optimizer.** Update only parameters that are allowed to learn. | `src/train.py::fit`: `torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate)`; the completed rate was 0.001. |
| 18 | **Forward pass.** Compute model scores from an image batch. | `src/train.py::run_epoch`: `logits = model(images)`. This invokes EfficientNet features and the replacement head. |
| 19 | **Loss calculation.** Obtain a scalar error for this batch. | `src/train.py::run_epoch`: `loss = criterion(logits, labels)`; the loss helps optimize the head and is aggregated by batch size for epoch logging. |
| 20 | **Backpropagation.** Calculate gradients for trainable parameters. | `src/train.py::run_epoch`: `optimizer.zero_grad(set_to_none=True)` followed by `loss.backward()` in training mode. |
| 21 | **Optimizer step.** Change the trainable classifier parameters using those gradients. | `src/train.py::run_epoch`: `optimizer.step()`. This is absent during validation. |
| 22 | **Validation.** Check performance on separate images after each epoch without updating weights. | `src/train.py::fit`: `val_result = run_epoch(model, loaders["val"], criterion, device)` passes no optimizer; `run_epoch` disables gradients and calls `model.train(False)`. |
| 23 | **Best checkpoint.** Retain the epoch with the smallest validation loss, rather than merely the last epoch. | `src/train.py::fit`: `if row["val_loss"] < best_loss: torch.save({...}, checkpoint_path)`. The saved file records epoch 3. Early stopping is possible after four stale epochs but did not trigger in this 3-epoch run. |
| 24 | **Test.** Load that saved checkpoint and use only rows labeled `test`. | `main.py::evaluate` → `src/predict.py::load_model` → `src/evaluate.py::collect_predictions(model, loaders["test"], device)` → `compute_metrics`. Test images do not select the checkpoint. |
| 25 | **Probability/confidence.** Convert test or single-image logits into relative class scores for display. | `src/evaluate.py::collect_predictions`: `torch.softmax(model(...), dim=1)`; `src/predict.py::predict_image` does the same. Confidence is the larger of two softmax scores. It is **not calibrated clinical probability**. |
| 26 | **Final label.** Choose the larger score and map its index to a name. | Test: `np.argmax(probs)` in `collect_predictions`. Single image: `label = int(probabilities[1] > probabilities[0])` and `CLASS_NAMES[label]` in `predict_image`; ties go to Benign. |

## Critical code path in four short excerpts

```python
# src/dataset.py — on-demand image preparation
with Image.open(row["path"]) as image:
    tensor = self.transform(image.convert("RGB"))
return tensor, int(row["label"]), str(row["path"])
```

```python
# src/model.py — reuse ImageNet backbone; replace only the final Linear layer
model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
for parameter in model.features.parameters():
    parameter.requires_grad = False
model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
```

```python
# src/train.py — the training-only update sequence
optimizer.zero_grad(set_to_none=True)
logits = model(images)
loss = criterion(logits, labels)
loss.backward()
optimizer.step()
```

```python
# src/predict.py — inference converts logits only after the model call
probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
label = int(probabilities[1] > probabilities[0])
```

## EfficientNet-B0 at presentation level

- It is a **convolutional neural network (CNN)**. Convolutional filters detect patterns across local image regions; deeper layers combine simpler visual patterns into richer features. A classifier uses those features to score classes.
- Its central **MBConv** (mobile inverted bottleneck convolution) blocks expand channels, apply a computationally cheaper **depthwise convolution** per channel, then project channels back. This supports a favorable accuracy/computation trade-off.
- **Squeeze-and-excitation** within the blocks uses a summary of feature channels to reweight them, helping the network emphasize useful channels.
- EfficientNet's **compound scaling** is a family-design method balancing network depth, width, and image resolution. **B0 is the baseline/small member** of that family; this repository uses the pretrained B0 as supplied by torchvision and does not run the scaling search itself. This makes it a practical CPU-first transfer-learning choice, not a guarantee of fastest speed on every machine.

These architecture concepts come from the original [EfficientNet paper](https://proceedings.mlr.press/v97/tan19a/tan19a.pdf). The repository only calls torchvision's implementation in `src/model.py`.
