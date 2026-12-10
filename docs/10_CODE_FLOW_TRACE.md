> Historical Phase 1 teaching notes. The original binary architecture and numerical results below describe that experiment. For current Grad-CAM, CNN comparison and implemented hierarchical subtype classification, use [the current technical guide](14_HIERARCHICAL_CLASSIFICATION.md) and [versioned results](../report_assets_v2/FINAL_RESULTS.md). Statements about future work below are historical, not current completion status.

# Code flow trace: one train image and one test image

This trace names **real paths from the saved split manifest**. Shape statements follow the implemented transforms and model head. Exact random augmentation choices, intermediate feature values, logits, loss contributions, and gradients for a particular training pass were **not logged** and must not be invented.

## Training sample: `WBC-Benign-001.jpg`

The manifest row is:

```text
path=C:\Users\anand\Downloads\archive\Original\Benign\WBC-Benign-001.jpg
source_class=Benign, label=0, split=train
```

1. **Discover and label.** [`src/dataset.py::discover_images`](../src/dataset.py) scans `Original/Benign` and applies `src.config.FOLDER_LABELS["Benign"] == 0`. [`create_splits`](../src/dataset.py) assigned this file to `train` in the saved seed-42 manifest. These are image rows, not patient records.
2. **Load on demand.** `create_dataloaders` makes a `BloodCellDataset` for `split == "train"`. In `__getitem__`, Pillow opens the JPEG, `convert("RGB")` produces three color channels, and `get_transforms(True)` is called. No preprocessed copy is saved.
3. **Transform.** The pipeline resizes to 240×240, randomly crops to 224×224 with scale 0.90–1.0, may flip horizontally, rotates within ±10°, converts to a floating-point tensor, and normalizes with ImageNet mean/std. The resulting sample tensor shape is **`[3,224,224]`**; its actual random crop/flip/angle for the completed run cannot be recovered from the saved artifacts.
4. **Batch.** The train DataLoader shuffles indices and groups up to 16 samples. A normal batch is image tensor **`[16,3,224,224]`**, integer-label tensor **`[16]`**, and 16 path strings. The final batch may be smaller. The exact other images grouped with this sample were not logged.
5. **Model.** [`main.py::train`](../main.py) called `create_efficientnet_b0(pretrained=True, freeze_features=True)` and moved it to CPU. ImageNet-pretrained `model.features` parameters are non-trainable. The replacement `classifier[-1] = Linear(1280,2)` is trainable.
6. **Forward/logits.** [`src/train.py::run_epoch`](../src/train.py) calls `logits = model(images)`. For a normal 16-image batch, logits have shape **`[16,2]`**. This sample's row contains a Benign score and an ALL score; the exact two numbers were not stored.
7. **Loss.** The target for this sample is **0**. `criterion(logits, labels)` applies unweighted `CrossEntropyLoss` over the whole batch, yielding one scalar batch loss. Its specific per-image contribution was not logged.
8. **Gradients/update.** In training mode, `optimizer.zero_grad(set_to_none=True)` clears old gradients, `loss.backward()` computes new gradients for trainable parameters, and `optimizer.step()` updates the classifier with AdamW at learning rate **0.001**. The sample-specific gradient and parameter change are not available in results.
9. **Epoch/validation.** The code accumulates mean training loss/accuracy, then checks a separate validation loader without optimizer steps. At the end of the completed third epoch, its lower validation loss caused a checkpoint save. This training sample does **not** individually determine checkpoint selection.

Compact trace:

```text
Original/Benign/WBC-Benign-001.jpg
  → label 0; train manifest row
  → Pillow RGB + stochastic train transform
  → float tensor [3,224,224]
  → shuffled batch [B,3,224,224], labels [B]
  → EfficientNet-B0 + Linear(1280,2)
  → logits [B,2]
  → CrossEntropyLoss(logits, labels)
  → backward gradients → AdamW classifier update
```

**Nuance:** frozen feature *parameters* do not receive optimizer updates, but [`run_epoch`](../src/train.py) puts the whole model into train mode; the code does not separately lock BatchNorm running statistics. Do not describe the feature extractor as entirely immutable in every internal state.

## Held-out test image: `WBC-Benign-014.jpg`

The saved manifest identifies `C:\Users\anand\Downloads\archive\Original\Benign\WBC-Benign-014.jpg` as `source_class=Benign`, `label=0`, `split=test`. It was **not** used to update model weights or choose the checkpoint.

### Dataset-wide evaluation path

1. [`main.py::evaluate`](../main.py) loads the saved split CSV and the epoch-3 checkpoint via [`src.predict.load_model`](../src/predict.py).
2. `create_dataloaders` selects `split == "test"`. `BloodCellDataset.__getitem__` opens this image as RGB and applies **deterministic** `get_transforms(False)`: resize 224×224, tensor, ImageNet normalization. Sample shape is `[3,224,224]`.
3. The test DataLoader makes batches up to 16. [`src.evaluate.collect_predictions`](../src/evaluate.py) sets evaluation mode and disables gradients, calls the model, applies `torch.softmax(..., dim=1)`, and records actual/predicted labels and confidence for each image.
4. `compute_metrics` aggregates all 489 test predictions into the saved accuracy, ALL precision/recall/F1, and confusion matrix. Per-image test logits/probabilities were **not persisted as a CSV or JSON**; only the aggregate metrics and selected sample-prediction PNG were saved.

### One-image CLI path and observed values

```powershell
.\.venv\Scripts\python.exe main.py predict --image "C:\Users\anand\Downloads\archive\Original\Benign\WBC-Benign-014.jpg"
```

[`src.predict.predict_image`](../src/predict.py) loads the same checkpoint, applies the deterministic transform, adds a batch dimension (`[1,3,224,224]`), runs the model with gradients disabled, and softmaxes the two logits. This *observed* CLI invocation returned:

```json
{
  "predicted_class": "Benign",
  "predicted_label": 0,
  "confidence": 0.9698814153671265,
  "probabilities": {
    "Benign": 0.9698814153671265,
    "ALL": 0.03011859394609928
  }
}
```

Thus the observed predicted label matches this image's saved dataset label. Its exact **logits** were not printed or saved, so they are not stated here. The reported confidence is the larger softmax score for this image, not calibrated clinical certainty.

```text
Original/Benign/WBC-Benign-014.jpg (saved test label 0)
  → Pillow RGB + deterministic test transform
  → float tensor [3,224,224] → single-image batch [1,3,224,224]
  → saved EfficientNet-B0 + binary head
  → two unrecorded logits [1,2]
  → softmax: Benign≈0.969881, ALL≈0.030119
  → predicted label 0 / Benign, confidence≈0.969881
```
