# Implemented hierarchical architecture

The original three-phase architectures are retained as historical figures. New diagrams below describe the implemented extension. Matplotlib exports are companion workflow illustrations, not native Mermaid renders.

## Complete hierarchical system

```mermaid
flowchart TD
  n0["Original images"]
  n1["Immutable image-level manifest"]
  n2["Binary stage preserved / subtype ALL-only training"]
  n3["Validation-selected subtype model"]
  n4["Hard-gated CLI inference"]
  n5["Saved subtype and hierarchical evaluation"]
  n6["Academic evidence v2"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6

```

![Complete hierarchical system](figures/architecture_10_hierarchical_system.png)

## Hard-gated inference

```mermaid
flowchart TD
  A["RGB; preprocess once"] --> B["Binary EfficientNet"]
  B --> C{"Benign or ALL?"}
  C -->|Benign| D["Final Benign; skip subtype"]
  C -->|ALL| E["Subtype EfficientNet"]
  E --> F["Early / Pre / Pro argmax"]
  B --> G["Binary Grad-CAM"]
  E --> H["Subtype Grad-CAM"]

```

![Hard-gated inference](figures/architecture_11_hierarchical_inference.png)

## Subtype EfficientNet-B0

```mermaid
flowchart TD
  n0["N x 3 x 224 x 224"]
  n1["ImageNet EfficientNet-B0 features"]
  n2["N x 1280 x 7 x 7 at features.8"]
  n3["Adaptive average pool -> N x 1280"]
  n4["Dropout 0.2 -> Linear(1280,3)"]
  n5["Early / Pre / Pro logits"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5

```

![Subtype EfficientNet-B0](figures/architecture_12_subtype_architecture.png)

## Validation-only bounded training

```mermaid
flowchart TD
  n0["1926 train / 412 validation; no test iteration"]
  n1["Initial 3 head epochs"]
  n2["Continue to max 10 head epochs; patience 3"]
  n3["Fine-tune features.7/.8; max 5 epochs; LR 1e-5"]
  n4["Lowest validation loss across phase checkpoints"]
  n5["Freeze selection hash before test"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5

```

![Validation-only bounded training](figures/architecture_13_subtype_training.png)

## Known-ALL evaluation

```mermaid
flowchart TD
  n0["414 ground-truth ALL test images"]
  n1["Selected subtype checkpoint"]
  n2["Ordered Early / Pre / Pro scores"]
  n3["3 x 3 matrix and per-class / macro / weighted metrics"]
  n0 --> n1
  n1 --> n2
  n2 --> n3

```

![Known-ALL evaluation](figures/architecture_14_subtype_evaluation.png)

## End-to-end evaluation

```mermaid
flowchart TD
  n0["489 existing test images"]
  n1["Preserved binary model"]
  n2["Stage 2 on predicted ALL tensors only"]
  n3["Benign / Early / Pre / Pro final labels"]
  n4["4 x 4 matrix and routing error attribution"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4

```

![End-to-end evaluation](figures/architecture_15_hierarchical_evaluation.png)

## Paired model attribution

```mermaid
flowchart TD
  n0["One preprocessed image"]
  n1["Stage-specific forward activation at features.8"]
  n2["Selected class-logit gradient; input requires_grad"]
  n3["Spatially averaged channel weights"]
  n4["ReLU / zero-safe normalization / resize"]
  n5["Separate binary and conditional subtype overlays; finally remove hooks"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5

```

![Paired model attribution](figures/architecture_16_paired_gradcam.png)

## Stage-wise error accounting

```mermaid
flowchart TD
  n0["Benign truth / ALL truth"]
  n1["Stage 1 FP or FN -> irreversible gate error"]
  n2["Correct ALL route -> subtype correct or incorrect"]
  n3["Correct final = correct Benign + correct routed subtype"]
  n4["Mutually exclusive counts sum to 489"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4

```

![Stage-wise error accounting](figures/architecture_17_error_propagation.png)

## Subtype labels without resplitting

```mermaid
flowchart TD
  n0["Read original path / source_class / label / split"]
  n1["Validate binary mapping and exact membership"]
  n2["Filter label == ALL; copy DataFrame"]
  n3["Early=0 / Pre=1 / Pro=2"]
  n4["Reuse existing transforms, Dataset and DataLoaders"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4

```

![Subtype labels without resplitting](figures/architecture_18_dataset_projection.png)
