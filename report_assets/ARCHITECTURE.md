# Implemented architecture and methodology

These nine graphs describe the actual completed ML pipeline. Tensor dimensions were observed with forward hooks during the audit. The static vector/Matplotlib exports use the same graph definitions as the Mermaid sources. Native Mermaid rendering was not available locally.

## 1. Complete project architecture

```mermaid
flowchart TD
    N0_0["Original images<br/>Benign / Early / Pre / Pro"]
    N1_0["Fixed image manifest<br/>2279 train / 488 val / 489 test"]
    N2_0["EfficientNet-B0<br/>ImageNet + two-class head"]
    N2_1["Custom CNN<br/>random initialization"]
    N3_0["Train on training split<br/>select by validation loss"]
    N4_0["Held-out evaluation<br/>metrics + per-image predictions"]
    N5_0["Comparative analysis<br/>counts, metrics, curves"]
    N6_0["EfficientNet CLI prediction<br/>optional Grad-CAM artifacts"]
    N0_0 --> N1_0
    N1_0 --> N2_0
    N1_0 --> N2_1
    N2_0 --> N3_0
    N2_1 --> N3_0
    N3_0 --> N4_0
    N4_0 --> N5_0
    N3_0 --> N6_0
```

Export: [PNG](figures/architecture_01_end_to_end.png) · [SVG](figures/architecture_01_end_to_end.svg)

## 2. Dataset and preprocessing

```mermaid
flowchart TD
    N0_0["Original directory<br/>exclude Segmented"]
    N1_0["Verify readable images<br/>preserve source_class"]
    N2_0["Benign = 0<br/>Early / Pre / Pro = ALL = 1"]
    N3_0["Existing seed-42 manifest<br/>source-stratified image split"]
    N4_0["Training: RGB + resize 240<br/>crop 224 / flip / rotate"]
    N4_1["Validation and test: RGB<br/>resize directly to 224"]
    N5_0["ToTensor + ImageNet normalization<br/>CHW float32 [3,224,224]"]
    N6_0["DataLoaders: batch 16<br/>training shuffle; workers 0"]
    N0_0 --> N1_0
    N1_0 --> N2_0
    N2_0 --> N3_0
    N3_0 --> N4_0
    N3_0 --> N4_1
    N4_0 --> N5_0
    N4_1 --> N5_0
    N5_0 --> N6_0
```

Export: [PNG](figures/architecture_02_dataset.png) · [SVG](figures/architecture_02_dataset.svg)

## 3. EfficientNet-B0 transfer learning

```mermaid
flowchart TD
    N0_0["Normalized RGB batch<br/>[B,3,224,224]"]
    N1_0["Torchvision EfficientNet-B0<br/>ImageNet IMAGENET1K_V1"]
    N2_0["Frozen feature parameters<br/>MBConv / depthwise / SE"]
    N3_0["Final features.8 block<br/>[B,1280,7,7]"]
    N4_0["Adaptive average pooling<br/>[B,1280,1,1] -> flatten"]
    N5_0["Dropout 0.2 + Linear(1280,2)<br/>2,562 trainable parameters"]
    N6_0["Two logits [B,2]<br/>Benign / ALL"]
    N0_0 --> N1_0
    N1_0 --> N2_0
    N2_0 --> N3_0
    N3_0 --> N4_0
    N4_0 --> N5_0
    N5_0 --> N6_0
```

Export: [PNG](figures/architecture_03_efficientnet.png) · [SVG](figures/architecture_03_efficientnet.svg)

## 4. Custom CNN verified tensor dimensions

```mermaid
flowchart TD
    N0_0["Input<br/>[B,3,224,224]"]
    N1_0["Conv3x3 3->16 + ReLU<br/>[B,16,224,224]"]
    N2_0["MaxPool2<br/>[B,16,112,112]"]
    N3_0["Conv3x3 16->32 + ReLU<br/>then pool: [B,32,56,56]"]
    N4_0["Conv3x3 32->64 + ReLU<br/>then pool: [B,64,28,28]"]
    N5_0["AdaptiveAvgPool 1 + flatten<br/>[B,64]"]
    N6_0["Linear(64,2)<br/>[B,2] logits; 23,714 parameters"]
    N0_0 --> N1_0
    N1_0 --> N2_0
    N2_0 --> N3_0
    N3_0 --> N4_0
    N4_0 --> N5_0
    N5_0 --> N6_0
```

Export: [PNG](figures/architecture_04_cnn.png) · [SVG](figures/architecture_04_cnn.svg)

## 5. Training and validation workflow

```mermaid
flowchart TD
    N0_0["Seed Python / NumPy / Torch<br/>42; load unchanged manifest"]
    N1_0["Create model and AdamW<br/>LR 0.001; batch 16"]
    N2_0["Training batches<br/>forward -> cross-entropy"]
    N3_0["zero_grad -> backward<br/>optimizer.step"]
    N4_0["Validation pass after epoch<br/>eval mode; no weight update"]
    N5_0["If validation loss improves<br/>save selected checkpoint"]
    N6_0["Record history and time<br/>repeat requested epochs"]
    N7_0["Test is not used for<br/>checkpoint selection"]
    N0_0 --> N1_0
    N1_0 --> N2_0
    N2_0 --> N3_0
    N3_0 --> N4_0
    N4_0 --> N5_0
    N5_0 --> N6_0
    N6_0 --> N7_0
```

Export: [PNG](figures/architecture_05_training.png) · [SVG](figures/architecture_05_training.svg)

## 6. Held-out evaluation workflow

```mermaid
flowchart TD
    N0_0["Load selected checkpoint<br/>epoch 3 for both runs"]
    N1_0["Only test manifest rows<br/>489 images; fixed transforms"]
    N2_0["model.eval + inference_mode<br/>forward logits -> softmax"]
    N3_0["Record path, actual label<br/>prediction and both scores"]
    N4_0["Confusion matrix<br/>[[TN,FP],[FN,TP]]"]
    N5_0["Accuracy / precision / recall / F1<br/>specificity / balanced accuracy"]
    N6_0["Persist separate model artifacts<br/>no checkpoint changes"]
    N0_0 --> N1_0
    N1_0 --> N2_0
    N2_0 --> N3_0
    N3_0 --> N4_0
    N4_0 --> N5_0
    N5_0 --> N6_0
```

Export: [PNG](figures/architecture_06_evaluation.png) · [SVG](figures/architecture_06_evaluation.svg)

## 7. Native PyTorch Grad-CAM computation

```mermaid
flowchart TD
    N0_0["Eval model + normalized image<br/>input requires_grad=True"]
    N1_0["Forward hook on features.8<br/>activation [1,1280,7,7]"]
    N2_0["One forward -> two logits<br/>choose predicted or explicit class"]
    N3_0["autograd.grad(class logit, A)<br/>no optimizer or parameter update"]
    N4_0["Spatial mean of gradients<br/>channel weights alpha_k"]
    N5_0["ReLU(sum alpha_k * A_k)<br/>zero-safe normalization"]
    N6_0["Bilinear resize to original size<br/>inferno heatmap + RGB overlay"]
    N7_0["finally: remove hook<br/>return detached data"]
    N0_0 --> N1_0
    N1_0 --> N2_0
    N2_0 --> N3_0
    N3_0 --> N4_0
    N4_0 --> N5_0
    N5_0 --> N6_0
    N6_0 --> N7_0
```

Export: [PNG](figures/architecture_07_gradcam.png) · [SVG](figures/architecture_07_gradcam.svg)

## 8. Unified CLI inference and explainability

```mermaid
flowchart TD
    N0_0["main.py predict --image PATH<br/>optional --gradcam / --target-class"]
    N1_0["load_model: restore checkpoint<br/>pretrained=False; eval mode"]
    N2_0["infer_image: PIL RGB +<br/>shared deterministic transform"]
    N3_0["Plain inference<br/>original four-field JSON"]
    N3_1["Grad-CAM enabled<br/>one forward + class gradient"]
    N4_0["Predicted label / confidence<br/>both class probabilities"]
    N5_0["Optional unique output directory<br/>original / heatmap / overlay"]
    N6_0["visualization.png + prediction.json<br/>--show uses Windows PNG viewer"]
    N0_0 --> N1_0
    N1_0 --> N2_0
    N2_0 --> N3_0
    N2_0 --> N3_1
    N3_0 --> N4_0
    N3_1 --> N4_0
    N3_1 --> N5_0
    N5_0 --> N6_0
```

Export: [PNG](figures/architecture_08_cli.png) · [SVG](figures/architecture_08_cli.svg)

## 9. Comparative model evaluation

```mermaid
flowchart TD
    N0_0["Same saved test manifest<br/>Benign 75 / ALL 414"]
    N1_0["EfficientNet saved predictions<br/>[[69,6],[1,413]]"]
    N1_1["CNN saved predictions<br/>[[27,48],[1,413]]"]
    N2_0["Check path and truth alignment<br/>489 one-to-one records"]
    N3_0["Compare actual metrics<br/>ALL positive + Benign specificity"]
    N4_0["Paired correctness counts<br/>439 both correct / 6 both wrong"]
    N5_0["Record budget and provenance<br/>pretraining / parameters / time"]
    N6_0["Descriptive comparison<br/>no causal or clinical superiority claim"]
    N0_0 --> N1_0
    N0_0 --> N1_1
    N1_0 --> N2_0
    N1_1 --> N2_0
    N2_0 --> N3_0
    N3_0 --> N4_0
    N4_0 --> N5_0
    N5_0 --> N6_0
```

Export: [PNG](figures/architecture_09_comparison.png) · [SVG](figures/architecture_09_comparison.svg)

The training workflow has early stopping patience 4 in code; neither three-epoch run reached it. EfficientNet BatchNorm running statistics were not separately fixed during head training. The comparison graph is descriptive; it does not imply inferential significance or patient independence.
