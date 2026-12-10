> Historical Phase 1 teaching notes. The original binary architecture and numerical results below describe that experiment. For current Grad-CAM, CNN comparison and implemented hierarchical subtype classification, use [the current technical guide](14_HIERARCHICAL_CLASSIFICATION.md) and [versioned results](../report_assets_v2/FINAL_RESULTS.md). Statements about future work below are historical, not current completion status.

# Training explained using this run

## Verified configuration

| Item | Saved run | Where verified |
|---|---|---|
| Dataset | `Original/` images; 2,279 train and 488 validation | [`src/config.py`](../src/config.py), [`data/splits/image_splits.csv`](../data/splits/image_splits.csv) |
| Model | torchvision `efficientnet_b0`, `IMAGENET1K_V1` weights | [`src/model.py`](../src/model.py), [`main.py`](../main.py) |
| Output classes | 2 logits: Benign (0), ALL (1) | `src/config.py`, `src/model.py`; saved classifier weight shape `(2,1280)` |
| Input | RGB, transformed to 224×224 | [`src/dataset.py`](../src/dataset.py) |
| Batch size | 16 | [`outputs/metrics/training_history.json`](../outputs/metrics/training_history.json) |
| Epochs completed | **3** | Training history and checkpoint epoch 3 |
| Code default epochs | **10** for a new command without `--epochs` | `src/config.py::NUM_EPOCHS` and `main.py` argument default |
| Learning rate used | **0.001** | Training history and `src/config.py::LEARNING_RATE` |
| Future fine-tune rate | 0.00001 is defined, **not used** | `src/config.py::FINE_TUNE_LEARNING_RATE` |
| Optimizer | AdamW, only parameters where `requires_grad=True` | [`src/train.py::fit`](../src/train.py) |
| Loss | Unweighted `CrossEntropyLoss` | `src/train.py::fit` |
| Seed | 42 for Python, NumPy, PyTorch; also used for split | `src/utils.py::seed_everything`, `src/dataset.py::create_splits` |
| Device | CPU in the completed output | `src/utils.py::get_device` and executed notebook output |
| Workers | 0 | `src/config.py::NUM_WORKERS` |
| Frozen | `model.features` **parameters** | `src/model.py::create_efficientnet_b0` |
| Trainable | replacement classifier `Linear(1280,2)` parameters | `src/model.py`, `src/train.py` optimizer filter |

The run's recorded epoch durations were 68.5, 65.8, and 67.1 seconds. These are log values for that run, not a guaranteed runtime on another machine. The fixed seed improves reproducibility, but this code does not turn on every PyTorch deterministic-algorithm setting.

## What happens during one epoch

An **epoch** is one pass over all training images; three epochs mean the training set was traversed three times. A **batch** is a smaller group processed together: normally 16 images, with the final batch possibly smaller. `DataLoader` shuffles training samples and returns `(images, labels, paths)`; validation and test loaders are not shuffled.

For each training batch, [`run_epoch`](../src/train.py) moves tensors to the selected device, zeros old optimizer gradients, and calls `model(images)`. This **forward propagation** produces two raw scores, called **logits**, per image. They are not yet probabilities. `CrossEntropyLoss(logits, labels)` measures how poorly the scores match integer target labels, internally handling the normalization needed for the loss. It is **not** passed a manual softmax result.

Then `loss.backward()` computes **gradients**: how changing each trainable parameter would change the loss. `optimizer.step()` applies AdamW's parameter update using those gradients and the **learning rate**, 0.001, which controls update size. `optimizer.zero_grad(set_to_none=True)` before the next forward pass avoids accumulating the previous batch's gradients. The `model.features` parameters have `requires_grad=False`, so the optimizer does not update their weights.

### If most of EfficientNet is frozen, what exactly learns?

The replacement final `Linear(1280,2)` classifier's **weights and biases** learn how to combine pretrained image features into two class scores. Torchvision's classifier dropout remains in the architecture but has no learnable parameters. A nuance for a precise viva answer: [`run_epoch`](../src/train.py) calls `model.train(True)` for training, and the code does not force frozen feature modules into evaluation mode. Thus BatchNorm **running statistics** inside the feature extractor may update during training even though feature **parameters** are frozen. Say “feature-layer parameters were frozen,” not “every internal feature value was completely unchanged.”

## Validation and checkpointing

After each epoch, the code calls `run_epoch` on the 488 validation images **without an optimizer**. This sets evaluation mode, disables gradients, and performs no weight update. Training loss/accuracy and validation loss/accuracy are recorded separately.

[`fit`](../src/train.py) saves a checkpoint when validation loss becomes strictly lower than all prior epochs. Lower validation loss is the actual **selection rule**, even if another epoch hypothetically had a higher validation accuracy. Validation approximates how the model performs on images not used for gradient updates and gives a way to choose a checkpoint without inspecting test-set performance. The saved checkpoint was epoch 3, validation loss **0.0820**, accuracy **98.36%**. The code also allows early stopping after four consecutive epochs without improvement; the three-epoch saved run did not reach that condition.

**Overfitting** means learning training-specific patterns that do not generalize. Diverging train/validation trends can be one warning sign, but no single curve proves its absence. Here both training and validation loss fell over the recorded three epochs. A separate concern remains: unknown patient identities can make image-level validation/test performance look better than performance on unseen patients.

## Why transfer learning here?

The dataset has 3,256 images, far fewer than a typical large image-recognition pretraining corpus. Reusing ImageNet-trained visual filters gives the model a starting representation; only a small head must be optimized in the initial experiment. This reduces the amount of training compared with learning the full CNN from random weights and is practical on the available CPU. ImageNet images differ from blood-smear images, so this is a **hypothesis tested by the experiment**, not proof that all pretrained features are medically relevant. Phase 3 plans a from-scratch CNN baseline to test the benefit more fairly.

## Why validation accuracy may exceed training accuracy

The logged final values were **96.45% training** and **98.36% validation**. That ordering is possible because training uses random crops/flips/rotations and train mode (including classifier dropout), while validation has deterministic preprocessing and evaluation mode. Also, the two splits contain different images. These are plausible mechanisms in this code; the repository does **not** establish one unique cause. It is not, by itself, proof of either data leakage or perfect generalization.
