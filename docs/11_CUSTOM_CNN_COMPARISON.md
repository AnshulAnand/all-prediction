# Phase 3: custom CNN and comparative evaluation

The baseline is `src.model.CustomCNN`: three 3x3 convolutions with padding 1
(3→16→32→64), each followed by ReLU and 2x2 max pooling, then adaptive average
pooling to 1x1 and a Linear(64,2) classifier. All weights start randomly and all
parameters are trainable. It uses no pretrained model, BatchNorm, or dropout.

The CLI implementation is `src/baseline.py`. It reuses `create_dataloaders`,
`get_transforms`, `fit`, `collect_predictions`, and `compute_metrics`. The saved
manifest is loaded and checked, never regenerated. Training uses only train and
validation batches; the lowest validation loss selects the checkpoint. Test
evaluation is a separate command after training. The manifest SHA-256 is stored
in the CNN checkpoint, history and metrics and checked before evaluation.

## Commands used for the initial experiment

From the project root in PowerShell:

```powershell
.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.venv\Scripts\python.exe -B main.py train-cnn --epochs 3 --batch-size 16 --learning-rate 0.001
.venv\Scripts\python.exe -B main.py evaluate-cnn --batch-size 16
.venv\Scripts\python.exe -B main.py compare
```

`train-cnn` defaults to three epochs; `--epochs` permits another budget. For a
later experiment use `--run-dir outputs/custom_cnn_run2` for both training and
evaluation, and pass it to `compare` together with a new `--comparison-dir`.
Nonempty training/comparison destinations and repeated CNN evaluations are
refused to avoid silently replacing results. No Phase 1 CLI command is needed.

## Controlled settings and differences

| Setting | Saved EfficientNet-B0 | Custom CNN |
|---|---|---|
| Input/split | Original images, existing seed-42 manifest | Same manifest and loader functions |
| Preprocessing | RGB, 224x224, ImageNet normalization | Identical, including train-only augmentation |
| Pretraining | ImageNet IMAGENET1K_V1 | None |
| Updated parameters | Two-class linear head | All CNN parameters |
| Batch/loss/optimizer | 16, unweighted cross entropy, AdamW, LR 0.001 | Same initial settings |
| Training budget | Three recorded epochs | Three requested epochs; actual history saved |
| Checkpoint selection | Lowest validation loss | Same `fit` selection rule |
| Hardware | CPU per saved notebook; CPU model and threads not recorded | Available device, CPU identity, threads and software recorded in history |
| Windows loader workers | 0 | 0 |

The feature parameters in EfficientNet were frozen, but its BatchNorm running
statistics could update in train mode. The CNN trains its complete model. Equal
epochs do not imply equal compute or equal prior information: EfficientNet had
external pretraining, and a from-scratch CNN may require a different budget.

Training time is the sum of recorded train-plus-validation epoch durations.
CNN fit wall time is also saved separately and includes checkpoint saves.
EfficientNet timing comes from the historical run, so it is not a controlled
same-session speed benchmark. Checkpoint size is the actual serialized file size,
including optimizer state and metadata; it is not a model-only memory estimate.
Parameter counts describe the architectures and which parameters were trainable
during their respective training regimes.

## Metrics and artifacts

ALL is positive. Specificity is TN/(TN+FP), and balanced accuracy is the mean of
ALL recall and specificity. Extra EfficientNet metrics are derived from its saved
actual confusion matrix `[[69,6],[1,413]]`; EfficientNet is not retrained or
reevaluated. Its historical manifest hash was not recorded. The preserved local
manifest, matching class supports and documented Phase 1 provenance underpin the
comparison; an old cryptographic binding cannot be reconstructed after the fact.

CNN artifacts in `outputs/custom_cnn/`:

- `best_custom_cnn.pth`: best validation checkpoint, optimizer state, run metadata.
- `training_history.json`: settings, hardware/software, three epoch rows and time.
- `test_metrics.json`: measured test metrics, checkpoint hash/size and parameters.
- `test_predictions.csv`: all held-out paths, labels, predictions and class scores.
- `plots/training_loss.png`, `plots/training_accuracy.png`.
- `plots/confusion_matrix.png`, `plots/sample_predictions.png`.

Comparison artifacts in `outputs/comparison/`:

- `model_comparison.csv`, `model_comparison.json`: full precision results and caveats.
- `metric_comparison.png`: six test metrics on a shared percentage scale.
- `confusion_matrices.png`: common color scale, actual rows and predicted columns.
- `training_curves.png`: recorded train/validation loss and accuracy for both runs.
- `phase1_preservation.json`: before/after hashes of all pre-existing artifacts.

`notebooks/02_custom_cnn_comparison.ipynb` is a separate executed, read-only
experiment record. Its cells load saved JSON/CSV/figures without preparing splits,
training or evaluating. Phase 1's notebook and embedded outputs remain unchanged.

## Experimental limitations

These are individual-image dataset results for an academic screening prototype.
Sequential filenames do not establish patient identity; related images may cross
splits. The dataset is imbalanced, there is no external/patient-separated test,
and one seed with a short initial training budget does not establish statistical
superiority. Softmax scores are uncalibrated. No clinical diagnosis claim follows.
The held-out test is evaluated after validation selection and must not guide
further tuning. Any later model changes should be justified on validation data.

## Measured initial result (2026-12-08)

| Measure | EfficientNet-B0 (saved Phase 1) | Custom CNN (Phase 3) |
|---|---:|---:|
| Best epoch / completed epochs | 3 / 3 | 3 / 3 |
| Accuracy | 98.5685% | 89.9796% |
| ALL precision | 98.5680% | 89.5879% |
| ALL recall | 99.7585% | 99.7585% |
| ALL F1 | 99.1597% | 94.4000% |
| Specificity | 92.0000% | 36.0000% |
| Balanced accuracy | 95.8792% | 67.8792% |
| Confusion matrix | [[69,6],[1,413]] | [[27,48],[1,413]] |
| Total parameters | 4,010,110 | 23,714 |
| Trainable parameters | 2,562 | 23,714 |
| Checkpoint bytes (includes optimizer) | 16,361,415 | 296,371 |
| Train+validation epoch seconds | 201.3499 (historical) | 91.8282 |

CNN epoch train losses were 0.4249, 0.4037, 0.3316; validation losses were 0.4147,
0.3915, 0.2881. Epoch 3 was selected by validation loss, not test performance.
The CNN used CPU with six PyTorch threads on Windows 11 and reported processor
`AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD`; Python 3.13.2 and
PyTorch 2.14.0+cpu. Its fit wall time was 91.8405 seconds. JSON stores unrounded
values and additional metadata.

In this run each model had one false negative and 413 true positives,
but the CNN incorrectly flagged 48 Benign images versus EfficientNet's six.
Thus identical ALL recall concealed a substantial specificity gap. The first two
CNN epochs had majority-class-level accuracy; three epochs are an initial
baseline, not evidence of convergence. This result describes these two saved
runs and does not isolate pretraining from architectural and budget differences.

## Relationship to the major-project extension

This remains the preserved binary comparison. The new subtype classifier and four-category hierarchy are separate tasks with different denominators; this custom CNN was not trained as a subtype baseline. See [the extension guide](14_HIERARCHICAL_CLASSIFICATION.md).
