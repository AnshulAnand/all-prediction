> Historical Phase 1 teaching notes. The original binary architecture and numerical results below describe that experiment. For current Grad-CAM, CNN comparison and implemented hierarchical subtype classification, use [the current technical guide](14_HIERARCHICAL_CLASSIFICATION.md) and [versioned results](../report_assets_v2/FINAL_RESULTS.md). Statements about future work below are historical, not current completion status.

# Repository walkthrough

This is the meaningful tree. `.venv/`, `.cache/`, `.git/`, `__pycache__/`, and notebook caches are generated infrastructure and omitted. The dataset itself lives at the external path in `src/config.py`.

```text
all-detection/
├── AGENTS.md                         project instructions/memory
├── .codex/skills/all-experiment/SKILL.md  project-specific Codex workflow
├── .gitignore                        excludes environment, data/results binaries
├── README.md                         setup, method, CLI, measured result, limitations
├── requirements.txt                  Python dependency ranges
├── main.py                           prepare/train/evaluate/predict/all CLI
├── src/
│   ├── __init__.py                   local Torch/Matplotlib cache and Agg backend defaults
│   ├── config.py                     paths, labels, split ratios, hyperparameters
│   ├── dataset.py                    discovery, split, transforms, Dataset/DataLoaders
│   ├── model.py                      EfficientNet-B0 construction and unfreeze helper
│   ├── train.py                      epoch loop, validation, checkpoint choice
│   ├── evaluate.py                   probabilities, metrics, confusion matrix
│   ├── predict.py                    saved-model loading and one-image inference
│   ├── visualize.py                  class, sample-image, prediction plots
│   └── utils.py                      seed, device, checkpoint/JSON, training curves
├── data/README.md                    external dataset and split warning
├── data/splits/image_splits.csv      generated local split manifest
├── models/best_efficientnet_b0.pth   generated local best checkpoint
├── outputs/metrics/                 training_history.json, test_metrics.json
├── outputs/plots/                   class_distribution.png, sample_images.png,
│                                   training_loss.png, training_accuracy.png,
│                                   confusion_matrix.png
├── outputs/predictions/             sample_predictions.png
├── notebooks/01_efficientnet_experiment.ipynb  executed experiment narrative
└── app/README.md                     Phase 2 idea only; no app code
```

The `.gitkeep` files only preserve empty output folders in Git. The checkpoint, split CSV, JSON, and PNG files exist **locally** but `.gitignore` excludes them from commits; a fresh GitHub clone does not acquire those outputs automatically. The notebook is committed with its executed, embedded figures.

## File-by-file map

| Path | Purpose; important functions/classes | Main input → output | Called or used by |
|---|---|---|---|
| [`main.py`](../main.py) | CLI `main`, `prepare`, `train`, `evaluate`; connects the modules. | CLI command plus optional arguments → manifest, checkpoint/results, or JSON prediction. | User terminal; notebook imports `prepare` and `evaluate`. |
| [`src/config.py`](../src/config.py) | Default external dataset path, `FOLDER_LABELS`, `CLASS_NAMES`, sizes, seed, ratios, output paths. | No runtime input → constants. | Nearly every `src/` module and `main.py`. |
| [`src/dataset.py`](../src/dataset.py) | `discover_images`, `create_splits`, `save_splits`, `load_splits`, `get_transforms`, `BloodCellDataset`, `create_dataloaders`. | Original image folders or split DataFrame → labeled rows, CSV, transformed `(tensor,label,path)` samples, DataLoaders. | `main.py`; `src/predict.py` reuses `get_transforms(False)`; notebook imports exploration/data functions. |
| [`src/model.py`](../src/model.py) | `create_efficientnet_b0` loads torchvision weights, freezes feature parameters, replaces classifier; `unfreeze_last_blocks` is an unused future helper. | `pretrained`/`freeze_features` flags → `nn.Module`. | `main.py` training; `src/predict.py` reconstructs model before loading checkpoint; notebook imports model function. |
| [`src/train.py`](../src/train.py) | `run_epoch` and `fit`: forward/loss/backward/optimizer, validation, early stopping, checkpoint. | Model, train/val loaders, device, epochs/rate → history list and `.pth`. | `main.py train`; optional notebook training cell. |
| [`src/evaluate.py`](../src/evaluate.py) | `collect_predictions`, `compute_metrics`, `plot_confusion_matrix`. | Model plus test loader → per-image probabilities, ALL-positive metrics, PNG. | `main.py evaluate`; notebook imports functions and may call `main.evaluate` if its flag is enabled. |
| [`src/predict.py`](../src/predict.py) | `load_model`, `predict_image`. | Checkpoint path and image path → predicted label/class, confidence, two probabilities. | `main.py predict`; notebook imports predictor; future app could reuse it. |
| [`src/visualize.py`](../src/visualize.py) | `plot_class_distribution`, `plot_sample_images`, `plot_sample_predictions`. | Discovery rows or test prediction records → PNGs. | `main.py prepare` and `main.py evaluate`. |
| [`src/utils.py`](../src/utils.py) | `seed_everything`, `get_device`, `save_json`, `load_checkpoint`, `plot_history`. | Seed/device/results/checkpoint/history → configured RNG, device, files, curves. | `main.py`, `src/predict.py`, notebook. |
| [`src/__init__.py`](../src/__init__.py) | Sets local `MPLCONFIGDIR`, `MPLBACKEND=Agg`, `TORCH_HOME` defaults when package imports. | Project path → environment defaults. | Implicitly loaded by `src` imports. |
| [`notebooks/01_efficientnet_experiment.ipynb`](../notebooks/01_efficientnet_experiment.ipynb) | Experiment narrative with nine executed code cells; shows counts, split, transforms, history, metrics, matrix, example predictions. `RUN_TRAINING=False`, `RUN_EVALUATION=False` in saved notebook. | Existing local dataset/results → visible output cells; running its preparation cell regenerates the deterministic manifest/EDA plots. | Opened in VS Code/Jupyter; imports `src/` and `main.py`. |
| [`data/splits/image_splits.csv`](../data/splits/image_splits.csv) | Generated manifest columns `path,source_class,label,split`, 3,256 rows. | `create_splits` → loaded by training/evaluation. | `src/dataset.load_splits`, `main.py`; **ignored by Git**. |
| [`models/best_efficientnet_b0.pth`](../models/best_efficientnet_b0.pth) | Best validation-loss checkpoint, epoch 3, model/optimizer state and metadata. | `fit` save → `load_model`/evaluation/inference. | `src/train.py`, `src/predict.py`, `main.py evaluate`; **ignored by Git**. |
| [`outputs/metrics/training_history.json`](../outputs/metrics/training_history.json) | Three epoch rows with train/val loss, accuracy, time and run settings. | `main.train` → notebook training-curves section. | Notebook; **ignored by Git**. |
| [`outputs/metrics/test_metrics.json`](../outputs/metrics/test_metrics.json) | Test metrics, confusion matrix, split caveat. | `main.evaluate` → notebook metric display and report evidence. | Notebook; **ignored by Git**. |
| `outputs/plots/*.png` | Saved class distribution, sample source images, loss/accuracy curves, confusion matrix. | `src/visualize`, `src/utils`, `src/evaluate` → figures. | Notebook display; **ignored by Git**. |
| `outputs/predictions/sample_predictions.png` | Eight example test images, errors first, including any false negative. | `src.visualize.plot_sample_predictions` → figure. | Notebook display; **ignored by Git**. |
| [`README.md`](../README.md), [`data/README.md`](../data/README.md), [`app/README.md`](../app/README.md) | Setup/results; external dataset warning; future app note. | Documentation → readers. | No runtime caller. |
| [`requirements.txt`](../requirements.txt) | Dependency version ranges for torch, torchvision, NumPy, pandas, scikit-learn, Matplotlib, Pillow, notebook. | `pip install -r` → environment. | Setup, not application runtime. |
| [`AGENTS.md`](../AGENTS.md), [`.codex/skills/all-experiment/SKILL.md`](../.codex/skills/all-experiment/SKILL.md), [`.gitignore`](../.gitignore) | Development guidance and Git exclusions. | Instructions/configuration → contributors/Git. | No model runtime caller. |

## Where should I look if faculty asks...

| Question | Exact code location |
|---|---|
| Dataset loading and unreadable-file check | `src/dataset.py` → `discover_images`, `BloodCellDataset.__getitem__` |
| Binary labels | `src/config.py` → `FOLDER_LABELS`, `CLASS_NAMES`; `src/dataset.py` → `discover_images` |
| Train/validation/test split and manifest | `src/dataset.py` → `create_splits`, `save_splits`, `load_splits`; `data/splits/image_splits.csv` |
| Preprocessing / augmentation | `src/dataset.py` → `get_transforms`; inference reuse in `src/predict.py` → `predict_image` |
| DataLoader batches | `src/dataset.py` → `create_dataloaders` |
| EfficientNet creation, feature freezing, classifier replacement | `src/model.py` → `create_efficientnet_b0` |
| Optional later unfreezing (not run) | `src/model.py` → `unfreeze_last_blocks` |
| Loss and optimizer | `src/train.py` → `fit` (`CrossEntropyLoss`, `AdamW`) |
| Training/validation forward loop | `src/train.py` → `run_epoch`, `fit` |
| Best checkpoint save | `src/train.py` → `fit` (`val_loss` comparison and `torch.save`) |
| Test prediction and softmax | `src/evaluate.py` → `collect_predictions` |
| Accuracy, ALL precision/recall/F1, confusion counts | `src/evaluate.py` → `compute_metrics` |
| Confusion matrix PNG | `src/evaluate.py` → `plot_confusion_matrix` |
| Single-image checkpoint load / inference / confidence | `src/predict.py` → `load_model`, `predict_image` |
| Saved plots/results and CLI sequencing | `main.py` → `prepare`, `train`, `evaluate`, `main`; output directories above |
