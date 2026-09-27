# Deep Learning-Based Detection of Acute Lymphoblastic Leukemia from Microscopic Blood Smear Images

This academic computer-aided image-screening prototype studies whether ImageNet transfer learning with EfficientNet-B0 separates benign cell images from images labeled as acute lymphoblastic leukemia (ALL). It classifies **individual microscopic images**, not patients. The immediate Phase 1 output is a trained binary classifier, measured held-out metrics, plots, and a reproducible notebook.

## Dataset and labels

The external dataset is expected at `C:\Users\anand\Downloads\archive\Original`:

```text
Original/
  Benign/  → 0 (Benign)
  Early/   → 1 (ALL)
  Pre/     → 1 (ALL)
  Pro/     → 1 (ALL)
```

The original dataset has 504 Benign, 985 Early, 963 Pre, and 804 Pro images (3,256 total). Phase 1 deliberately excludes `Segmented`. The dataset is not included in the repository.

The filenames contain class and sequential image numbers, without reliable patient identifiers. Splits are therefore **stratified image-level** splits at 70/15/15 with seed 42, preserving source subtypes. Images from one patient may occur in more than one split. Treat held-out test performance as an image-level estimate with potential patient leakage.

## Method

Images are converted to RGB, resized to 224 × 224, converted to tensors, and normalized using ImageNet mean and standard deviation. Training uses small random crops, flips, and rotations; validation and test processing are deterministic. Torchvision EfficientNet-B0 starts with ImageNet weights, its feature layers are frozen, and its classifier is replaced with a two-logit head. Cross-entropy loss and AdamW train the head. The checkpoint with lowest validation loss is retained. A later optional experiment can unfreeze final feature blocks at a lower learning rate.

## Windows setup

From the `all-detection` folder in VS Code PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, call `.venv\Scripts\python.exe` directly. The first install command selects CPU-only PyTorch; the second installs the remaining requirements. CPU execution is automatically selected when CUDA is unavailable. Windows DataLoaders use zero worker subprocesses for stability. If package versions change, consult the [official PyTorch installation page](https://pytorch.org/get-started/locally/) for the current CPU command.

## Run Phase 1

```powershell
python main.py prepare
python main.py train --epochs 10 --batch-size 16
python main.py evaluate
python main.py predict --image "C:\path\to\cell.jpg"
```

`prepare` verifies image files, creates `data/splits/image_splits.csv`, and saves class/sample plots. Reuse the same manifest for all models and evaluations. `train` saves the best validation checkpoint. `evaluate` measures the held-out test set once training is complete. `main.py all` runs the whole sequence. The default dataset path is in `src/config.py`; override discovery with `python main.py prepare --dataset-root "C:\other\Original"`. In VS Code, select the `.venv` interpreter and open `notebooks/01_efficientnet_experiment.ipynb`.

## Files

```text
src/                 reusable dataset, transforms, model, training, evaluation, inference
notebooks/           experiment narrative and displayed results
data/splits/         reproducible image-level manifest
models/              best_efficientnet_b0.pth
outputs/metrics/     training_history.json, test_metrics.json
outputs/plots/       class distribution, samples, curves, confusion matrix
outputs/predictions/ sample_predictions.png
app/                 future Phase 2 application notes
```

The positive class is ALL. Test precision, recall (sensitivity), and F1 are for ALL. A false negative is an actual ALL image predicted Benign; review its count along with accuracy.

## Measured Phase 1 result (seed 42, 3 head-training epochs)

The best checkpoint was epoch 3. On 489 held-out **images**, accuracy was **98.57%**, ALL precision **98.57%**, ALL recall **99.76%**, and ALL F1 **99.16%**. The confusion matrix (rows actual, columns predicted; Benign then ALL) is `[[69, 6], [1, 413]]`: one actual ALL image was predicted Benign. The results are stored with full precision in `outputs/metrics/test_metrics.json`. These values are not patient-level performance estimates because patient separation could not be verified.

## Roadmap and limitations

Phase 2 will add image upload, prediction confidence, and Grad-CAM through a web application. Phase 3 will compare the same splits against a simple custom CNN. Current limitations include a relatively small dataset, no verified patient-level split, one initial architecture, and image-level labels that do not establish a clinical diagnosis. Grad-CAM will not validate medical reasoning.

> This system is developed as an academic computer-aided image screening prototype. It classifies microscopic blood-cell images based on learned visual patterns and is not intended to provide a definitive clinical diagnosis of Acute Lymphoblastic Leukemia. Actual diagnosis requires evaluation by qualified medical professionals using appropriate clinical and laboratory tests.
