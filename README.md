# Deep Learning-Based Detection of Acute Lymphoblastic Leukemia from Microscopic Blood Smear Images

This completed academic computer-aided image-screening project classifies **individual microscopic images**, not patients. The preserved original mini-project submission comprises three phases:

1. **Phase 1 — EfficientNet-B0:** dataset preparation, preprocessing, transfer learning, training, held-out evaluation and single-image inference.
2. **Phase 2 — Explainable AI using Grad-CAM:** native class-logit attribution, heatmaps, overlays and unified CLI prediction.
3. **Phase 3 — Comparative Model Analysis:** a custom CNN trained from scratch, held-out evaluation and descriptive statistical comparison on the identical split.

The final user-facing academic demonstration is `python main.py predict --image PATH --gradcam`, with optional `--target-class Benign|ALL`. The self-contained report and presentation evidence is in [report_assets/PROJECT_FINAL_SUMMARY.md](report_assets/PROJECT_FINAL_SUMMARY.md), with exact results, figures, diagrams, a viva guide and an 18-slide outline. `report_assets.zip` packages this directory for transfer. No patient-level diagnostic, clinical or malignant-cell-localization validation is claimed.


## Completed major-project extension: hierarchical dataset subtypes

A separate ImageNet-pretrained EfficientNet-B0 now predicts Early, Pre or Pro only
when the preserved binary model predicts ALL. Benign decisions skip Stage 2.
The binary custom CNN comparison remains available. Source names represent dataset
subtype categories, not sequential stages of cancer progression.

| Evaluation task | Test images | Correct | Accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| Standalone subtype, ground-truth ALL | 414 | 411 | 99.2754% | 99.3174% |
| Complete hard-gated hierarchy | 489 | 479 | 97.9550% | 97.6941% |

The hierarchy has six binary false positives, one binary false negative and three
subtype errors. Stage 2 runs on 419/489 images. These tasks have different
 denominators; their accuracy values are not equivalent model comparisons.

The actual bounded CPU experiment ran three initial head epochs, continued through
head epoch 10, then ran five low-rate fine-tuning epochs. Validation loss selected
fine-tuning epoch 4 (0.0308624681). Test data did not select the checkpoint.

```powershell
.venv\Scripts\python.exe -B main.py predict --image "PATH"
.venv\Scripts\python.exe -B main.py predict --image "PATH" --subtype
.venv\Scripts\python.exe -B main.py predict --image "PATH" --subtype --gradcam
.venv\Scripts\python.exe -B main.py predict --image "PATH" --subtype --gradcam --binary-target-class ALL --subtype-target-class Pre --show
```

The existing binary command/API remains unchanged and requires no subtype
checkpoint. Hierarchy defaults to
`outputs/subtype/experiment_20261210/selection.json`; use `--selection` to choose
another finalized experiment. Explanations are model-specific and never override
routing. Confidence and conditional scores are uncalibrated, not clinical certainty.

See [the complete technical guide](docs/14_HIERARCHICAL_CLASSIFICATION.md),
[measured results](report_assets_v2/FINAL_RESULTS.md),
[versioned report evidence](report_assets_v2/PROJECT_FINAL_SUMMARY.md), and
`notebooks/03_hierarchical_classification.ipynb`. `report_assets_v2.zip` packages the
new academic evidence. The original `report_assets/`, ZIP, manifest, checkpoints,
notebooks and experiment results remain byte-identical.

The existing local interface adds an opt-in **Hierarchical subtypes** mode and reads
new saved metrics. It remains a technical utility outside academic evidence.

Image-level splitting, unknown patient overlap, class imbalance, reused test data,
one seed and bounded training limit the findings. No external or clinical
validation exists. Grad-CAM is attribution, not validated cell localization.
The associated publication abstract reports 3562 images; the local Original subset
contains 3256. Archive version, license and patient membership remain unverified.
Optional subtype CNN and direct four-class experiments were not executed.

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

**Setting up a fresh GitHub clone on another computer? Start with the
[local setup and run guide](LOCAL_SETUP_AND_RUN.md).** It covers the trained
checkpoints that are not in Git, exact manifest restoration, machine-local
selection paths, CLI/interface commands and known portability limits. Cloning and
installing dependencies alone do not provide the EfficientNet weights.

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
app/                 local Streamlit academic demonstration application
```

The positive class is ALL. Test precision, recall (sensitivity), and F1 are for ALL. A false negative is an actual ALL image predicted Benign; review its count along with accuracy.

## Measured Phase 1 result (seed 42, 3 head-training epochs)

The best checkpoint was epoch 3. On 489 held-out **images**, accuracy was **98.57%**, ALL precision **98.57%**, ALL recall **99.76%**, and ALL F1 **99.16%**. The confusion matrix (rows actual, columns predicted; Benign then ALL) is `[[69, 6], [1, 413]]`: one actual ALL image was predicted Benign. The results are stored with full precision in `outputs/metrics/test_metrics.json`. These values are not patient-level performance estimates because patient separation could not be verified.

## Roadmap and limitations

All three core ML phases are complete. See [the comparison experiment guide](docs/11_CUSTOM_CNN_COMPARISON.md), `notebooks/02_custom_cnn_comparison.ipynb`, and [the final academic evidence](report_assets/FINAL_RESULTS.md). Both models use one seed and three completed epochs. Current limitations include class imbalance, unverified patient separation, possible patient leakage, architectural/pretraining confounding, no calibrated confidence, and no independent external or clinical validation. Grad-CAM does not validate medical reasoning or malignant-cell localization. Future research includes authoritative patient-group splits, external data, controlled multi-seed experiments, calibration and expert explanation assessment. These are proposed studies, not completed results.

| Held-out image metric | EfficientNet-B0 | Custom CNN |
|---|---:|---:|
| Accuracy | 98.5685% | 89.9796% |
| ALL precision | 98.5680% | 89.5879% |
| ALL recall | 99.7585% | 99.7585% |
| ALL F1 | 99.1597% | 94.4000% |
| Specificity | 92.0000% | 36.0000% |
| Balanced accuracy | 95.8792% | 67.8792% |
| Matrix (actual rows, Benign/ALL) | `[[69,6],[1,413]]` | `[[27,48],[1,413]]` |

Equal ALL recall does not mean identical errors: EfficientNet misses Pre-153, while the CNN misses Pre-414. EfficientNet has 42 fewer false positives. This initial three-epoch CNN result does not represent its maximum achievable performance. Timing comes from separate CPU sessions and is not a controlled speed benchmark.

## Repository extras outside the academic submission

The existing standalone Streamlit utility and its documentation are retained as unrelated repository extras. They are excluded from the final report, presentation, technology stack, architecture, objectives, figures, conclusions, viva material and academic verification. They are not a project milestone. No screenshots or application-specific validation artifacts are included in `report_assets/`.

From the project root in Windows PowerShell:

```powershell
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Open `http://127.0.0.1:8501`. The **Image Analysis** tab accepts JPEG/PNG uploads or
verified held-out examples, displays prediction scores and selectable-class
Grad-CAM, and downloads a combined PNG. **Model Performance** reads saved dataset,
split, metric and model-size statistics and displays the existing comparison
figures. **About Project** explains the methodology and limitations.

The app caches the trained EfficientNet model with a shared request lock and
directly calls `src.predict.infer_image`. Analysis results and downloads remain
in memory; no experiment files are rewritten. It provides no training or
evaluation controls. See [setup, tests and screenshot instructions](docs/13_STREAMLIT_APPLICATION.md).

## Phase 2: Grad-CAM and unified CLI inference

```powershell
python main.py predict --image "C:\path\to\cell.jpg"
python main.py predict --image "C:\path\to\cell.jpg" --gradcam
python main.py predict --image "C:\path\to\cell.jpg" --gradcam --target-class ALL
python main.py predict --image "C:\path\to\cell.jpg" --gradcam --show
.venv\Scripts\python.exe -B -m src.gradcam_report
```

The original prediction JSON is unchanged without `--gradcam`. Enabled predictions
save `original.png`, `heatmap.png`, `overlay.png`, `visualization.png`, and
`prediction.json` in a new collision-resistant directory under `outputs/gradcam/`.
`--show` opens the saved figure with Windows' PNG viewer, independent of the Agg
backend. The report generator selects actual held-out correct Benign/ALL and
false-positive/false-negative cases and writes a separate report run without
rewriting old metrics. See [Grad-CAM implementation and actual examples](docs/12_GRADCAM_EXPLAINED.md).

For Python integration, import the in-memory API directly (the Streamlit app wraps
this call in `src.app_support.ModelRuntime` for serialized shared-model access):

```python
from src.predict import load_model, infer_image
model, device = load_model()  # cache this pair in the app
result = infer_image(pil_image_or_path, model=model, device=device, gradcam=True)
# result: predicted_class, confidence, probabilities, original (PIL),
# heatmap (float32 HxW array), overlay (PIL), explained_class, gradcam metadata
```

Core inference does not save files, display windows, or launch subprocesses.
Grad-CAM uses one forward pass, stays in evaluation mode and updates no weights.
Confidence is an uncalibrated softmax score, not a disease probability.

## Phase 3 commands

```powershell
.venv\Scripts\python.exe -B main.py train-cnn --epochs 3 --batch-size 16 --learning-rate 0.001
.venv\Scripts\python.exe -B main.py evaluate-cnn --batch-size 16
.venv\Scripts\python.exe -B main.py compare
```

These commands reuse the existing manifest and save to `outputs/custom_cnn/` and
`outputs/comparison/`, without replacing Phase 1 files. Choose new `--run-dir` and
`--comparison-dir` destinations for subsequent runs. The earlier presentation
guides describe Phase 1; the Phase 3 guide above records the new comparison.

## Final audit and academic evidence

Safe verification commands (exclude unrelated utility tests):

```powershell
.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_baseline.py -v
.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_gradcam.py -v
.venv\Scripts\python.exe -B main.py predict --image "C:\Users\anand\Downloads\archive\Original\Benign\WBC-Benign-014.jpg" --gradcam
```

The final audit checked both checkpoint metadata/selection, all 3,256 readable
Original images, exact held-out path/label alignment, recomputed metrics,
Benign/ALL Grad-CAM, explicit targets and preservation hashes. No model training
or split regeneration was performed. `scripts/audit_core.py` records the audit
and refuses to replace an existing report directory. `scripts/build_academic_assets.py`
builds numerical charts and methodology diagrams from audited artifacts.
See [the completion checklist](report_assets/COMPLETION_CHECKLIST.md) and
[complete file list](report_assets/GENERATED_FILES.txt).

The public dataset citation is matched and independently corroborated, but exact
local archive version/license/download metadata and patient identities remain
unverified. Historical EfficientNet CPU identity and detailed package versions
were not logged; current audit environment is recorded separately. Do not rerun
prepare, train, evaluate or all merely to display saved results: these may replace
artifacts. Read the executed notebooks without running their preparation cells.

> This system is developed as an academic computer-aided image screening prototype. It classifies microscopic blood-cell images based on learned visual patterns and is not intended to provide a definitive clinical diagnosis of Acute Lymphoblastic Leukemia. Actual diagnosis requires evaluation by qualified medical professionals using appropriate clinical and laboratory tests.
