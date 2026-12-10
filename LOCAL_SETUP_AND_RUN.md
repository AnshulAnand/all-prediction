# Local setup and run guide

This guide explains how to run the downloaded project on another **Windows machine
using PowerShell**, without training models or changing completed experiments.
Run every command from the repository root unless a step explicitly says otherwise.

## 1. What GitHub includes and what you must obtain separately

**Cloning alone is not enough for trained EfficientNet inference.**

| Item | Included in Git? | Needed for |
|---|---|---|
| Source code, interface, requirements and tests | Yes | Running the project |
| Histories, saved comparison results and academic report packages | Yes | Reviewing measured results |
| Custom binary CNN checkpoint | Yes, under `outputs/custom_cnn/` | Original CNN experiment |
| `models/best_efficientnet_b0.pth` | **No: Git-ignored** | Every binary or hierarchical EfficientNet prediction |
| Selected subtype `fine_tune/best_subtype.pth` | **No: Git-ignored** | Hierarchical predictions routed to ALL |
| Active `data/splits/image_splits.csv` | **No: Git-ignored** | Subtype manifest-hash validation and dataset statistics |
| Byte-identical manifest copy inside `report_assets/source_data/` | Yes | Restoring the active manifest |
| Original image dataset | No | Held-out dataset examples and dataset-based evaluation/training |
| `.venv/` and downloaded package/model caches | No | Created locally during setup |

Request these **two trained files from the repository owner** or obtain their
trusted backup; this repository does not provide a public checkpoint download URL:

```text
model-bundle/
  best_efficientnet_b0.pth
  best_subtype.pth          # selected fine-tuning epoch 4 from experiment_20261210
```

The full dataset is **not required to predict your own uploaded/local images**.
Hierarchical inference still needs the exact manifest bytes for provenance checks.
Inference constructs models with `pretrained=False` before loading trained states,
so it does not download ImageNet weights. New training would require additional
assets and a separate experiment; it is not part of these setup steps.

## 2. Install prerequisites and clone

Install Git and **64-bit Python 3.13**. The project was executed with Python 3.13.2
on Windows using CPU-only PyTorch. A GPU is not required. Package versions are
bounded in `requirements.txt`, not locked to an exact environment; other versions
inside those ranges have not all been tested.

Check the installed tools:

```powershell
git --version
py -3.13 --version
```

Clone into a reasonably short path. Git long-path support matters because report
example directories can be deeply nested:

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\Projects" | Out-Null
Set-Location "$env:USERPROFILE\Projects"
git -c core.longpaths=true clone https://github.com/AnshulAnand/all-prediction.git all-detection
Set-Location .\all-detection
git config core.longpaths true
```

If you already cloned the repository, enter its folder instead and update safely:

```powershell
git config core.longpaths true
git pull --ff-only
```

Do not discard local changes to make a pull succeed. Resolve them separately if
Git reports a conflict.

## 3. Create the virtual environment and install packages

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install "torch>=2.6,<3" "torchvision>=0.21,<1" --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
```

The explicit `.venv\Scripts\python.exe` commands avoid PowerShell activation-policy
issues and ensure that the application uses the intended interpreter. Internet is
required for package installation.

For supported platform/Python combinations or an intentional CUDA setup, consult
the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).
Keep Torch and Torchvision compatible. The recorded experiment environment is in
`report_assets_v2/EXPERIMENT_DETAILS.json`; it is evidence of the original run,
not a guarantee that every exact recorded version is available from your package
index or platform.

Verify the environment:

```powershell
.venv\Scripts\python.exe -c "import torch, torchvision, streamlit; print('Torch:', torch.__version__); print('Torchvision:', torchvision.__version__); print('Streamlit:', streamlit.__version__); print('CUDA available:', torch.cuda.is_available())"
```

`CUDA available: False` is normal for the CPU installation.

## 4. Restore the manifest and trained checkpoints

First define this helper in the same PowerShell terminal. It copies a missing file
but refuses to replace an existing file with different bytes:

```powershell
function Copy-PreservedFile {
    param([string]$Source, [string]$Destination)
    if (-not (Test-Path -LiteralPath $Source -PathType Leaf)) {
        throw "Required source file is missing: $Source"
    }
    if (Test-Path -LiteralPath $Destination) {
        if ((Get-FileHash -LiteralPath $Source -Algorithm SHA256).Hash -ne
            (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash) {
            throw "Existing destination differs; refusing to overwrite: $Destination"
        }
        Write-Host "Already present with matching bytes: $Destination"
        return
    }
    New-Item -ItemType Directory -Force (Split-Path -Parent $Destination) | Out-Null
    Copy-Item -LiteralPath $Source -Destination $Destination
}
```

Restore the original allocation from the tracked report copy:

```powershell
Copy-PreservedFile "report_assets\source_data\image_splits.csv" "data\splits\image_splits.csv"
Get-FileHash -LiteralPath "data\splits\image_splits.csv" -Algorithm SHA256
```

Expected manifest SHA-256:

```text
a51889da07f7e07b350e0e1a9a0c2f4dcb7ed2c1ad8d9617de1d5c6f59e58b1b
```

**Do not edit paths inside this CSV for single-image inference.** Its original
absolute image paths may not exist on your machine, but the subtype loader checks
the file hash rather than opening those dataset rows during single-image inference.
Changing the CSV would invalidate that provenance check.

Replace the bundle path below with the folder containing the two trusted files:

```powershell
$modelBundle = "C:\path\to\model-bundle"
Copy-PreservedFile (Join-Path $modelBundle "best_efficientnet_b0.pth") "models\best_efficientnet_b0.pth"
Copy-PreservedFile (Join-Path $modelBundle "best_subtype.pth") "outputs\subtype\experiment_20261210\fine_tune\best_subtype.pth"
Get-FileHash -LiteralPath "models\best_efficientnet_b0.pth" -Algorithm SHA256
Get-FileHash -LiteralPath "outputs\subtype\experiment_20261210\fine_tune\best_subtype.pth" -Algorithm SHA256
```

Expected hashes:

| File | SHA-256 |
|---|---|
| Binary EfficientNet checkpoint | `5d099bc6db9397fe1496d4f4d944ecd1060d40aa1199dcc478f64c8b8f012ebf` |
| Selected subtype checkpoint | `3ef78446ca349b7b3dccf0a29363ee409c34a5d69f305316d08e3420e0b5d27f` |

Stop and obtain the correct files if hashes differ. Do not change recorded hashes
to make an unrelated checkpoint load. The binary custom CNN weights are not a
replacement for the binary EfficientNet checkpoint.

## 5. Create a machine-local subtype selection file

The tracked experiment selection contains an absolute checkpoint path from the
original developer's computer. Create a local copy pointing to your restored
checkpoint. This preserves the historical selection and its measured provenance.

Paste this complete block into PowerShell while in the repository root:

```powershell
@'
import json
from pathlib import Path

root = Path.cwd().resolve()
source = root / "outputs/subtype/experiment_20261210/selection.json"
destination = root / ".cache/local_run/selection.json"
checkpoint = root / "outputs/subtype/experiment_20261210/fine_tune/best_subtype.pth"
if not checkpoint.is_file():
    raise FileNotFoundError(f"Restore the subtype checkpoint first: {checkpoint}")
selection = json.loads(source.read_text(encoding="utf-8"))
selection["selected"]["checkpoint"] = str(checkpoint)
destination.parent.mkdir(parents=True, exist_ok=True)
if destination.exists():
    existing = json.loads(destination.read_text(encoding="utf-8"))
    if existing != selection:
        raise FileExistsError(f"Local selection differs; review it before replacing: {destination}")
else:
    destination.write_text(json.dumps(selection, indent=2), encoding="utf-8")
print("Local selection:", destination)
'@ | .venv\Scripts\python.exe -B -
```

The `.cache/` directory is Git-ignored. Only the selected checkpoint path changes;
the checkpoint hash, manifest hash, class order and validation-selection record
remain intact. Other historical paths in the copied metadata are not used to run
single-image inference. The local copy is for inference, not a newly selected or
newly evaluated experiment.

Validate both models before starting the interface:

```powershell
.venv\Scripts\python.exe -B -c "from src.predict import load_model; model, device = load_model(); print('Binary model loaded:', device)"
.venv\Scripts\python.exe -B -c "from src.hierarchical import HierarchicalRuntime; runtime = HierarchicalRuntime('.cache/local_run/selection.json'); runtime.ensure_subtype(); print('Both hierarchical models loaded:', runtime.device)"
```

## 6. Predict a local image from the command line

Use an actual JPG/JPEG/PNG image path, including its extension. Keep quotes around
paths containing spaces. A folder or a filename without `.jpg` is not sufficient.
You may place your own image at `demo_images\cell.jpg` or use an absolute path.

### Binary prediction: Benign or ALL

```powershell
.venv\Scripts\python.exe -B main.py predict --image "C:\path\to\cell.jpg"
```

### Hierarchical prediction: Benign, Early, Pre or Pro

**On a new machine, pass the local selection file explicitly:**

```powershell
.venv\Scripts\python.exe -B main.py predict --image "C:\path\to\cell.jpg" --subtype --selection ".cache\local_run\selection.json"
```

### Hierarchical prediction and paired Grad-CAM

```powershell
.venv\Scripts\python.exe -B main.py predict --image "C:\path\to\cell.jpg" --subtype --selection ".cache\local_run\selection.json" --gradcam
```

Add `--show` to open the saved visualization in the Windows PNG viewer:

```powershell
.venv\Scripts\python.exe -B main.py predict --image "C:\path\to\cell.jpg" --subtype --selection ".cache\local_run\selection.json" --gradcam --show
```

### Explicit attribution targets

```powershell
.venv\Scripts\python.exe -B main.py predict --image "C:\path\to\cell.jpg" --subtype --selection ".cache\local_run\selection.json" --gradcam --binary-target-class ALL --subtype-target-class Pre --show
```

Targets affect attribution, not classification. A Benign Stage 1 decision skips
Stage 2, including its explanation. Conditional subtype scores are not the same
as binary confidence. All scores are uncalibrated model outputs.

Grad-CAM artifacts are saved in fresh directories:

- Binary-only prediction: `outputs/gradcam/`.
- Hierarchical prediction: `outputs/hierarchical_gradcam/`.

Plain prediction prints its result without saving visualization artifacts.

## 7. Restore optional binary dashboard assets

Some original Phase 1 result files were Git-ignored. Their tracked report copies
can restore the dashboard without running training or evaluation. Use the
`Copy-PreservedFile` helper defined in step 4:

```powershell
Copy-PreservedFile "report_assets\source_data\efficientnet_metrics.json" "outputs\metrics\test_metrics.json"
Copy-PreservedFile "report_assets\source_data\efficientnet_history.json" "outputs\metrics\training_history.json"
Copy-PreservedFile "report_assets\figures\dataset_class_distribution.png" "outputs\plots\class_distribution.png"
Copy-PreservedFile "report_assets\figures\dataset_samples.png" "outputs\plots\sample_images.png"
Copy-PreservedFile "report_assets\figures\efficientnet_accuracy.png" "outputs\plots\training_accuracy.png"
Copy-PreservedFile "report_assets\figures\efficientnet_loss.png" "outputs\plots\training_loss.png"
Copy-PreservedFile "report_assets\figures\efficientnet_confusion_matrix.png" "outputs\plots\confusion_matrix.png"
Copy-PreservedFile "report_assets\figures\efficientnet_predictions.png" "outputs\predictions\sample_predictions.png"
```

These are copies of saved original results, **not measurements newly performed on
your computer**. The custom CNN/comparison artifacts are already tracked.

## 8. Launch the graphical interface

```powershell
.venv\Scripts\python.exe -B -m streamlit run app/streamlit_app.py
```

Open **http://127.0.0.1:8501**. The project's configuration runs the server locally
and does not automatically open a browser. Leave the terminal running.
The module launch form is supported by the
[official Streamlit run documentation](https://docs.streamlit.io/develop/concepts/architecture/run-your-app).

For an image on your computer:

1. Keep **Binary (original)** mode, or select **Hierarchical subtypes**.
2. Choose **Upload an image** and upload JPG/JPEG/PNG, at most 10 MB and 20 megapixels.
3. In hierarchical mode, change **Subtype selection file** to the full local path
   printed in step 5, ending in `.cache\local_run\selection.json`. The default
   historical selection is not automatically relocated.
4. Choose attribution targets if desired and select **Analyze Image**.
5. Inspect scores/heatmaps and download the combined visualization.

Stop the server with **Ctrl+C**. After a `git pull` or source edit, stop and restart
it: `.streamlit/config.toml` sets `fileWatcherType = "none"`, so imported modules
can otherwise remain stale. A browser refresh alone does not reload Python modules.

If port 8501 is occupied, use another port and open the matching URL:

```powershell
.venv\Scripts\python.exe -B -m streamlit run app/streamlit_app.py --server.port 8502
```

### Existing path-portability limitations

This repository's historical metadata is not fully machine-independent:

- Held-out example paths refer to the original dataset location. On another
  computer, those examples may be unavailable; use **Upload an image**.
- Some saved report/evaluation figure paths and training-history references are
  absolute. Some dashboard figures may remain unavailable after successful model
  setup. Changing the analysis selection field does not relocate every dashboard
  reference or replace its historical metrics.
- Complete academic figures and measured tables remain available directly in
  `report_assets_v2/`, its ZIP, and the saved notebooks.
- The interface reads historical saved results; it never evaluates the entire
  dataset or trains models to fill missing statistics.

The steps above make local image inference work while leaving original experiment
metadata and figures intact. They do not claim to relocate all research/audit paths.

## 9. Optional dataset and test workflows

The matching public dataset citation is
[Acute Lymphoblastic Leukemia (ALL) image dataset](https://www.kaggle.com/datasets/mehradaria/leukemia).
Use `Original/Benign`, `Original/Early`, `Original/Pre`, `Original/Pro`, not
`Segmented`. The locally verified Original counts were 504/985/963/804.
Exact archive version, license and patient membership remain unverified.

The code's default root is `C:\Users\anand\Downloads\archive\Original` in
`src/config.py`, and the preserved manifest contains corresponding absolute paths.
Changing `DATASET_ROOT` alone does not relocate manifest rows. Dataset-based tests,
training/evaluation and historical preservation audits are therefore **not portable
merely by changing one folder setting**. Do not edit the authoritative manifest or
its hash to bypass this. A future controlled relocation workflow would need a
separate derived path-resolution contract and explicit provenance.

These focused tests do not require the original image dataset or trained models:

```powershell
.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_baseline.py -v
.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_hierarchical.py -v
.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_hierarchical_cli.py -v
```

They include tiny unit fixtures and randomly initialized model checks, not a new
reported experiment. The complete Grad-CAM/interface/audit suite also uses local
checkpoints, original dataset paths or historical artifacts. Its original pass
counts are recorded evidence, not a guarantee that full discovery works on a
minimal fresh clone.

**Do not run `prepare`, `all`, `train`, `evaluate`, `train-cnn`, or the first
notebook's preparation cells just to launch the app.** These can overwrite
historical destinations. New subtype training is likewise unnecessary for this
guide. The new hierarchical notebook is an artifact reader; original notebooks
should be opened for saved outputs without blindly executing all cells.

## 10. Troubleshooting

| Symptom | Action |
|---|---|
| `py` is not recognized | Install Python with the launcher, reopen PowerShell, or use the full Python 3.13 executable path to create `.venv`. |
| `ModuleNotFoundError` | Install through `.venv\Scripts\python.exe -m pip`; launch through that same interpreter. |
| No matching Torch wheel | Check 64-bit Python/platform compatibility and the official selector; do not use an arbitrary incompatible Torchvision version. |
| `best_efficientnet_b0.pth` missing | Obtain the binary checkpoint; it is not downloaded by cloning or installing packages. |
| `best_subtype.pth` missing | Obtain the selected subtype checkpoint and complete steps 4–5. |
| `image_splits.csv` missing or manifest hash mismatch | Restore the exact tracked report copy; do not regenerate the split. |
| Checkpoint hash mismatch | Verify the transferred file against the expected SHA-256; do not rewrite expected hashes. |
| Error points to `C:\Users\anand\...` | Use the local selection with `--selection`, or paste its full path in the hierarchical interface field. Dataset/report paths have the separate limitations above. |
| Cannot import `create_hierarchical_runtime` after pulling | Stop the old server with Ctrl+C and start it again. Confirm a fresh import with the command below. |
| Filename too long during clone/pull | Use a short checkout path and Git `core.longpaths=true`; Windows filesystem settings can impose additional limits. |
| `--show` does not open a window | Open the saved `visualization.png` manually. `--show` uses the local Windows image viewer. |
| Missing held-out examples or saved dashboard images | Use uploads and inspect `report_assets_v2/` directly; do not retrain to populate a demonstration screen. |

Fresh-process import check:

```powershell
.venv\Scripts\python.exe -B -c "from src.app_support import create_hierarchical_runtime, hierarchical_signature; print('Imports OK')"
```

Optional local server health check, while the server is running:

```powershell
Invoke-WebRequest "http://127.0.0.1:8501/_stcore/health" -UseBasicParsing
```

## 11. Other operating systems and scientific scope

This exact guide and the existing viewer integration target Windows. Linux/macOS
use `.venv/bin/python`, their own installation commands and local image paths;
`--show` is Windows-specific. Those complete platform workflows were not tested
for this release.

The project classifies individual microscopic images. Early/Pre/Pro are dataset
subtype categories, not sequential stages of cancer progression. Scores are
uncalibrated, Grad-CAM is attribution rather than validated cell localization, and
there is no independent clinical validation. The original split is image-level
with possible patient leakage.

Further technical details: [hierarchical implementation](docs/14_HIERARCHICAL_CLASSIFICATION.md).
Measured results: [versioned academic results](report_assets_v2/FINAL_RESULTS.md).

## 12. Guide verification

The setup's runtime path was checked using an isolated export of tracked source
files at a different checkout path, the two transferred trained checkpoints, and
the exact preserved manifest. The documented local-selection Python block ran
unchanged. Benign inference skipped Stage 2; Pro inference invoked Stage 2 and
returned Pro. All nine tests in the three recommended test modules passed.
The PowerShell copy helper was also executed and confirmed the expected manifest
SHA-256 and safe repeated-copy behavior.

These checks reused the existing project virtual environment. They did not perform
a new network clone, a fresh package installation or a complete installation on
another physical computer. Dependency installation commands are supplied for the
new user to execute; full dataset/audit relocation remains outside this guide.
