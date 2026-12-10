> Historical Phase 1 teaching notes. The original binary architecture and numerical results below describe that experiment. For current Grad-CAM, CNN comparison and implemented hierarchical subtype classification, use [the current technical guide](14_HIERARCHICAL_CLASSIFICATION.md) and [versioned results](../report_assets_v2/FINAL_RESULTS.md). Statements about future work below are historical, not current completion status.

# Single-image inference and an emergency demo

All commands below are for **PowerShell on this Windows machine**. Run from the `all-detection` directory. No training is required for a demo because the local checkpoint already exists.

## Commands that exist now

```powershell
cd "C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection"
.venv\Scripts\Activate.ps1
python main.py predict --image "C:\Users\anand\Downloads\archive\Original\Benign\WBC-Benign-014.jpg"
```

If activation is blocked or the correct interpreter is uncertain, use the working interpreter directly:

```powershell
.\.venv\Scripts\python.exe main.py predict --image "C:\Users\anand\Downloads\archive\Original\Benign\WBC-Benign-014.jpg"
```

`predict` is the required subcommand and `--image PATH` is its required argument. JPG, JPEG, and PNG are the intended inputs. The CLI also has `--dataset-root`, `--epochs`, and `--batch-size` options for other subcommands; they are **not needed** for one-image prediction.

The example `WBC-Benign-014.jpg` is **present locally and listed as `test`, label 0** in the saved split manifest. A second verified held-out example is `C:\Users\anand\Downloads\archive\Original\Early\WBC-Malignant-Early-009.jpg` (test, label 1).

### Observed output on this machine

For the Benign example, the command returned:

```text
Using device: cpu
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

For the Early/ALL example, it returned `predicted_class: "ALL"`, label `1`, confidence `0.9994250535964966`, Benign probability `0.000575016369111836`, and ALL probability `0.9994250535964966`. Values can differ if the checkpoint or code changes; these are observed output from the current local artifact, **not a guarantee for arbitrary images**.

## What the command does internally

1. [`main.py::main`](../main.py) parses `predict --image ...` and calls `src.predict.predict_image`.
2. [`load_model`](../src/predict.py) selects `cuda` if available, else `cpu`; it loads `models/best_efficientnet_b0.pth` through `src.utils.load_checkpoint`.
3. It creates a torchvision EfficientNet-B0 with **no ImageNet download** (`pretrained=False`), replaces its final layer with two outputs, restores the saved `model_state_dict`, moves the model to the device, and calls `.eval()`.
4. [`predict_image`](../src/predict.py) opens the image with Pillow, converts it to RGB, applies [`get_transforms(False)`](../src/dataset.py): 224×224 resize, tensor conversion, and the same ImageNet normalization used for validation/test. It adds a batch dimension, giving `[1,3,224,224]`.
5. With gradients disabled (`torch.inference_mode()`), the model returns two logits. `torch.softmax(..., dim=1)` converts them to class scores summing approximately to 1.
6. The higher score determines label `0` or `1`; its value is returned as `confidence`, along with both probabilities. These are **uncalibrated model scores**, not a clinical risk estimate.

The checkpoint path comes from `src/config.py::MODEL_PATH`. The saved file is local and **ignored by Git**. A fresh clone of the GitHub repository will not be able to predict until an appropriate checkpoint is supplied or a model is trained.

## Demonstrate results without retraining

1. Open [`notebooks/01_efficientnet_experiment.ipynb`](../notebooks/01_efficientnet_experiment.ipynb) in VS Code. It already contains executed count tables, curves, test metrics, confusion matrix, and sample predictions. Select `.venv` if VS Code asks for a kernel. You can scroll through saved outputs without running cells.
2. Show [`outputs/plots/confusion_matrix.png`](../outputs/plots/confusion_matrix.png), and say rows are actual labels, columns predicted labels: `[[69,6],[1,413]]`.
3. Run one or both verified `main.py predict` commands above. Relate the printed label and confidence to the known `test` label in `data/splits/image_splits.csv`.
4. Optionally display [`outputs/predictions/sample_predictions.png`](../outputs/predictions/sample_predictions.png), which includes the false-negative example and examples from both classes.

Do **not** use `main.py train` or `main.py all` as a live demonstration: they initiate training and can replace the local best checkpoint. `main.py evaluate` reloads the test split and rewrites test artifacts; it is not necessary if the saved notebook/JSON is present.

## EMERGENCY DEMO CHECKLIST

**Test tonight from the project root:**

```powershell
Test-Path .\.venv\Scripts\python.exe
Test-Path .\models\best_efficientnet_b0.pth
Test-Path .\data\splits\image_splits.csv
Test-Path .\outputs\metrics\test_metrics.json
Test-Path "C:\Users\anand\Downloads\archive\Original\Benign\WBC-Benign-014.jpg"
.\.venv\Scripts\python.exe main.py predict --image "C:\Users\anand\Downloads\archive\Original\Benign\WBC-Benign-014.jpg"
```

Each `Test-Path` should print `True`. The last command should print `Using device: cpu` and JSON containing `predicted_class`, `predicted_label`, `confidence`, and both probabilities. Also open the notebook once before the meeting and confirm that the plots render.

| Symptom | Check / fix without changing project code |
|---|---|
| `python` invokes a different installation | Use `.\.venv\Scripts\python.exe` explicitly from the project root. |
| PowerShell refuses `Activate.ps1` | Skip activation and call the venv Python directly. |
| `ModuleNotFoundError` | Confirm `.venv` exists and dependencies were installed as in `README.md`; use the venv interpreter. |
| Image `FileNotFoundError` | Confirm the external `C:\Users\anand\Downloads\archive\Original` directory and exact filename; quote paths with spaces. |
| Checkpoint `FileNotFoundError` | Confirm `models/best_efficientnet_b0.pth` on this local machine; it is excluded from GitHub by `.gitignore`. Do not try a live retrain. |
| Notebook asks for kernel / shows blank newly run output | Select `.venv` kernel. The committed notebook already embeds prior figures; reopening it is sufficient for showing saved results. |
| CPU prediction seems slow | Model loading and first inference can take seconds on this machine; let the command finish. |

**If live inference fails at the last minute:** show the already executed notebook, `test_metrics.json`, confusion-matrix PNG, and sample-prediction PNG. Explain honestly that these are saved outputs of the completed run, not a live inference. Do not claim Grad-CAM or a web interface exists yet.
