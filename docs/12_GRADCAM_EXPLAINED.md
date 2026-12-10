# Phase 2A: Grad-CAM integrated with prediction

Phase 2A explains the existing epoch-3 EfficientNet-B0 checkpoint. It does not
retrain, choose a new classifier or change the completed Phase 1/3 experiments.
The upload application is the next phase; this phase supplies its inference API.

## Mathematics and selected layer

For selected class c, let y_c be its raw logit and A_k(i,j) the spatial output
of channel k in the selected late feature block. Grad-CAM computes:

```text
alpha_k^c = (1 / (H W)) sum_i sum_j [ d y_c / d A_k(i,j) ]
L^c(i,j) = ReLU( sum_k alpha_k^c A_k(i,j) )
```

`src/gradcam.py` implements this with `torch.autograd.grad`. The gradients are
of the class **logit**, not confidence, probability or cross-entropy loss.
Spatial averaging gives each channel's weight; their weighted sum is rectified.
The rectified map is shifted by its minimum and divided by its maximum to produce
relative values in [0,1]. A constant/zero map becomes zeros rather than dividing
by zero. Non-finite logits, activations, gradients and heatmaps raise clear errors.

Architecture inspection selected `model.features[8]`, named `features.8`:

```text
Conv2dNormActivation(
  Conv2d(320,1280,kernel_size=1,stride=1,bias=False)
  BatchNorm2d(1280)
  SiLU(inplace=True)
)
```

This is the final convolutional feature block before global average pooling.
Its post-activation output is `[1,1280,7,7]` for the project's `[1,3,224,224]`
input. Capturing the whole block avoids hooking an earlier tensor subsequently
modified by its in-place SiLU. This layer retains coarse spatial structure and
is directly connected to the final classifier through pooling. It was selected
from architecture, not by optimizing heatmaps against the held-out errors.

The 7x7 map is bilinearly resized to the original image's height and width and
clamped to [0,1]. Interpolation may leave its maximum slightly below 1. Each map
is normalized independently, so colors cannot compare attribution magnitude
across images or classes. `inferno` maps low values to dark colors and high values
to yellow. The RGB overlay is 60% original and 40% heatmap. A zero map returns an
unchanged RGB original as its overlay and is explicitly marked in metadata/figures.

## Gradient flow, model safety and execution flow

1. `src.predict.load_model` reconstructs EfficientNet without a download, restores
   the completed checkpoint and sets evaluation mode.
2. `infer_image` opens a path or copies a PIL image as RGB, then reuses
   `get_transforms(False)`: resize 224x224, tensor and ImageNet normalization.
3. For Grad-CAM, the input tensor is detached, cloned, and given
   `requires_grad=True`. Frozen feature parameters remain frozen; gradients can
   nevertheless flow from the class logit through the spatial feature maps.
4. A temporary forward hook captures `features.8`. One model forward supplies
   both prediction logits and the activations needed for explanation.
5. The predicted class is the larger logit/softmax score (ties choose Benign).
   Unless an explicit target was supplied, that predicted class is explained.
6. `autograd.grad` computes only the requested derivative. It does not accumulate
   gradients into parameter `.grad` buffers. There is no optimizer or weight update.
   `torch.enable_grad()` is active, and neither no-grad nor inference mode is used
   for this computation. Callers inside `torch.inference_mode()` receive an error;
   ordinary outer `no_grad` contexts are safely overridden for attribution.
7. The hook is removed in `finally`, including when forward/gradient validation
   fails. The model stays in eval mode, so BatchNorm buffers do not update.
8. The core returns in-memory data. CLI-only saving creates a unique directory,
   renders the report figure and returns JSON metadata and file paths. `--show`
   uses `os.startfile` to open the generated PNG in Windows' registered viewer;
   it does not rely on `plt.show()` under the project's Agg backend.

Temporary hooks assume one inference call at a time per shared model. The upcoming
Streamlit application should cache the model and serialize access to it across
concurrent requests, or use independent model instances.

## Public API and commands

```python
from src.predict import load_model, infer_image

model, device = load_model()
result = infer_image(pil_image_or_path, model=model, device=device,
                     gradcam=True, target_class=None)
```

`target_class` accepts `None`, `Benign`/`ALL` (case-insensitive in Python), or 0/1.
The return dictionary includes `predicted_class`, `predicted_label`, `confidence`,
both `probabilities`, `original` (RGB PIL), `heatmap` (float32 HxW NumPy array),
`overlay` (RGB PIL), `explained_class`, and `gradcam` metadata. Without attribution,
heatmap/overlay/explained-class/metadata are None. The API has no CLI argument,
saving or display dependency. `predict_image` remains a backwards-compatible
wrapper returning exactly its original four JSON fields.

Commands executed from the project root using the existing virtual environment:

```powershell
.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.venv\Scripts\python.exe -B main.py predict --image "C:\Users\anand\Downloads\archive\Original\Benign\WBC-Benign-014.jpg"
.venv\Scripts\python.exe -B main.py predict --image "C:\Users\anand\Downloads\archive\Original\Benign\WBC-Benign-014.jpg" --gradcam
.venv\Scripts\python.exe -B main.py predict --image "C:\Users\anand\Downloads\archive\Original\Early\WBC-Malignant-Early-009.jpg" --gradcam --target-class ALL
.venv\Scripts\python.exe -B main.py predict --image "C:\Users\anand\Downloads\archive\Original\Early\WBC-Malignant-Early-009.jpg" --gradcam --target-class Benign
.venv\Scripts\python.exe -B -m src.gradcam_report
```

Optional display usage (viewer dispatch is tested with a mock; no viewer was
opened during the automated tests):

```powershell
python main.py predict --image "C:\path\to\cell.jpg" --gradcam --show
python main.py predict --image "C:\path\to\cell.jpg" --gradcam --target-class Benign
```

Target/display flags require `predict --gradcam`. Explicit target selection
changes the explanation only; predicted class and both scores remain unchanged.

## Saved artifacts and actual held-out evidence

Every saved explanation contains `original.png`, `heatmap.png`, `overlay.png`,
`visualization.png`, and `prediction.json`. PNG heatmaps are RGB inferno encodings;
the quantitative float map is returned by the core API, not reconstructed from PNG.
JSON includes target layer, activation shape, zero-map flag, numeric range,
explained class, optional ground truth, source and all generated file paths.
Timestamp plus random suffix directories prevent collisions even for identical
filenames. Directories inherit workspace permissions so the Windows viewer can
open files produced by a sandbox account.

Initial CLI output directories under `outputs/gradcam/`:

- `WBC-Benign-014_20261208T145902_p02742cp/`
- `WBC-Malignant-Early-009_20261208T145910_zdcrkiro/`
- `WBC-Malignant-Early-009_20261208T150248_b34b9c07dd75/` (explicit Benign target)

The report run is
`outputs/gradcam/report_examples/report_examples_20261208T145927_t7prpo9u/`.
It contains `heldout_predictions.csv` (all 489 actual EfficientNet predictions),
`report_examples.json`, the combined 200-dpi `report_examples.png`, and four
category subdirectories, each with a unique image run and the five artifacts.
JSON enumerates every exact path. The report scan recomputed `[[69,6],[1,413]]`
and checked all metrics against saved Phase 1 JSON without overwriting it.

Cases were selected as the first manifest-ordered actual prediction in each
category, not inferred from the source filename or CNN predictions:

| Case | Image | Dataset truth | Predicted/explained | Model confidence |
|---|---|---|---|---:|
| Correct Benign | WBC-Benign-014.jpg | Benign | Benign | 96.9881% |
| Correct ALL | WBC-Malignant-Early-009.jpg | ALL (Early) | ALL | 99.9425% |
| False positive | WBC-Benign-059.jpg | Benign | ALL | 58.4051% |
| False negative | WBC-Malignant-Pre-153.jpg | ALL (Pre) | Benign | 58.6592% |

The error explanations deliberately target the model's prediction, not the true
class. The figures annotate ground truth, predicted class, model confidence and
explained class. All four maps have nonzero spatial contrast. Some bright regions
appear near image peripheries/background; these maps do not establish which cells
are malignant or what biological feature the model has learned.

## Validation and limitations

Tests cover plain versus explained Benign/ALL probabilities within 1e-6, exactly
one forward for attribution, repeated explicit-class calls without accumulated
hooks, cleanup on failure, unchanged model parameters/buffers/gradient flags,
absent parameter-gradient accumulation, finite maps in [0,1], original-size RGB
outputs, non-square RGBA uploads, zero maps, invalid files/targets, non-finite
values and collision avoidance. An independent analytical CAM using the final
linear head's weights matches the logit-gradient result at this GAP/linear layer.
All 12 unit tests pass. Windows viewer dispatch is mocked in tests.
Pre-existing checkpoint, split, notebook and output files are SHA-256 checked;
the preservation record is saved separately under `outputs/gradcam/`.
`outputs/gradcam/artifact_index.json` enumerates all generated paths, while
`validation.json` records final checks and `preservation.json` stores before/after
hashes for every pre-existing experiment artifact.

Grad-CAM is a model attribution technique, not a clinically validated method for
localizing malignant cells. Coarse 7x7 maps, interpolation and per-image scaling
can make outputs look more precise or confident than they are. They can reflect
staining, background or acquisition artifacts. There are no localization labels,
causal validation, expert localization scores or external clinical studies here.
Softmax confidence is not calibrated disease probability. Patient IDs remain
unavailable, and the underlying image-level split may contain patient overlap.
The report is descriptive post-evaluation evidence; do not tune the classifier
or target-layer selection against its test errors.

## Hierarchical extension

The binary implementation remains compatible. gradcam_forward now accepts keyword-only num_classes (default2). Both EfficientNet models use features.8. src.inference_core invokes the same implementation for two or three logits. A predicted ALL image receives separate binary and subtype explanations; a Benign gate skips subtype. See [current execution flow and results](14_HIERARCHICAL_CLASSIFICATION.md).
