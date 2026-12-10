# Hierarchical B-ALL dataset subtype extension

The original three-phase binary mini-project is preserved. A separate three-class
EfficientNet-B0 now classifies predicted ALL images as Early, Pre or Pro. These
dataset subtype names must not be described as chronological cancer progression.

## Data and architecture

`src.tasks` defines independent ordered contracts: binary Benign/ALL; subtype
Early/Pre/Pro; final Benign/Early/Pre/Pro. `src.subtype_data.derive_subtype_frame`
filters ground-truth ALL rows and assigns subtype labels in a DataFrame copy.
It never writes `data/splits/image_splits.csv`. Counts are 1926 train, 412 validation
and 414 test. The complete hierarchy evaluates the existing 489-image test set.

Both stages use RGB224 and the original deterministic transforms. Stage 2 begins
with ImageNet EfficientNet-B0 weights and a new Dropout(0.2), Linear(1280,3) head.
It does not initialize from the binary checkpoint. Final features are 1280x7x7.
The binary custom CNN remains a separate preserved comparison.

## Actual training protocol

The completed run is `outputs/subtype/experiment_20261210/`. Seed42, batch16,
workers0, AdamW weight decay0.01 and unweighted cross entropy are used. Initial
head training ran three epochs at LR0.001; continuation restored the last model,
optimizer and RNG state and ran epochs4–10. The initial experiment remains intact.
Fine-tuning loaded the best head checkpoint, unfroze features.7/features.8 and the
head, reset seed42 and used a new AdamW at LR0.00001 for five epochs.

Every strictly lower validation loss saves a candidate. Early stopping uses an
improvement threshold0.0001 with continuation patience3 and fine-tuning patience2.
The initial phase has no early stopping. The final selected checkpoint is
fine-tuning epoch4: validation loss0.030862468086834093, accuracy0.9927184466019418.
The selection file was frozen before test evaluation. Test scores did not select
epochs or hyperparameters. Frozen feature parameters still allow BatchNorm
running-statistic updates under the inherited train-mode policy.

## Actual held-out results

| Task | Images | Correct | Accuracy | Macro F1 | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Standalone known-ALL subtype | 414 | 411 | 99.2754% | 99.3174% | 99.3197% |
| Complete hard-gated hierarchy | 489 | 479 | 97.9550% | 97.6941% | 97.3173% |

Subtype matrix, order Early/Pre/Pro: `[[146,2,0],[1,144,0],[0,0,121]]`.

Hierarchy matrix, order Benign/Early/Pre/Pro:
`[[69,4,2,0],[0,146,2,0],[1,1,143,0],[0,0,0,121]]`.

Stage2 executes419 times: 413 correctly routed ALL plus six Benign false positives.
The final ten errors comprise six binary false positives, one binary false
negative and three subtype errors. Gate errors cannot be repaired by Stage2.
These are different evaluation tasks and their accuracies are not equivalent.

The selected subtype model has4,011,391 total parameters and1,133,235 trainable
parameters during fine-tuning. Inference reloads frozen features, leaving3,843
parameters with requires_grad=True; that flag is not a claim that inference trains.
Checkpoint bytes include optimizer state and metadata.

## In-memory interfaces and concurrency

`src.predict.infer_image` retains its binary signature and result fields.
`src.inference_core` owns the shared RGB conversion, preprocessing, checkpoint
validation and task-specific forward computation. No transforms are duplicated.

```python
from src.hierarchical import HierarchicalRuntime
runtime = HierarchicalRuntime()  # explicit default selection, lazy subtype load
result = runtime.infer(pil_image_or_path, gradcam=True,
                       binary_target="ALL", subtype_target="Pre")
```

`infer_hierarchical_image` is the reusable in-memory function for supplied model
instances. `HierarchicalRuntime` caches its isolated model pair and serializes
requests with one RLock. Callers supplying shared raw model instances must provide
equivalent serialization. No inference function saves files or displays windows.

The result contains `binary`, `subtype`, `final`, `combined_scores`, `original`,
score semantics and model provenance. Stage1 exposes logits, confidence and two
scores. Stage2 exposes conditional confidence and all three conditional scores
only when invoked; otherwise fields are null with a skip reason. Arrays/PIL images
remain in memory; the export adapter serializes scalars and artifact paths.

On an ALL gate, products P(ALL)*P(subtype|ALL) plus P(Benign) sum approximately to
one. The primary classification remains the hard gate; maximum product score can
produce a different category. A Benign gate does not run Stage2 to populate scores.
Scores are uncalibrated and are not clinical disease probabilities.

## Grad-CAM

Both models use `features.8`. A selected raw class logit's gradients are spatially
averaged over each activation channel, then weight the maps before ReLU and
zero-safe normalization. Input gradients enable frozen-backbone attribution.
Evaluation mode is preserved, hooks are removed in finally, and optimizer steps
never occur. Each invoked stage uses one forward pass for prediction and Grad-CAM.
Binary and subtype targets change explanations only. Benign decisions skip subtype
attribution even if an explicit subtype target was requested.

Paired exports contain the original image, binary heatmap/overlay and subtype
heatmap/overlay where invoked. Missing panels explicitly show the skipped stage.
Maps are independently normalized; their colors are not absolute cross-model
importance values. They do not establish malignant-cell localization or medical
reasoning. Report cases are selected from measured predictions; absent error
categories are recorded as unavailable.

## CLI demonstration

From the repository root in Windows PowerShell:

```powershell
.venv\Scripts\python.exe -B main.py predict --image "PATH"
.venv\Scripts\python.exe -B main.py predict --image "PATH" --subtype
.venv\Scripts\python.exe -B main.py predict --image "PATH" --subtype --gradcam --show
.venv\Scripts\python.exe -B main.py predict --image "PATH" --subtype --gradcam --binary-target-class ALL --subtype-target-class Pre
```

The default selection is
`outputs/subtype/experiment_20261210/selection.json`. Override it with `--selection`.
The old `--target-class Benign|ALL` remains an alias for the binary target; do not
supply both binary-target options. Targets and `--show` require `--gradcam`.
`--show` uses the Windows PNG viewer, independent of Matplotlib's Agg backend.

Training into a new family only:

```powershell
.venv\Scripts\python.exe -B main.py train-subtype --run-dir outputs/subtype/NEW_ID --protocol bounded --epochs 3 --stop-after initial
.venv\Scripts\python.exe -B main.py train-subtype --run-dir outputs/subtype/NEW_ID --protocol bounded --epochs 3 --resume --stop-after selection
.venv\Scripts\python.exe -B main.py evaluate-subtype --selection outputs/subtype/NEW_ID/selection.json
.venv\Scripts\python.exe -B main.py evaluate-hierarchy --selection outputs/subtype/NEW_ID/selection.json
.venv\Scripts\python.exe -B main.py hierarchy-examples --evaluation-dir outputs/hierarchical/EVALUATION_ID
```

Existing completed runs cannot be overwritten. A separate `--protocol initial`
supports configurable initial epochs without automatically adding fine-tuning.
Never use `prepare`, `all`, old training/evaluation commands or the first notebook's
preparation cell merely to demonstrate saved results.

## Artifacts and evidence

Subtype artifacts are under `outputs/subtype/experiment_20261210/`; hierarchical
evaluation is under `outputs/hierarchical/evaluation_20261210T110111_fd292ae7/`.
Prediction exports use unique directories under `outputs/hierarchical_gradcam/`.
The audit is `outputs/hierarchical_audit/implementation_20261210/`.

`notebooks/03_hierarchical_classification.ipynb` reads actual saved evidence without
training or evaluation. The original two notebooks retain their outputs unchanged.
`report_assets_v2/` and `report_assets_v2.zip` are new, self-contained academic
evidence; `report_assets/` and its ZIP remain historical v1. The original report
scripts retain fixed v1 destinations; use the new hierarchical scripts for v2.

## Limitations and optional studies

The split is image-level with unknown patient membership and possible leakage.
The existing test set is reused, class imbalance remains, one seed was used, and
training was bounded. There is no independent external/clinical validation,
calibration or patient-separated performance estimate. The public associated
paper's abstract reports3562 images while the local archive contains3256; exact
archive version/license and this discrepancy remain unresolved.

A three-class custom CNN and a direct four-class EfficientNet are optional future
comparators, not executed studies. Neither should replace the hard hierarchy or
be presented as already completed. This is an academic image-screening prototype.
