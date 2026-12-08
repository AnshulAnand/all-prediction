# Completion checklist

## Final project status

- [x] Phase 1 — EfficientNet-B0: data preparation/preprocessing, transfer learning, recorded training, evaluation and single-image inference completed.
- [x] Phase 2 — Explainable AI using Grad-CAM: native logit-gradient attribution, overlays and unified CLI integration completed.
- [x] Phase 3 — Comparative Model Analysis: from-scratch CNN, actual evaluation and descriptive paired comparison completed.
- [x] Final academic demonstration is the unified CLI prediction pipeline.
- [x] No additional feature, model architecture, training or split change was made during this audit.

## Verification results

- [x] Both saved checkpoints load strictly and metadata agree with the three-epoch histories.
- [x] Lowest validation loss selects epoch 3 for both models; test data do not select the checkpoint.
- [x] All 3,256 Original images are readable and match manifest paths and class mapping.
- [x] Each model's 489 saved test predictions align exactly with held-out paths and ground-truth labels.
- [x] Accuracy, precision, recall, F1, specificity, balanced accuracy, FPR and FNR recompute from actual confusion counts.
- [x] Existing comparative metrics, parameter counts and checkpoint byte sizes match the audited values.
- [x] Both class examples and explicit alternative Grad-CAM targets pass real smoke checks without changing class probabilities beyond 1e-6.
- [x] Repeated attribution leaves no hooks; model state and parameter gradient buffers are unchanged.
- [x] Twelve core tests pass. Only baseline and Grad-CAM test modules were discovered.
- [x] Plain CLI and enabled visualization-generation CLI commands executed successfully; actual commands/results are in `audit/cli_smoke.json`.
- [x] Saved notebooks were inspected without executing preparation/training cells; no saved error outputs were found.
- [x] All 86 original core experiment files have matching before/after SHA-256 hashes.
- [x] All 38 figure files exist; PNGs decode, SVGs parse, source copies are byte-identical, and captions index every figure.
- [x] Nine Mermaid graph sources have matching PNG/SVG conceptual exports.
- [x] All local figure links resolve; structured JSON parses with no NaN/Infinity.
- [x] Evidence is limited to the three core ML phases with source-grounded figures and verification records.
- [x] Measured/derived values are identified and unexecuted research is labelled as future work.
- [x] `GENERATED_FILES.txt` provides the complete package inventory.
- [x] The complete directory is packaged as `report_assets.zip`; archive CRC/readback and per-file byte identity are verified by the packaging script.

## Included academic deliverables

`PROJECT_FINAL_SUMMARY.md`, `FINAL_RESULTS.md`, `ARCHITECTURE.md`,
`EXPERIMENT_DETAILS.json`, `FIGURE_INDEX.md`, `VIVA_GUIDE.md`, `REFERENCES.md`,
`PRESENTATION_CONTENT.md`, this checklist, `figures/`, `diagrams/`,
`source_data/`, `audit/`, `GENERATED_FILES.txt` and `PACKAGE_MANIFEST.json`.

The presentation outline contains 18 slides. The viva guide contains 73 questions
with short and technical answers. Figure exports include 20 experimental/derived
charts and attribution figures plus nine architecture graphs in PNG and SVG.
This package is report-writing evidence, not a completed formatted thesis or slide deck.
The checkpoint-selection unit test uses mocked epoch outcomes; its two printed
epoch rows are fixtures, not an additional trained model or experiment.

## Missing or unverifiable information

- Exact local dataset download URL/receipt, archive version/checksum and primary-source license are unavailable. The matching public DOI/citation is independently corroborated, with the qualification documented in REFERENCES.md.
- Patient identities and patient-separated performance are unavailable; published subject counts are not treated as locally verified identities.
- Exact historical EfficientNet CPU identity, thread count and detailed package versions were not logged. Saved CPU evidence is distinguished from the current audit environment.
- Student, supervisor and institution details were not supplied and remain null.
- No repeated-seed variance, patient-independent significance, external/clinical validation, calibration, localization ground truth, FLOPs, inference latency, energy or peak-memory benchmark exists.
- The three-epoch CNN budget does not establish its maximum performance.
- Diagram exports share graph definitions with Mermaid sources but were rendered with Matplotlib rather than a native Mermaid renderer; syntax is supplied for future native rendering.

## Scientific interpretation

EfficientNet has stronger overall and Benign-specific results in these runs.
Both models detect 413/414 ALL images, but miss different Pre-source images.
Their equal recall conceals 6 versus 48 false positives. Architecture and
pretraining differ, so this is a descriptive experiment comparison, not a causal
pretraining result. Images may share patients across splits. Softmax scores are
uncalibrated, and Grad-CAM does not validate malignant-cell localization or
medically meaningful reasoning. No independent clinical validation was performed.
The project remains an academic image-screening prototype.
