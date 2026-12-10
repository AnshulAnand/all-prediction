# Implemented hierarchical extension

- Separate three-class ImageNet EfficientNet-B0; preserved binary gate and CNN.
- Real CPU experiment:3 initial +7 continuation +5 fine-tuning epochs.
- Selected fine_tune epoch4 by validation loss0.030862468086834093.
- Standalone subtype411/414 correct; accuracy99.2754%, macroF1 99.3174%.
- Hard hierarchy479/489 correct; accuracy97.9550%, macroF1 97.6941%.
- Errors:6 gate FP,1 gate FN,3 subtype errors. Stage2 invoked419 times.
- Recorded train+validation epoch time:788.247915 seconds.
-22 core tests,8 separate interface tests and14 actual CLI smoke commands passed.
- All178 historical artifacts retain SHA-256 identity; no split regeneration or binary retraining.
-138 package files,83 figures,9 new Mermaid diagrams; read-only notebook executed8 cells without errors.
- Package:report_assets_v2.zip. Original report_assets/ and ZIP remain unchanged.

## Entry points

`.venv\Scripts\python.exe -B main.py predict --image PATH` preserves binary behavior.
Add `--subtype --gradcam` for the hierarchy and both model explanations.
Use `--binary-target-class Benign|ALL` and `--subtype-target-class Early|Pre|Pro` to change attribution only.
The existing interface defaults to binary and offers opt-in Hierarchical subtypes.

## Actual commands and files

See commands.json, completion_commands.json, cli_smoke.json and GENERATED_FILES.txt in this directory.
Core audit:verification.json/core_tests.txt; separate interface verification:outputs/hierarchical_interface_validation/implementation_20261210/verification.json.
Academic evidence:report_assets_v2/GENERATED_FILES.txt and PACKAGE_MANIFEST.json.

## Limits

Image-level split, possible patient leakage, reused test data, imbalance, single seed and bounded training remain. Scores are uncalibrated; Grad-CAM is not validated localization. No external or clinical validation exists. No Pro subtype error occurred, so that report category is unavailable. Local archive version/license/patient identities and the publication's3562-versus-local3256 discrepancy remain unresolved. Optional subtype CNN/direct-four-class experiments were not executed. New checkpoint files follow the repository's local-artifact convention and are Git-ignored; keep the local experiment directory when transferring executable models.
