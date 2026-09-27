---
name: all-experiment
description: Extend or rerun this project's ALL-versus-benign microscopic-image experiment, including its reproducible split, EfficientNet evaluation, and later model comparison.
---

# ALL experiment

Read the project `AGENTS.md` and `README.md` before changing the experiment. Reuse `src/` modules and the saved split manifest. If a split must change, record the reason and seed, then retrain before comparing metrics. Keep `Early`, `Pre`, and `Pro` mapped to binary ALL while retaining their source subtype metadata.

Use the original images for Phase 1. Report actual checkpoint epoch, held-out confusion matrix, ALL recall, false negatives, and the image-level split limitation. Never infer patient-level independence from the sequential filenames. Treat predictions and future Grad-CAM as academic image-screening outputs only.

When adding the Phase 3 baseline, use the same test manifest and evaluation definitions. When adding Phase 2, import `src.predict` for inference rather than duplicating transforms or checkpoint loading.
