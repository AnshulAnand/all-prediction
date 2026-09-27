# Project memory for Codex

- Goal: academic binary microscopic cell-image screening (Benign=0, ALL=1), never a clinical diagnostic claim.
- Phase 1 priority: real EfficientNet-B0 results from `C:\Users\anand\Downloads\archive\Original`; do not use `Segmented` yet.
- `Early`, `Pre`, and `Pro` all map to ALL. Preserve source folder for plots and stratification.
- Filenames are class plus sequential number, with no reliable patient IDs. Use/reuse `data/splits/image_splits.csv`; describe patient leakage risk plainly.
- CPU-first on Windows; `NUM_WORKERS=0`. Keep code in `src/` and notebook as a thin experiment record.
- Do not fabricate metrics. Test set stays held out until evaluation; best checkpoint uses validation loss.
- Before future changes, inspect `README.md`, `src/config.py`, and the current metrics/manifest. Phase 2 is app and Grad-CAM; Phase 3 is a simple CNN on the same splits.
