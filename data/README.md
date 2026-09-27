# Dataset location

Phase 1 reads original images directly from `C:\Users\anand\Downloads\archive\Original`.
Do not copy the dataset into this repository. `Segmented` is reserved for a future comparison.

`data/splits/image_splits.csv` records the fixed seed 42 stratified image-level split.
The available filenames are sequential within class and contain no patient identifier;
therefore patient-level separation cannot be verified. This can inflate measured performance.
