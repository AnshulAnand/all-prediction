# Dataset location

Phase 1 reads original images directly from `C:\Users\anand\Downloads\archive\Original`.
Do not copy the dataset into this repository. `Segmented` is reserved for a future comparison.

`data/splits/image_splits.csv` records the fixed seed 42 stratified image-level split.
The available filenames are sequential within class and contain no patient identifier;
therefore patient-level separation cannot be verified. This can inflate measured performance.

## Hierarchical extension

Subtype labels are derived in a copy by src.subtype_data: Early=0, Pre=1, Pro=2. Ground-truth ALL counts are1926/412/414. Do not regenerate or edit the original binary manifest.
