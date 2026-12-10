# Current status and future research

The original EfficientNet binary experiment, custom binary CNN comparison and native
Grad-CAM are complete and preserved. The hierarchical subtype extension is also
implemented and evaluated; it is no longer future work. Read
[the technical guide](14_HIERARCHICAL_CLASSIFICATION.md) and
[actual v2 results](../report_assets_v2/FINAL_RESULTS.md).

The binary model remains unchanged. A separate ImageNet EfficientNet-B0 predicts
Early/Pre/Pro only after an ALL gate. These are dataset subtype categories, not
chronological cancer-progression stages. Standalone subtype accuracy is99.2754%
on414 images; complete hierarchy accuracy is97.9550% on489 images. The same
image-level split is reused, with possible patient leakage.

Future research, not executed here:

- Authoritative patient IDs and group-separated splits; external validation.
- Multi-seed studies with uncertainty estimates and controlled training budgets.
- Calibration, expert attribution assessment and localization ground truth.
- A three-class from-scratch CNN subtype baseline.
- A direct four-class EfficientNet comparator, without replacing the hierarchy.
- A carefully controlled Original-versus-Segmented experiment.

No patient-level diagnostic performance, clinical validation or medically meaningful
attribution is established. The existing local interface is only a technical utility
and is excluded from academic evidence.
