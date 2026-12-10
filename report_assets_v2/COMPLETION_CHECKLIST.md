# Completion checklist

- [x] Original three-phase binary project preserved, including both checkpoints and notebooks.
- [x] Hierarchical extension implements a separate three-class ImageNet EfficientNet and hard routing.
- [x] Existing manifest reused; subtype mapping and exact 1926/412/414 allocation verified.
- [x] Initial three epochs, continuation through ten head epochs, and five fine-tuning epochs executed.
- [x] Validation loss selected fine-tuning epoch 4; selection frozen before final evaluation.
- [x] Standalone subtype results cover 414 ground-truth ALL images; hierarchy covers all 489 test images.
- [x] Metrics recomputed from actual ordered prediction CSVs with documented averaging.
- [x] Gate errors, subtype errors and correct outcomes sum to 489; Stage 2 invoked 419 times.
- [x] Existing binary predictions reproduced; original CLI remains usable without subtype artifacts.
- [x] Actual paired Grad-CAM examples generated; unavailable categories explicitly identified.
- [x] Finite maps, valid targets, prediction invariance, model-state preservation and hook cleanup verified.
- [x] 22 core tests passed. Unit-test epoch rows are fixtures, not additional experiments.
- [x] New artifact-reading notebook executed; original notebooks not executed or modified.
- [x] 83 figure files and 9 new diagram sources validated; local figure references resolve.
- [x] All 178 protected original files retain their SHA-256 hashes.
- [x] JSON is valid and all metrics, class orders and source records are internally checked.
- [x] Versioned evidence is self-contained and contains no unrelated interface evidence.
- [x] ZIP readback and per-file identity are checked by the packaging command.

## Remaining limitations and unavailable information

- Splitting is image-level, not patient-level; patient overlap and optimistic performance cannot be ruled out.
- The same test set was reused from the mini-project; it is not a new independent dataset.
- Class imbalance requires class-specific and balanced metrics alongside accuracy.
- The experiments use one seed and short bounded budgets; neither architecture is shown to achieve its maximum performance.
- Architecture, pretraining and training budgets differ; comparisons are descriptive, not causal or patient-independent significance claims.
- Hard gating propagates Stage 1 errors and prevents subtype analysis of missed ALL images.
- Softmax and product scores are uncalibrated model outputs, not clinical certainty.
- Grad-CAM is model attribution, not validated malignant-cell localization or proof of medically meaningful features.
- No external dataset, patient-separated or clinical validation has been performed.
- Exact local archive version, license and patient membership are unverified; publisher abstract reports 3562 images versus 3256 local Original images.
- Historical binary EfficientNet CPU identity and detailed software versions were not recorded.
- This remains an academic microscopic-image screening prototype, not a clinical diagnostic system.

Student, supervisor and institution details remain unavailable. Optional subtype CNN and direct four-class models were not trained. No latency, memory, FLOPs, calibration, external validation or repeated-seed study is claimed. Diagram exports use Matplotlib with companion Mermaid source. The earlier continuation console denominator was displayed as the number of additional epochs; saved epoch indices and the preserved protocol correctly identify epochs 4–10.
