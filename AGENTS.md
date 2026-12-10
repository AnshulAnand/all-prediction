# Project memory for Codex

- Goal: academic hierarchical microscopic-image screening; preserve Stage 1 binary Benign=0/ALL=1. Never make clinical diagnostic claims.
- Phase 1 priority: real EfficientNet-B0 results from `C:\Users\anand\Downloads\archive\Original`; do not use `Segmented` yet.
- `Early`, `Pre`, and `Pro` map to ALL for Stage 1 only. Stage 2 maps Early=0, Pre=1, Pro=2; final categories are Benign=0, Early=1, Pre=2, Pro=3. Preserve source_class and never change binary constants globally.
- Filenames are class plus sequential number, with no reliable patient IDs. Use/reuse `data/splits/image_splits.csv`; describe patient leakage risk plainly.
- CPU-first on Windows; `NUM_WORKERS=0`. Keep code in `src/` and notebook as a thin experiment record.
- Do not fabricate metrics. Test set stays held out until evaluation; best checkpoint uses validation loss.
- Before future changes, inspect `README.md`, `src/config.py`, and current metrics/manifest. The historical v1 academic scope is three completed phases: Phase 1 EfficientNet-B0; Phase 2 Grad-CAM with unified CLI prediction; Phase 3 custom CNN comparative model analysis.
- Phase 3 is completed: preserve `outputs/custom_cnn/`, `outputs/comparison/` and both experiment notebooks, along with all Phase 1 artifacts.
- Phase 2 uses `src.predict.infer_image` for path/PIL in-memory prediction and optional Grad-CAM. The final academic demonstration is the unified CLI. Do not duplicate preprocessing. Serialize calls when sharing one model across concurrent requests.
- Grad-CAM targets EfficientNet `features.8` (post-activation 1280x7x7 output). Keep eval mode, enable input gradients for the frozen backbone, use class-logit gradients and remove hooks in `finally`. Never train or change weights for explanations.
- `predict --image PATH` stays unchanged; `--gradcam` saves a fresh directory under `outputs/gradcam/`. `--target-class Benign|ALL` changes only the explanation. `--show` uses the Windows PNG viewer rather than Matplotlib Agg.
- Grad-CAM is model attribution, not validated malignant-cell localization; softmax confidence is uncalibrated. Preserve report evidence under `outputs/gradcam/report_examples/`; regenerate only into a new run directory.
- The standalone local utility is unrelated to final academic scope: `.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py`. Preserve its files, but do not describe it as a milestone or include its content, technology, documentation, screenshots or validation records in final academic evidence. Do not perform utility testing/development during a core academic audit.
- `src.app_support.ModelRuntime` serializes inference and in-memory figure generation with an RLock. Streamlit caches the complete runtime by checkpoint path and modification time; results stay in per-session state. Use this runtime for shared-model app requests so temporary Grad-CAM hooks cannot overlap.
- Uploads are JPEG/PNG, maximum 10 MB and 20 megapixels. Ground truth is displayed only for held-out report examples validated against the manifest. Read saved dashboard statistics dynamically; missing data stays unavailable.
- Academic evidence lives in `report_assets/`, packaged as `report_assets.zip`. The historical v1 package is immutable. Versioned v2 evidence adds the hierarchical extension to the three core phases; all academic evidence remains self-contained with no reference to the unrelated utility.
- Run core tests with separate discovery patterns `test_baseline.py` and `test_gradcam.py`; never run application-specific tests as academic verification. No audit may retrain models, regenerate splits or replace original results.
- Keep measured statistics distinct from derived metrics. Identical ALL recall (413/414) masks specificity 69/75 versus 27/75; false negatives are different images (Pre-153 versus Pre-414). Three CNN epochs do not establish optimal CNN performance. Comparisons are descriptive, not causal or patient-independent significance claims.
- Dataset public-citation matching does not prove local archive version/license or patient membership. Use explicit unavailable values for historical hardware, provenance or unexecuted experiments. Record hashes before/after audits and preserve all completed checkpoints, manifests, histories, metrics, predictions and figures.


## Completed hierarchical major-project extension

- The user authorized this extension beyond historical v1 scope. Read docs/14_HIERARCHICAL_CLASSIFICATION.md and report_assets_v2/FINAL_RESULTS.md for current behavior.
- Use src.tasks immutable contracts, src.subtype_data for copied manifest projections, and src.inference_core for shared preprocessing. Never resplit or call prepare for this extension.
- Stage 2 is a separate ImageNet EfficientNet-B0; never replace Stage 1 or initialize subtype training from the binary checkpoint. Existing custom CNN remains binary.
- Completed subtype family: outputs/subtype/experiment_20261210/. Initial3, continuation to head10, fine-tuning5. Validation loss selected fine_tune epoch4. Preserve all these artifacts for future changes.
- Current selection: outputs/subtype/experiment_20261210/selection.json. Load explicitly and validate task, ordered classes, preprocessing, manifest and checkpoint hashes. Do not select by newest directory or test metrics.
- Standalone subtype: 411/414 correct; hierarchy: 479/489. Errors: six Stage 1 FP, one Stage 1 FN, three subtype errors. Stage 2 invoked419 times. Do not conflate denominators or call these patient-level accuracy.
- src.hierarchical.infer_hierarchical_image is the in-memory service; HierarchicalRuntime caches an isolated pair under one RLock. src.app_support.HierarchicalAppRuntime holds that lock through paired rendering. Binary and hierarchical caches never share model instances behind different locks.
- predict --image stays binary; --subtype opts in. --target-class remains binary; --binary-target-class is its mutually exclusive alias. --subtype-target-class requires --subtype --gradcam. Benign gates skip subtype even with an explicit subtype target.
- Conditional scores P(subtype|ALL) remain separate from Stage 1 scores. Product scores exist only when subtype runs; hard routing remains the decision policy. Scores are uncalibrated.
- Grad-CAM supports explicit num_classes with binary default2 and features.8 for both models. Keep eval/input gradients/autograd.grad/finally cleanup. Never change weights or buffers for explanations.
- The existing interface defaults to binary with opt-in hierarchy. Its technical validation remains separate from academic ML tests and evidence; do not include its screenshots/content in report_assets_v2.
- Preserve original report_assets/ and ZIP; current package is report_assets_v2/ and report_assets_v2.zip. New scripts audit_hierarchical.py, build_hierarchical_assets.py and verify_hierarchical_package.py do not overwrite v1.
- Original notebook01 has an unconditional prepare cell: do not Run All. New notebook03 is a read-only artifact record; no training/evaluation is triggered by its cells.
- Core verification now includes test_baseline.py, test_gradcam.py, test_subtype.py, test_hierarchical.py and test_hierarchical_cli.py separately. Interface tests test_streamlit_app.py/test_hierarchical_app.py stay outside academic verification.
- Baseline preservation snapshot protects178 pre-existing files at outputs/hierarchical_audit/implementation_20261210/preservation_before.json. Future work must snapshot completed v2 artifacts as well before modifying code.
- Early/Pre/Pro are dataset subtype categories, never chronological cancer stages. Publisher abstract3562 versus local3256 is unresolved; local provenance/license/patient identities remain unavailable.
- Optional subtype CNN/direct four-class model are unexecuted research. Do not imply they exist or that high image-level scores establish clinical validity.
