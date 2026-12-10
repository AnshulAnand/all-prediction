# Local Streamlit application

Launch from the repository root:

```powershell
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Open `http://127.0.0.1:8501`. The three tabs provide image analysis, saved model
performance and project methodology. The app caches `src.app_support.ModelRuntime`,
which calls `src.predict.infer_image` under a shared RLock. This keeps temporary
hooks and rendering safe across sessions. Upload validation and dashboard readers
also live in `src/app_support.py`; model/preprocessing/Grad-CAM logic is reused.
Downloads are built in memory, and the app never trains, evaluates or saves over
experiment outputs. See `docs/13_STREAMLIT_APPLICATION.md` for validation details.

Use `src.gradcam_outputs` only when explicit file export is wanted. Grad-CAM is
model attribution, not validated malignant-cell localization. Softmax scores are
uncalibrated, and outputs are academic image screening rather than patient diagnosis.

## Hierarchical mode

Select Hierarchical subtypes explicitly; binary remains the default. The shared hierarchical runtime uses a separate cached model pair and one RLock through inference/rendering. Both target selectors affect attribution only. Performance sections read saved subtype and gated results. The utility never trains or evaluates datasets. Technical tests are separate from academic evidence. See docs/14_HIERARCHICAL_CLASSIFICATION.md.
