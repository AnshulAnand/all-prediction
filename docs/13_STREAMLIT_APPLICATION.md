# Phase 2B: local Streamlit academic application

## Launch and dependencies

From Windows PowerShell:

```powershell
cd "C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection"
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Open `http://127.0.0.1:8501` in Chrome or Edge. Leave PowerShell running; Ctrl+C
stops the server. No virtual-environment activation is necessary. Streamlit
1.68.0 was installed and tested in the existing Python 3.13.2 environment.
`requirements.txt` adds `streamlit>=1.50,<2`; `pip check` reports no broken requirements.

`.streamlit/config.toml` selects a light teal/blue theme, loopback-only binding,
a 10 MB upload limit, no file watching, and disabled usage telemetry. There is no
React/FastAPI service, database, authentication or deployment configuration.

## Interface and implementation

`app/streamlit_app.py` is a wide-layout dashboard with three tabs:

1. **Image Analysis:** upload JPEG/PNG, or choose a manifest-verified true
   negative, true positive, false positive or false negative from existing
   Grad-CAM report records. Only dataset examples display ground truth. Select
   Predicted class, Benign or ALL as the attribution target and click Analyze
   Image. The result shows class, model confidence, both scores, explained class,
   original image, heatmap and overlay. Dark-to-yellow color interpretation is
   relative to each image; the 7x7 attribution grid is explained. Download
   combined visualization exports an annotated PNG generated entirely in memory.
2. **Model Performance:** loads current manifest and saved metric/history JSON
   on each rerun, with saved comparison metadata for parameter counts. It derives
   specificity and balanced accuracy from actual confusion matrices, sums
   recorded epoch durations, and obtains checkpoint sizes from current files.
   The tab shows dataset/source distribution, train/validation/test counts, all
   six requested model metrics, model-size/training-budget tables, and the saved
   comparison metric chart, training curves and side-by-side confusion matrices.
   An expander displays the existing four-case Grad-CAM report. Missing data is
   marked unavailable; no new evaluation is performed.
3. **About Project:** objective, dataset mapping, preprocessing, EfficientNet
   transfer learning, custom CNN, Grad-CAM, technologies, limitations and future
   scope. The academic-use notice is visible above every tab.

`src/app_support.py` is a small adapter, not a new inference implementation:

- `open_upload` checks extension, actual encoded format, nonempty content,
  maximum 10 MB, decode validity and maximum 20 million pixels. It returns RGB PIL.
- `create_runtime` calls the existing `src.predict.load_model`.
- `ModelRuntime.analyze` calls the existing `src.predict.infer_image`, always
  with Grad-CAM enabled. No preprocessing or attribution math is duplicated.
  It uses existing `draw_case` annotations to render a downloadable figure.
- `load_dashboard` reads artifacts dynamically and validates example paths,
  test membership and truth labels against the manifest. It discovers the most
  recently saved valid report record without rerunning the report generator.

Streamlit `cache_resource` caches one complete runtime per checkpoint path and
modification-time signature. A runtime-owned `threading.RLock` serializes the
whole inference-plus-render request across sessions. No concurrent request can
capture another request's activations through temporary hooks. Figure objects
are rendered in memory rather than saved through pyplot. Predictions and PNG
bytes live in per-session state, not a global prediction cache. Changing input,
target or checkpoint signature clears stale displayed results. Repeated Analyze
clicks reuse the model and run fresh inference. No optimizer steps or model
weights/buffers change.

The application never writes uploads, predictions, downloads or plots to the
experiment directories. A user's download is a normal browser download. Existing
CLI commands remain available. Optional model training and evaluation stay in
the CLI, outside the application.

References for the framework APIs used: [Streamlit resource cache](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource)
and [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest).

## Verification performed

Commands executed from the project root:

```powershell
.venv\Scripts\python.exe -m pip install "streamlit>=1.50,<2"
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.venv\Scripts\python.exe -B -m streamlit run app/streamlit_app.py --server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false --server.fileWatcherType none
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

The initial sandbox package download was blocked; the approved network-enabled
pip install succeeded. The server started normally, and both `/` and
`/_stcore/health` returned HTTP 200. AppTest rendered all three tabs with no
uncaught exceptions and showed the actual manifest counts: 3,256 total, 2,279
train, 488 validation, 489 test.

Application tests exercise all four real held-out cases, Benign and ALL targets,
repeated Analyze clicks, model-cache reuse, and stale-result clearing. They check
the displayed statistics against actual JSON, missing checkpoint/image messages,
invalid upload handling, real Benign/ALL files through the upload adapter, and
valid in-memory PNG downloads. A four-thread real-inference test shares one
runtime, verifies predictions/targets and confirms zero retained hooks plus
unchanged model state. Existing Phase 1/3 and Grad-CAM tests are also run.
All 18 tests passed. The original CLI prediction command was also executed and
returned the preserved Benign result at 96.9881% confidence.

The correct Benign example predicts Benign at 96.9881% model confidence; the
correct ALL example predicts ALL at 99.9425%. Explicitly selecting the opposite
attribution class changes the explanation while leaving classification intact.
Performance values are loaded from artifacts, not from these documentation
numbers. Upload-widget interaction itself was not exercised in a real browser;
the same upload-validation adapter was tested with real image bytes.

Before/after SHA-256 verification covers every pre-existing checkpoint, split,
notebook and experiment-output file. Validation-only records are written in a
new `outputs/app_validation/` directory, leaving prior experiment artifacts intact.
All 86 pre-existing artifact hashes matched. Exact records are in
`outputs/app_validation/preservation.json` and `outputs/app_validation/validation.json`.

## Screenshots and manual capture

No actual UI screenshots were generated. The browser automation connector
reported `The browser access host is unavailable`; native Chrome access then
reported `window is not a usable app window`. AppTest and live HTTP checks were
used to verify functionality, but these do not substitute for visual screenshots.

To capture the real application manually:

1. Launch the command above and open `http://127.0.0.1:8501`. Maximize the browser.
2. In Image Analysis choose Held-out example → Correct Benign → Analyze Image.
   Capture the prediction cards and three image panels as `01_benign_analysis.png`.
3. Choose Correct ALL; set the target to Benign to show explicit-class attribution,
   analyze, and capture as `02_all_explicit_target.png`.
4. Open Model Performance. Capture the metrics/chart as `03_model_performance.png`
   and the confusion matrices/report expander as `04_confusion_and_gradcam.png`.
5. Open About Project and capture `05_about_project.png`.

Use Windows Snipping Tool (Win+Shift+S) or the browser's screenshot feature and
save under a new `docs/screenshots/` directory. Do not replace experiment figures
with UI screenshots. Browser zoom can be adjusted to fit panels if necessary.

## Remaining limitations

This is a lightweight local demo. Each shared model processes attribution
requests serially; it is not a production multiuser service. Input format checks
cannot determine whether an uploaded image is a valid blood-smear image. Example
data and the checkpoint must exist locally; they are not bundled with a fresh
clone. Missing files are reported without initiating training. Cached resources
use file modification time rather than hashing the checkpoint on every rerun.

The underlying dataset is imbalanced and patient identities are unavailable,
so patient leakage remains possible. There is no external, patient-wise or
clinical validation. Grad-CAM is model attribution, not validated malignant-cell
localization, and softmax confidence is not calibrated disease probability.
The app is an academic image-screening prototype, not a diagnostic system.

## Hierarchical extension (technical utility only)

Binary remains the default. Opt-in Hierarchical subtypes mode shares the core inference pipeline, displays separate Stage1 and conditional Stage2 scores, exposes both attribution targets and downloads paired figures. A complete cached pair is serialized with one RLock. Cache identities include selection/checkpoint hashes and timestamps; changed inputs, targets or selection invalidate results. Saved subtype/hierarchical metrics appear in separate task sections. Missing artifacts remain unavailable; no training/evaluation is initiated. Application tests stay outside academic ML verification and the utility is excluded from academic evidence.
