"""Local academic dashboard. Run with: python -m streamlit run app/streamlit_app.py"""
from pathlib import Path
import hashlib
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from PIL import Image
import streamlit as st

from src import config
from src.app_support import create_runtime, load_dashboard, open_upload
from src.gradcam import color_heatmap

st.set_page_config(page_title="ALL Image Screening | BTP", page_icon="🔬", layout="wide")
st.markdown("""
<style>
.stApp {background: #f5f8fc;}
.block-container {padding-top: 2rem; max-width: 1500px;}
h1,h2,h3 {color: #163552;}
[data-testid="stMetric"] {background: white; border: 1px solid #dce6ef; border-radius: 12px; padding: 14px;}
[data-testid="stMetricValue"] {color: #145e72;}
.project-eyebrow {color:#14788a; font-weight:700; font-size:.8rem; letter-spacing:.14em;}
[data-testid="stTabs"] button {font-size:1rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the trained EfficientNet model…")
def cached_runtime(checkpoint: str, modified_ns: int):
    return create_runtime(Path(checkpoint))


def saved_plot(relative: str, caption: str):
    path = ROOT / relative
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Saved figure unavailable: {relative}")


def analysis_tab(data):
    st.subheader("Explore a microscopic image")
    st.caption("EfficientNet-B0 · fixed trained checkpoint · class-specific Grad-CAM")
    controls, workspace = st.columns([1, 2.5], gap="large")
    image = actual_class = signature = None
    source_name = "uploaded_image"
    with controls:
        source = st.radio("Image source", ["Upload an image", "Held-out example"], key="source")
        if source == "Upload an image":
            upload = st.file_uploader("Microscopic image", type=["jpg", "jpeg", "png"],
                                      help="JPEG or PNG, up to 10 MB and 20 megapixels.")
            if upload is not None:
                try:
                    content = upload.getvalue()
                    image = open_upload(content, upload.name)
                    source_name = upload.name
                    signature = hashlib.sha256(content).hexdigest()
                except ValueError as error:
                    st.error(str(error))
        else:
            examples = data["examples"]
            if examples:
                selected = st.selectbox("Verified test example", list(examples), key="example")
                case = examples[selected]
                source_name = Path(case["path"]).name
                try:
                    path = Path(case["path"])
                    with Image.open(path) as opened:
                        image = opened.convert("RGB").copy()
                    actual_class = case["actual_class"]
                    signature = f"{path}:{path.stat().st_mtime_ns}"
                    st.info(f"Dataset ground truth: **{actual_class}**")
                    st.caption(f"{source_name} · held-out test split")
                except (OSError, ValueError) as error:
                    st.error(f"Example image unavailable: {error}")
            else:
                st.info("Verified example records are unavailable. Upload an image instead.")
        target = st.selectbox("Grad-CAM explained class", ["Predicted class", "Benign", "ALL"], key="target")
        st.caption("Changing the target changes attribution, not the classification decision.")
        checkpoint_available = config.MODEL_PATH.is_file()
        if not checkpoint_available:
            st.error("EfficientNet checkpoint is missing. Restore models/best_efficientnet_b0.pth to analyze images.")
        analyze = st.button("Analyze Image", type="primary", width="stretch", disabled=image is None or not checkpoint_available)

    checkpoint_stamp = config.MODEL_PATH.stat().st_mtime_ns if config.MODEL_PATH.is_file() else None
    active_key = (signature, target, actual_class, checkpoint_stamp)
    if st.session_state.get("analysis_key") != active_key:
        st.session_state.pop("analysis_result", None)
    if analyze and image is not None:
        try:
            with st.spinner("Computing prediction and Grad-CAM…"):
                runtime = cached_runtime(str(config.MODEL_PATH), config.MODEL_PATH.stat().st_mtime_ns)
                result, png = runtime.analyze(image, None if target == "Predicted class" else target, actual_class)
                st.session_state["analysis_result"] = (result, png)
                st.session_state["analysis_key"] = active_key
        except Exception as error:
            st.session_state.pop("analysis_result", None)
            st.error(f"Analysis could not be completed: {error}")
    with workspace:
        saved = st.session_state.get("analysis_result")
        if saved:
            result, png = saved
            cols = st.columns(3)
            cols[0].metric("Predicted image class", result["predicted_class"])
            cols[1].metric("Model confidence", f"{result['confidence']:.2%}")
            cols[2].metric("Explained class", result["explained_class"])
            st.caption("Model confidence is an uncalibrated softmax score, not a patient's disease probability or clinical certainty.")
            pcols = st.columns(2)
            for column, (name, probability) in zip(pcols, result["probabilities"].items()):
                column.write(f"**{name}: {probability:.2%}**")
                column.progress(float(probability))
            st.divider()
            for column, title, value in zip(st.columns(3), ("Original image", "Grad-CAM heatmap", "Overlay"),
                                            (result["original"], color_heatmap(result["heatmap"]), result["overlay"])):
                column.markdown(f"**{title}**")
                column.image(value, width="stretch")
            st.caption("Dark → orange → yellow: lower to higher relative positive attribution for the explained class. Each map is normalized independently; spatial resolution is coarse (7×7).")
            if result["gradcam"]["zero_heatmap"]:
                st.info("No positive spatial contrast was found; the overlay preserves the original image.")
            st.download_button("Download combined visualization", png,
                               file_name=f"{Path(source_name).stem}_gradcam.png", mime="image/png", width="content")
        elif image is not None:
            st.image(image, caption=f"{source_name} · ready to analyze", width=380)
            st.info("Choose an explained class, then select Analyze Image.")
        else:
            st.markdown("### From image to explanation")
            st.write("Upload a microscopic blood-smear image, or explore a verified held-out example. View the model's two class scores and the regions contributing to a selected class logit.")
            st.info("1 · Choose an image     2 · Select a target     3 · Analyze and download")


def performance_tab(data):
    st.subheader("Measured experiment performance")
    st.caption("Read from saved local artifacts on every rerun. No training or evaluation is initiated here.")
    splits = data["splits"]
    if not splits.empty:
        columns = st.columns(4)
        columns[0].metric("Dataset images", f"{len(splits):,}")
        for column, split in zip(columns[1:], ("train", "val", "test")):
            column.metric({"train":"Training", "val":"Validation", "test":"Held-out test"}[split], f"{(splits.split == split).sum():,}")
        left, right = st.columns(2)
        with left:
            st.markdown("#### Source-folder distribution")
            counts = splits.groupby("source_class").size().rename("Images")
            st.bar_chart(counts, color="#14788a", height=240)
        with right:
            st.markdown("#### Labels and split allocation")
            allocation = pd.crosstab(splits.split, splits.label).rename(columns={0:"Benign",1:"ALL"}).reindex(["train","val","test"])
            st.dataframe(allocation, width="stretch")
            st.caption("Benign → 0. Early, Pre and Pro → ALL (1). Split: image-level, seed 42.")
    rows = data["models"]
    if rows:
        metrics = ["accuracy","precision","recall","f1","specificity","balanced_accuracy"]
        st.markdown("#### Held-out model comparison")
        table = pd.DataFrame(rows).set_index("model").reindex(columns=metrics)
        table.columns = ["Accuracy", "ALL precision", "ALL recall", "ALL F1", "Specificity", "Balanced accuracy"]
        st.dataframe(table.style.format("{:.2%}", na_rep="Unavailable"), width="stretch")
        saved_plot("outputs/comparison/metric_comparison.png", "Saved comparison chart · ALL is the positive class")
        st.markdown("#### Training budget and model size")
        budget = pd.DataFrame(rows).set_index("model").reindex(columns=["total_parameters","trainable_parameters","training_seconds","checkpoint_size_bytes","completed_epochs","checkpoint_epoch"])
        budget.columns = ["Total parameters","Trainable parameters","Epoch time (s)","Checkpoint bytes","Epochs completed","Best epoch"]
        st.dataframe(budget, width="stretch")
        st.caption("Epoch time includes training and validation. Timings came from separate CPU sessions; historical EfficientNet CPU details were not recorded. Checkpoint size includes optimizer state and metadata.")
    else:
        st.info("No saved model metrics available.")
    st.markdown("#### Training and validation curves")
    saved_plot("outputs/comparison/training_curves.png", "Recorded loss and accuracy; checkpoints selected by validation loss")
    st.markdown("#### Confusion matrices")
    saved_plot("outputs/comparison/confusion_matrices.png", "Actual rows, predicted columns · Benign then ALL")
    st.markdown("#### Four held-out Grad-CAM cases")
    report_path = data["report"].get("report_figure")
    if report_path and Path(report_path).is_file():
        with st.expander("View correct predictions and both error types", expanded=False):
            st.image(report_path, width="stretch")
    else:
        st.info("Saved four-case report figure is unavailable.")
    for warning in data["warnings"]:
        st.warning(warning)


def about_tab():
    st.subheader("Deep Learning-Based Detection of Acute Lymphoblastic Leukemia")
    st.write("A seventh-semester BTP mini-project exploring binary classification of microscopic blood-smear images and transparent inspection of model behavior.")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Dataset and methodology")
        st.write("Original images are mapped to Benign or ALL, retaining Early/Pre/Pro source metadata. A fixed seed-42, source-stratified image manifest separates training, validation and test images. Inputs become RGB 224×224 tensors with ImageNet normalization. Training alone uses mild crops, flips and rotations.")
        st.markdown("#### EfficientNet-B0 transfer learning")
        st.write("ImageNet-pretrained visual features feed a two-class linear head. Feature parameters were frozen; BatchNorm running statistics could update during training. The lowest validation loss selected the saved checkpoint.")
        st.markdown("#### Custom CNN baseline")
        st.write("A randomly initialized 16/32/64-channel CNN uses convolution, ReLU, max pooling, adaptive average pooling and a two-class classifier. Its comparison uses the same manifest, transforms and evaluation definitions.")
    with right:
        st.markdown("#### What Grad-CAM explains")
        st.write("Gradients of a selected class logit weight the final spatial feature maps. Their positive combination becomes a coarse heatmap. The explained class can differ from the predicted class. Highlights do not identify malignant cells or validate medical reasoning.")
        st.markdown("#### Technologies")
        st.write("Python · PyTorch · torchvision · Streamlit · Pillow · NumPy · pandas · scikit-learn · Matplotlib · Jupyter")
        st.markdown("#### Limitations and future scope")
        st.write("Patient IDs are unavailable, so related images may cross splits. This is a small, imbalanced dataset with short, single-seed training runs and no external or patient-separated validation. Future work includes authoritative patient grouping, external validation and calibration studies.")
    st.warning("Academic image-screening prototype only. This application is not a clinically validated diagnostic system and must not be used to diagnose a patient.")


st.markdown('<div class="project-eyebrow">BTP MINI-PROJECT · MICROSCOPIC IMAGE SCREENING</div>', unsafe_allow_html=True)
st.title("ALL Image Screening Lab")
st.write("Explore predictions, inspect visual attribution, and review the measured experiments.")
st.warning("Academic demonstration only — not a clinically validated diagnostic system. Grad-CAM is model attribution, not validated malignant-cell localization.")
data = load_dashboard()
analysis, performance, about = st.tabs(["Image Analysis", "Model Performance", "About Project"])
with analysis:
    analysis_tab(data)
with performance:
    performance_tab(data)
with about:
    about_tab()
