"""File saving and report figures, separate from pure image inference."""
import json
import re
from uuid import uuid4
from pathlib import Path
from datetime import datetime, timezone

import matplotlib.pyplot as plt

from . import config
from .gradcam import color_heatmap

OUTPUT_ROOT = config.PROJECT_ROOT / "outputs" / "gradcam"
DISCLAIMER = "Model attribution only; not validated cell localization. Confidence is an uncalibrated softmax score."


def new_output_directory(source: str, root: Path = OUTPUT_ROOT) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(source).stem)[:60] or "image"
    # Path.mkdir inherits workspace ACLs on Windows. tempfile.mkdtemp uses
    # private 0700 permissions there, which can prevent the user's viewer
    # from opening files produced by a sandbox account.
    while True:
        directory = root / f"{slug}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{uuid4().hex[:12]}"
        try:
            directory.mkdir()
            return directory
        except FileExistsError:
            continue


def draw_case(axes, result, actual_class: str | None = None):
    for ax, title, image in zip(axes, ("Original", "Grad-CAM", "Overlay"),
                                (result["original"], result["heatmap"], result["overlay"])):
        if title == "Grad-CAM":
            ax.imshow(image, cmap="inferno", vmin=0, vmax=1)
        else:
            ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")
    annotation = (f"Ground truth: {actual_class} | " if actual_class else "")
    annotation += (f"Predicted: {result['predicted_class']} | Model confidence: {result['confidence']:.2%}"
                   f" | Explained: {result['explained_class']}")
    if result["gradcam"]["zero_heatmap"]:
        annotation += " | No positive spatial contrast"
    return annotation


def save_gradcam(result: dict, source: str, actual_class: str | None = None,
                 root: Path = OUTPUT_ROOT) -> dict:
    directory = new_output_directory(source, root)
    paths = {name: str((directory / f"{name}.png").resolve())
             for name in ("original", "heatmap", "overlay", "visualization")}
    paths["prediction"] = str((directory / "prediction.json").resolve())
    result["original"].save(paths["original"])
    color_heatmap(result["heatmap"]).save(paths["heatmap"])
    result["overlay"].save(paths["overlay"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    try:
        annotation = draw_case(axes, result, actual_class)
        fig.suptitle(annotation, fontsize=11)
        fig.text(0.5, 0.025, DISCLAIMER, ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.07, 1, 0.94))
        fig.savefig(paths["visualization"], dpi=200)
    finally:
        plt.close(fig)
    metadata = {k: result[k] for k in ("predicted_class", "predicted_label", "confidence", "probabilities")}
    metadata["gradcam"] = {**result["gradcam"], "explained_class": result["explained_class"],
                            "source": source, "ground_truth": actual_class, "files": paths,
                            "heatmap_png": "inferno RGB encoding; quantitative float map is returned by infer_image",
                            "limitation": DISCLAIMER}
    Path(paths["prediction"]).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def show_visualization(path: str) -> None:
    """Use Windows' registered PNG viewer; independent of Matplotlib's Agg backend."""
    import os
    if os.name != "nt":
        raise RuntimeError("--show currently requires Windows; open the saved PNG manually")
    os.startfile(str(Path(path).resolve()))
