"""Generate audit-backed report examples without rewriting experiment metrics.

Run: python -m src.gradcam_report
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from . import config
from .baseline import sha256
from .dataset import load_splits, create_dataloaders
from .evaluate import collect_predictions, compute_metrics
from .predict import load_model, infer_image
from .gradcam_outputs import new_output_directory, save_gradcam, draw_case, DISCLAIMER, OUTPUT_ROOT


def generate_report() -> Path:
    splits = load_splits()
    model, device = load_model()
    predictions = collect_predictions(model, create_dataloaders(splits)["test"], device)
    measured = compute_metrics(predictions)
    saved = json.loads((config.METRICS_PATH / "test_metrics.json").read_text())
    if any(measured[k] != saved[k] for k in measured):
        raise ValueError("Current predictions differ from saved Phase 1 metrics; investigate before reporting")
    directory = new_output_directory("report_examples", OUTPUT_ROOT / "report_examples")
    pd.DataFrame(predictions).to_csv(directory / "heldout_predictions.csv", index=False)
    cases = [("true_negative", "Correct Benign", 0, 0), ("true_positive", "Correct ALL", 1, 1),
             ("false_positive", "False positive", 0, 1), ("false_negative", "False negative", 1, 0)]
    results, records = [], []
    for key, title, actual, predicted in cases:
        row = next((p for p in predictions if p["actual_label"] == actual and p["predicted_label"] == predicted), None)
        if row is None:
            raise ValueError(f"No actual {key} found; cannot fabricate report example")
        result = infer_image(row["path"], model=model, device=device, gradcam=True)
        if result["predicted_label"] != predicted or abs(result["confidence"] - row["confidence"]) > 1e-5:
            raise ValueError("Single-image prediction differs from batched case selection")
        actual_class = config.CLASS_NAMES[actual]
        metadata = save_gradcam(result, row["path"], actual_class, root=directory / key)
        records.append({"case": key, "title": title, "path": row["path"], "split": "test",
                        "actual_label": actual, "actual_class": actual_class,
                        "source_class": splits.loc[splits.path == row["path"], "source_class"].iloc[0],
                        **metadata})
        results.append(result)
    fig = plt.figure(figsize=(14, 18), layout="constrained")
    try:
        subfigures = fig.subfigures(4, 1)
        for subfig, result, record in zip(subfigures, results, records):
            axes = subfig.subplots(1, 3)
            annotation = draw_case(axes, result, record["actual_class"])
            subfig.suptitle(f"{record['title']} | {Path(record['path']).name}\n{annotation}", fontsize=11)
        fig.supxlabel(DISCLAIMER, fontsize=9)
        fig.savefig(directory / "report_examples.png", dpi=200)
    finally:
        plt.close(fig)
    report = {"selection": "First manifest-ordered actual prediction for each confusion-matrix category",
              "split_sha256": sha256(config.SPLIT_PATH), "checkpoint_sha256": sha256(config.MODEL_PATH),
              "test_metrics_observed": measured, "cases": records,
              "report_figure": str((directory / "report_examples.png").resolve()), "limitation": DISCLAIMER}
    (directory / "report_examples.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return directory


if __name__ == "__main__":
    generate_report()
