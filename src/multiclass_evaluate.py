"""Ordered multiclass metrics and figures; historical binary APIs are unchanged."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, classification_report
from matplotlib.figure import Figure
from PIL import Image

from .experiment_artifacts import write_json


def compute_multiclass_metrics(actual, predicted, class_names):
    names = list(class_names)
    if len(names)<2 or len(set(names))!=len(names):
        raise ValueError("Class names must be distinct and ordered")
    labels = list(range(len(names)))
    actual, predicted = list(actual), list(predicted)
    if not actual or len(actual) != len(predicted):
        raise ValueError("Nonempty equally sized prediction/ground-truth vectors are required")
    if any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v not in labels for v in actual + predicted):
        raise ValueError("Labels must match the ordered class contract")
    matrix = confusion_matrix(actual, predicted, labels=labels)
    report = classification_report(actual, predicted, labels=labels, target_names=names,
                                   zero_division=0, output_dict=True)
    present = [name for name in names if report[name]["support"] > 0]
    return {"schema_version": 2, "class_names": names, "test_images": len(actual),
            "accuracy": float(np.trace(matrix) / len(actual)),
            "balanced_accuracy": float(np.mean([report[name]["recall"] for name in present])),
            "per_class": {name: {**report[name], "support": int(report[name]["support"])} for name in names},
            "macro": report["macro avg"], "weighted": report["weighted avg"],
            "confusion_matrix": matrix.tolist(), "classification_report": report,
            "zero_division": 0, "balanced_accuracy_definition": "mean recall of classes with nonzero actual support",
            "no_predicted_samples": [names[i] for i in labels if matrix[:, i].sum() == 0]}


def collect_task_predictions(model, loader, device, task):
    model.eval()
    records = []
    with torch.inference_mode():
        for images, labels, paths in loader:
            logits = model(images.to(device))
            if logits.shape != (len(paths), len(task.class_names)) or not torch.isfinite(logits).all():
                raise ValueError("Invalid task logits")
            probabilities = logits.softmax(1).cpu().numpy()
            for path, actual, scores in zip(paths, labels.tolist(), probabilities):
                label = int(scores.argmax())
                records.append({"path": path, "actual_label": actual, "actual_class": task.class_names[actual],
                                "predicted_label": label, "predicted_class": task.class_names[label],
                                "confidence": float(scores[label]),
                                **{f"p_{name.lower()}": float(score) for name, score in zip(task.class_names, scores)}})
    if len({row['path'].casefold() for row in records}) != len(records):
        raise ValueError("Duplicate prediction paths")
    return records


def plot_matrix(metrics, path, title):
    matrix = np.asarray(metrics["confusion_matrix"])
    fig = Figure(figsize=(7, 6)); ax = fig.subplots()
    im = ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=range(len(matrix)), yticks=range(len(matrix)), xticklabels=metrics["class_names"],
           yticklabels=metrics["class_names"], xlabel="Predicted", ylabel="Actual", title=title)
    for i in range(len(matrix)):
        for j in range(len(matrix)):
            ax.text(j, i, str(matrix[i,j]), ha="center", va="center",
                    color="white" if matrix[i,j] > matrix.max()/2 else "black")
    fig.colorbar(im, ax=ax, label="Images"); fig.tight_layout(); fig.savefig(path, dpi=300); fig.clear()


def plot_per_class(metrics, path, title):
    fig = Figure(figsize=(9,5)); ax = fig.subplots(); x = np.arange(len(metrics['class_names']))
    for offset, metric in zip((-.25,0,.25),('precision','recall','f1-score')):
        bars=ax.bar(x+offset,[metrics['per_class'][name][metric] for name in metrics['class_names']],.25,label=metric)
        ax.bar_label(bars,fmt='%.3f',fontsize=8)
    ax.set(xticks=x,xticklabels=metrics['class_names'],ylim=(0,1.13),ylabel='Score',title=title)
    ax.legend();fig.tight_layout();fig.savefig(path,dpi=300);fig.clear()


def plot_predictions(records, path, class_names, title):
    selected = [r for r in records if r['actual_label'] != r['predicted_label']][:4]
    for label in range(len(class_names)):
        selected.extend([r for r in records if r['actual_label']==r['predicted_label']==label][:2])
    selected=selected[:12]
    fig=Figure(figsize=(15, 4*((len(selected)+3)//4)));axes=fig.subplots((len(selected)+3)//4,4,squeeze=False)
    for ax in axes.flat: ax.axis('off')
    for ax,row in zip(axes.flat,selected):
        with Image.open(row['path']) as image: ax.imshow(image.convert('RGB'))
        confidence = f"\nScore: {row['confidence']:.2%}" if row.get('confidence') is not None else ''
        ax.set_title(f"Truth: {class_names[row['actual_label']]} | Pred: {class_names[row['predicted_label']]}"+confidence,fontsize=9)
    fig.suptitle(title);fig.tight_layout(rect=(0,0,1,.95));fig.savefig(path,dpi=300);fig.clear()


def save_evaluation(records, task, directory, metadata):
    directory=Path(directory); plots=directory/'plots';plots.mkdir()
    metrics=compute_multiclass_metrics([r['actual_label'] for r in records],
                                     [r['predicted_label'] for r in records],task.class_names)
    metrics.update(metadata)
    write_json(directory/'metrics.json',metrics)
    write_json(directory/'classification_report.json',metrics['classification_report'])
    (directory/'classification_report.txt').write_text(classification_report(
        [r['actual_label'] for r in records],[r['predicted_label'] for r in records],
        labels=list(range(len(task.class_names))),target_names=task.class_names,zero_division=0,digits=6),encoding='utf-8')
    pd.DataFrame(records).to_csv(directory/'test_predictions.csv',index=False)
    pd.DataFrame(metrics['per_class']).T.to_csv(directory/'per_class_metrics.csv',index_label='class')
    plot_matrix(metrics,plots/'confusion_matrix.png',f"{task.task_id}: held-out images")
    plot_per_class(metrics,plots/'per_class_metrics.png',f"{task.task_id}: per-class performance")
    plot_predictions(records,plots/'sample_predictions.png',task.class_names,f"{task.task_id}: actual held-out predictions")
    return metrics
