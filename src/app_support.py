"""Local dashboard adapters: locked inference, upload validation and saved data."""
from dataclasses import dataclass, field
from io import BytesIO
import json
from pathlib import Path
from threading import RLock

import pandas as pd
from PIL import Image, UnidentifiedImageError
from matplotlib.figure import Figure

from . import config, predict
from .gradcam_outputs import draw_case, DISCLAIMER

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000


def open_upload(content: bytes, filename: str) -> Image.Image:
    if Path(filename).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("Choose a JPG, JPEG or PNG image.")
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Upload must be nonempty and at most 10 MB.")
    try:
        with Image.open(BytesIO(content)) as opened:
            if opened.format not in {"JPEG", "PNG"}:
                raise ValueError("The file content must be JPEG or PNG.")
            if opened.width * opened.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image exceeds the 20 megapixel demo limit.")
            opened.verify()
        with Image.open(BytesIO(content)) as opened:
            return opened.convert("RGB").copy()
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise ValueError("This file could not be decoded as a valid image.") from error


@dataclass
class ModelRuntime:
    model: object
    device: object
    lock: RLock = field(default_factory=RLock)

    def analyze(self, image, target_class=None, actual_class=None):
        # One cached lock covers prediction hooks and report rendering across
        # all Streamlit sessions. No training, saving or subprocess invocation.
        with self.lock:
            result = predict.infer_image(image, model=self.model, device=self.device,
                                         gradcam=True, target_class=target_class)
            figure = Figure(figsize=(13, 4.8))
            axes = figure.subplots(1, 3)
            annotation = draw_case(axes, result, actual_class)
            figure.suptitle(annotation, fontsize=11)
            figure.text(0.5, 0.025, DISCLAIMER, ha="center", fontsize=8)
            figure.tight_layout(rect=(0, 0.07, 1, 0.94))
            output = BytesIO()
            figure.savefig(output, format="png", dpi=200)
            figure.clear()
            return result, output.getvalue()


def create_runtime(checkpoint_path: Path = config.MODEL_PATH) -> ModelRuntime:
    model, device = predict.load_model(checkpoint_path)
    return ModelRuntime(model, device)


def load_dashboard(root: Path = config.PROJECT_ROOT) -> dict:
    """Read each request afresh; missing files stay missing rather than invented."""
    warnings = []

    def read_json(relative):
        try:
            value = json.loads((root / relative).read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError("expected a JSON object")
            return value
        except (OSError, ValueError) as error:
            warnings.append(f"Unavailable {relative}: {error}")
            return {}

    try:
        splits = pd.read_csv(root / "data/splits/image_splits.csv")
        if not {"path", "source_class", "label", "split"}.issubset(splits):
            raise ValueError("Missing manifest columns")
    except (OSError, ValueError, pd.errors.ParserError) as error:
        warnings.append(f"Split manifest unavailable: {error}")
        splits = pd.DataFrame(columns=["path", "source_class", "label", "split"])
    comparison = read_json("outputs/comparison/model_comparison.json")
    recorded = {row.get("model"): row for row in comparison.get("models", [])}
    rows = []
    for name, metric_file, history_file, checkpoint in (
        ("EfficientNet-B0", "outputs/metrics/test_metrics.json", "outputs/metrics/training_history.json", "models/best_efficientnet_b0.pth"),
        ("Custom CNN", "outputs/custom_cnn/test_metrics.json", "outputs/custom_cnn/training_history.json", "outputs/custom_cnn/best_custom_cnn.pth"),
    ):
        metrics = read_json(metric_file)
        history = read_json(history_file)
        if not metrics:
            continue
        row = {**recorded.get(name, {}), **metrics, "model": name}
        matrix = metrics.get("confusion_matrix")
        if matrix:
            try:
                (tn, fp), (fn, tp) = matrix
                row["specificity"] = tn / (tn + fp) if tn + fp else None
                row["balanced_accuracy"] = (row["specificity"] + tp / (tp + fn)) / 2 if tn + fp and tp + fn else None
            except (ValueError, TypeError):
                warnings.append(f"Invalid confusion matrix for {name}")
        if history.get("history"):
            row["training_seconds"] = sum(item["seconds"] for item in history["history"])
            row["completed_epochs"] = len(history["history"])
        row["checkpoint_size_bytes"] = (root / checkpoint).stat().st_size if (root / checkpoint).is_file() else None
        rows.append(row)
    report = {}
    reports = root / "outputs/gradcam/report_examples"
    if reports.exists():
        for path in sorted(reports.rglob("report_examples.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
            try:
                candidate = json.loads(path.read_text(encoding="utf-8"))
                if candidate.get("cases"):
                    report = candidate
                    break
            except (OSError, ValueError, AttributeError):
                continue
    examples = {}
    for case in report.get("cases", []):
        known = splits.loc[(splits.path == case.get("path")) & (splits.split == "test")]
        if len(known) == 1 and int(known.iloc[0].label) == case.get("actual_label"):
            examples[case["title"]] = {**case, "actual_class": config.CLASS_NAMES[int(known.iloc[0].label)]}
    return {"splits": splits, "models": rows, "examples": examples,
            "report": report, "warnings": warnings, "hierarchical": load_hierarchical_dashboard(root, splits)}


def load_hierarchical_dashboard(root=config.PROJECT_ROOT, splits=None):
    """Select only metrics tied to the explicitly configured model selection."""
    from .experiment_artifacts import SELECTION_PATH
    from .baseline import sha256
    root=Path(root)
    selection_path=root/SELECTION_PATH.relative_to(config.PROJECT_ROOT)
    result={'selection_path':str(selection_path),'selection':None,'subtype':None,'hierarchy':None,
            'examples':{},'report':None,'histories':[],'warnings':[]}
    if not selection_path.is_file():
        result['warnings'].append('A finalized subtype selection is not available.')
        return result
    try:
        selection=json.loads(selection_path.read_text(encoding='utf-8'))
        result['selection']=selection
        digest=sha256(selection_path)
        for section,base,task in [('subtype',selection_path.parent/'evaluations','all_subtype'),
                                  ('hierarchy',root/'outputs/hierarchical','hard_hierarchy')]:
            for path in sorted(base.glob('*/metrics.json'),key=lambda p:p.stat().st_mtime_ns,reverse=True):
                try: value=json.loads(path.read_text(encoding='utf-8'))
                except (OSError,ValueError): continue
                if value.get('selection_sha256')==digest and value.get('task_id')==task:
                    result[section]=value;break
        for phase in ['head_initial','head_continuation','fine_tune']:
            path=selection_path.parent/phase/'training_history.json'
            if path.is_file():result['histories'].append(json.loads(path.read_text(encoding='utf-8')))
        if result['hierarchy']:
            reports=Path(result['hierarchy']['evaluation_dir'])/'report_examples'
            paths=sorted(reports.glob('*/report_examples.json'),key=lambda p:p.stat().st_mtime_ns,reverse=True)
            if paths:
                result['report']=json.loads(paths[0].read_text(encoding='utf-8'))
                for case in result['report'].get('cases',[]):
                    known=splits.loc[(splits.path==case.get('path'))&(splits.split=='test')] if splits is not None else []
                    if len(known)==1 and known.iloc[0].source_class==case.get('actual_class'):
                        result['examples'][case['case'].replace('_',' ').title()]=case
    except (OSError,ValueError,KeyError,TypeError) as error:
        result['warnings'].append(f'Hierarchical artifacts unavailable: {error}')
    return result


def hierarchical_signature(selection_path, binary_checkpoint=config.MODEL_PATH):
    """Cache identities include selection bytes and both checkpoint identities."""
    from .baseline import sha256
    values=[]
    for path in (Path(binary_checkpoint),Path(selection_path)):
        values.extend([str(path.resolve()),path.stat().st_mtime_ns if path.is_file() else None,
                       sha256(path) if path.is_file() else None])
    if Path(selection_path).is_file():
        try:
            path=Path(json.loads(Path(selection_path).read_text())['selected']['checkpoint'])
            values.extend([str(path),path.stat().st_mtime_ns if path.is_file() else None,
                           sha256(path) if path.is_file() else None])
        except (ValueError,KeyError):values.append('invalid-selection')
    return tuple(values)


@dataclass
class HierarchicalAppRuntime:
    engine: object

    def analyze(self,image,binary_target=None,subtype_target=None,actual_class=None):
        from .hierarchical_outputs import visualization_bytes
        with self.engine.lock:
            result=self.engine.infer(image,gradcam=True,binary_target=binary_target,subtype_target=subtype_target)
            return result,visualization_bytes(result,actual_class)


def create_hierarchical_runtime(selection_path):
    from .hierarchical import HierarchicalRuntime
    return HierarchicalAppRuntime(HierarchicalRuntime(selection_path,binary_checkpoint=config.MODEL_PATH))
