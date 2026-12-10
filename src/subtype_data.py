"""Read-only task projections of the completed source-stratified split."""
from . import config
from .baseline import checked_splits
from .tasks import SUBTYPE

EXPECTED = {"Early": {"train": 689, "val": 148, "test": 148},
            "Pre": {"train": 674, "val": 144, "test": 145},
            "Pro": {"train": 563, "val": 120, "test": 121}}


def derive_subtype_frame(frame=None):
    frame = checked_splits() if frame is None else frame
    if not {"path", "source_class", "label", "split"}.issubset(frame):
        raise ValueError("Missing manifest columns")
    if frame.isna().any().any() or frame.path.str.casefold().duplicated().any():
        raise ValueError("Manifest has missing values or duplicate paths")
    if set(frame.split) != {"train", "val", "test"}:
        raise ValueError("Invalid manifest split names")
    if not (frame.source_class.map(config.FOLDER_LABELS) == frame.label).all():
        raise ValueError("Original binary mapping is inconsistent")
    result = frame.loc[frame.label == 1].copy()
    result["binary_label"] = result.label
    result["subtype_label"] = result.source_class.map(SUBTYPE.mapping)
    if result.subtype_label.isna().any():
        raise ValueError("Unknown subtype or Benign included")
    result["label"] = result.subtype_label.astype(int)
    for source, splits in EXPECTED.items():
        for split, count in splits.items():
            if int(((result.source_class == source) & (result.split == split)).sum()) != count:
                raise ValueError(f"Unexpected subtype allocation: {source}/{split}")
    return result.reset_index(drop=True)
