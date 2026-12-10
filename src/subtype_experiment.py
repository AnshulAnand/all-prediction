"""Isolated, validation-selected subtype training; test data are never iterated here."""
import json
import platform
from pathlib import Path
from time import perf_counter
from datetime import datetime, timezone

import torch
import torchvision

from . import config
from .baseline import sha256, parameter_counts
from .dataset import create_dataloaders
from .experiment_artifacts import fresh_directory, write_json, verify_preservation
from .model import create_efficientnet_b0, unfreeze_last_blocks
from .subtype_data import derive_subtype_frame
from .tasks import SUBTYPE, PREPROCESSING
from .train import fit
from .utils import seed_everything, get_device, plot_history, load_checkpoint


def environment():
    return {"python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "platform": platform.platform(),
            "processor": platform.processor(), "torch_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available()}


def train_subtype(run_dir, epochs=3, batch_size=16, learning_rate=0.001,
                  protocol="bounded", resume=False, stop_after="selection"):
    run_dir = Path(run_dir).resolve()
    allowed=(config.PROJECT_ROOT / "outputs/subtype").resolve()
    if run_dir == allowed or not run_dir.is_relative_to(allowed):
        raise ValueError("Subtype experiments must be children of outputs/subtype")
    if stop_after not in {"initial","selection"}:
        raise ValueError("stop_after must be initial or selection")
    if epochs < 1 or batch_size < 1 or learning_rate <= 0 or protocol not in {"bounded", "initial"}:
        raise ValueError("Invalid training configuration")
    if protocol == "bounded" and epochs != 3:
        raise ValueError("The bounded protocol starts with exactly three epochs")
    frame = derive_subtype_frame()
    digest = sha256(config.SPLIT_PATH)
    specification = {"schema_version": 2, "task_id": SUBTYPE.task_id,
        "class_names": list(SUBTYPE.class_names), "seed": 42, "batch_size": batch_size,
        "learning_rate": learning_rate, "weight_decay": 0.01, "optimizer": "AdamW",
        "loss": "unweighted CrossEntropyLoss", "initial_epochs": epochs,
        "protocol": protocol, "head_max_epochs": 10 if protocol == "bounded" else epochs,
        "fine_tune_max_epochs": 5 if protocol == "bounded" else 0,
        "head_patience": 3, "fine_tune_patience": 2, "min_delta": 0.0001,
        "checkpoint_selection": "strict minimum validation loss; ties earlier phase/epoch",
        "split_sha256": digest, "preprocessing": PREPROCESSING,
        "pretraining": "IMAGENET1K_V1", "frozen_parameters_batchnorm_policy": "running statistics update in train mode",
        "num_workers": 0, "image_size": 224}
    if resume:
        if json.loads((run_dir / "protocol.json").read_text()) != specification:
            raise ValueError("Resume configuration differs from the recorded protocol")
        if (run_dir / "selection.json").exists():
            raise FileExistsError("Selection is already finalized; choose a new experiment")
    else:
        fresh_directory(run_dir, config.PROJECT_ROOT / "outputs/subtype")
        write_json(run_dir / "protocol.json", specification)
        frame.to_csv(run_dir / "dataset_projection.csv", index=False)
        write_json(run_dir / "split_statistics.json", {
            source: {split: int(((frame.source_class == source) & (frame.split == split)).sum())
                     for split in ("train", "val", "test")} for source in SUBTYPE.class_names})
    seed_everything(42)
    device = get_device()
    model = create_efficientnet_b0(pretrained=not resume, num_classes=3).to(device)
    # The existing constructor creates a test loader, but fit only receives train/val.
    loaders = {k: v for k, v in create_dataloaders(frame, batch_size).items() if k != "test"}

    def phase(name, count, rate, patience, offset=0, parent=None, restore=None):
        directory = fresh_directory(run_dir / name, run_dir)
        metadata = {**specification, "phase": name, "requested_epochs": count,
                    "learning_rate": rate, "parent_checkpoint": str(parent) if parent else None,
                    "parent_sha256": sha256(Path(parent)) if parent else None,
                    "device": str(device), "environment": environment(),
                    "started_utc": datetime.now(timezone.utc).isoformat(), **parameter_counts(model)}
        started = perf_counter()
        history = fit(model, loaders, device, epochs=count, learning_rate=rate,
                      checkpoint_path=directory / "best_subtype.pth", patience=patience,
                      class_names=SUBTYPE.class_names, checkpoint_metadata=metadata,
                      resume_checkpoint=restore, last_checkpoint_path=directory / "last.pth",
                      epoch_offset=offset, min_delta=0.0001)
        metadata.update({"fit_wall_seconds": perf_counter() - started,
                         "training_seconds": sum(r["seconds"] for r in history),
                         "completed_epochs": len(history)})
        write_json(directory / "training_history.json", {**metadata, "history": history})
        write_json(directory / "metadata.json", metadata)
        plot_history(history, directory / "plots", f"Subtype EfficientNet-B0 ({name})")
        return directory

    initial = run_dir / "head_initial"
    if not resume:
        phase("head_initial", epochs, learning_rate, 0)
    if stop_after == "initial":
        return {"status": "initial_complete", "run_dir": str(run_dir)}
    candidates = [initial / "best_subtype.pth"]
    if protocol == "bounded":
        last = initial / "last.pth"
        if not last.is_file():
            raise FileNotFoundError("Initial resumable checkpoint is missing")
        continuation = phase("head_continuation", 7, learning_rate, 3, offset=3,
                             parent=last, restore=last)
        if (continuation / "best_subtype.pth").is_file():
            candidates.append(continuation / "best_subtype.pth")
        best_head = min(candidates, key=lambda p: load_checkpoint(p, device)["validation"]["loss"])
        model.load_state_dict(load_checkpoint(best_head, device)["model_state_dict"])
        unfreeze_last_blocks(model, 2)
        seed_everything(42)  # Declared independent fine-tuning phase RNG reset.
        fine = phase("fine_tune", 5, 1e-5, 2, parent=best_head)
        candidates.append(fine / "best_subtype.pth")
    records = []
    for path in candidates:
        checkpoint = load_checkpoint(path, torch.device("cpu"))
        records.append({"checkpoint": str(path), "checkpoint_sha256": sha256(path),
                        "checkpoint_size_bytes": path.stat().st_size, "epoch": checkpoint["epoch"],
                        "phase": path.parent.name, "validation": checkpoint["validation"]})
    selected = min(records, key=lambda r: r["validation"]["loss"])
    selection = {"schema_version": 2, "task_id": SUBTYPE.task_id, "class_names": list(SUBTYPE.class_names),
                 "split_sha256": digest, "protocol": str(run_dir / "protocol.json"),
                 "selected": selected, "candidates": records,
                 "selection_policy": specification["checkpoint_selection"],
                 "frozen_before_test_evaluation": True,
                 "created_utc": datetime.now(timezone.utc).isoformat()}
    write_json(run_dir / "selection.json", selection)
    verify_preservation(destination=run_dir / "preservation_after_training.json")
    return selection
