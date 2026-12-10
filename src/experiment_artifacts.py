"""Fresh output destinations and historical byte-preservation verification."""
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from . import config
from .baseline import sha256

AUDIT_ROOT = config.PROJECT_ROOT / "outputs/hierarchical_audit/implementation_20261210"
SELECTION_PATH = config.PROJECT_ROOT / "outputs/subtype/experiment_20261210/selection.json"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def fresh_directory(path, allowed_root):
    path, root = Path(path).resolve(), Path(allowed_root).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f"Output must be a child of {root}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def unique_directory(root, prefix="run"):
    root = Path(root)
    return fresh_directory(root / f"{prefix}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{uuid4().hex[:8]}", root)


def verify_preservation(snapshot=None, destination=None):
    snapshot = Path(snapshot or AUDIT_ROOT / "preservation_before.json")
    before = json.loads(snapshot.read_text(encoding="utf-8"))["sha256"]
    changed = [name for name, digest in before.items()
               if not (config.PROJECT_ROOT / name).is_file() or sha256(config.PROJECT_ROOT / name) != digest]
    record = {"protected_files": len(before), "all_unchanged": not changed, "changed": changed}
    if destination:
        write_json(destination, record)
    if changed:
        raise RuntimeError(f"Historical artifact changes: {changed}")
    return record
