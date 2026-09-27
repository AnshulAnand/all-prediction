"""Discover, split, and load original microscopic cell images."""
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from . import config

EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def discover_images(root: Path = config.DATASET_ROOT, verify: bool = True) -> pd.DataFrame:
    """Return paths, source folder, and binary label; discard unreadable images."""
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    rows = []
    invalid = []
    for folder, label in config.FOLDER_LABELS.items():
        class_dir = root / folder
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        for path in sorted(class_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            if verify:
                try:
                    with Image.open(path) as image:
                        image.verify()
                except (OSError, ValueError, UnidentifiedImageError):
                    invalid.append(str(path))
                    continue
            rows.append({"path": str(path.resolve()), "source_class": folder, "label": label})
    if invalid:
        print(f"Skipped {len(invalid)} unreadable image(s): {invalid[:5]}")
    if not rows:
        raise ValueError(f"No supported images found in {root}")
    return pd.DataFrame(rows)


def create_splits(frame: pd.DataFrame, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Stratify by source folder to retain each subtype in every image-level split."""
    train, remaining = train_test_split(
        frame, test_size=1 - config.TRAIN_RATIO, stratify=frame["source_class"], random_state=seed
    )
    val, test = train_test_split(
        remaining,
        test_size=config.TEST_RATIO / (config.VAL_RATIO + config.TEST_RATIO),
        stratify=remaining["source_class"],
        random_state=seed,
    )
    return pd.concat([
        train.assign(split="train"), val.assign(split="val"), test.assign(split="test")
    ], ignore_index=True).sort_values(["split", "source_class", "path"]).reset_index(drop=True)


def save_splits(frame: pd.DataFrame, path: Path = config.SPLIT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def load_splits(path: Path = config.SPLIT_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"path", "source_class", "label", "split"}
    if not required.issubset(frame.columns) or set(frame["split"]) != {"train", "val", "test"}:
        raise ValueError(f"Invalid split manifest: {path}")
    return frame


def get_transforms(training: bool, image_size: int = config.IMAGE_SIZE):
    if training:
        return transforms.Compose([
            transforms.Resize((image_size + 16, image_size + 16)),
            transforms.RandomResizedCrop(image_size, scale=(0.90, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class BloodCellDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform) -> None:
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        with Image.open(row["path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(row["label"]), str(row["path"])


def create_dataloaders(frame: pd.DataFrame, batch_size: int = config.BATCH_SIZE,
                       num_workers: int = config.NUM_WORKERS) -> dict[str, DataLoader]:
    """Each batch contains image tensors, integer targets, and source paths."""
    loaders = {}
    for split in ("train", "val", "test"):
        subset = frame.loc[frame["split"] == split]
        dataset = BloodCellDataset(subset, get_transforms(split == "train"))
        loaders[split] = DataLoader(dataset, batch_size=batch_size,
                                    shuffle=(split == "train"), num_workers=num_workers)
    return loaders
