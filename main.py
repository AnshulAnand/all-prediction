"""Command-line entrypoint for the Phase 1 experiment."""
import argparse
import json
from pathlib import Path

from src import config
from src.dataset import create_dataloaders, create_splits, discover_images, load_splits, save_splits
from src.evaluate import collect_predictions, compute_metrics, plot_confusion_matrix
from src.model import create_efficientnet_b0
from src.predict import load_model, predict_image
from src.train import fit
from src.utils import get_device, load_checkpoint, plot_history, save_json, seed_everything
from src.visualize import plot_class_distribution, plot_sample_images, plot_sample_predictions


def prepare(dataset_root: Path = config.DATASET_ROOT):
    frame = discover_images(dataset_root)
    print("Original source counts:\n" + frame["source_class"].value_counts().to_string())
    print(f"Binary totals: Benign={(frame['label'] == 0).sum()}, ALL={(frame['label'] == 1).sum()}")
    splits = create_splits(frame)
    save_splits(splits)
    print("Split counts:\n" + splits.groupby(["split", "source_class"]).size().to_string())
    print("Split method: stratified image-level; patient IDs are unavailable in filenames/folders.")
    plot_class_distribution(frame)
    plot_sample_images(frame)
    return splits


def train(splits, epochs: int, batch_size: int):
    seed_everything(config.RANDOM_SEED)
    device = get_device()
    loaders = create_dataloaders(splits, batch_size=batch_size)
    model = create_efficientnet_b0(pretrained=True, freeze_features=True).to(device)
    history = fit(model, loaders, device, epochs=epochs)
    save_json({"history": history, "seed": config.RANDOM_SEED,
               "split_method": "stratified_image_level", "batch_size": batch_size,
               "learning_rate": config.LEARNING_RATE}, config.METRICS_PATH / "training_history.json")
    plot_history(history, config.PLOTS_PATH)
    return history


def evaluate(splits, batch_size: int):
    model, device = load_model()
    loaders = create_dataloaders(splits, batch_size=batch_size)
    predictions = collect_predictions(model, loaders["test"], device)
    metrics = compute_metrics(predictions)
    checkpoint = load_checkpoint(config.MODEL_PATH, device)
    metrics.update({"checkpoint_epoch": checkpoint["epoch"], "split_method": "stratified_image_level",
                    "seed": config.RANDOM_SEED,
                    "limitation": "Patient IDs unavailable; same-patient images may occur across splits."})
    save_json(metrics, config.METRICS_PATH / "test_metrics.json")
    plot_confusion_matrix(metrics)
    plot_sample_predictions(predictions)
    print(json.dumps(metrics, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Academic ALL cell-image screening experiment")
    parser.add_argument("command", choices=["prepare", "train", "evaluate", "predict", "all",
                                           "train-cnn", "evaluate-cnn", "compare"])
    parser.add_argument("--dataset-root", type=Path, default=config.DATASET_ROOT)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--gradcam", action="store_true", help="Explain the predicted EfficientNet class")
    parser.add_argument("--target-class", choices=["Benign", "ALL"], help="Explain this class instead")
    parser.add_argument("--show", action="store_true", help="Open Grad-CAM figure in the Windows image viewer")
    parser.add_argument("--learning-rate", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--run-dir", type=Path, default=config.PROJECT_ROOT / "outputs" / "custom_cnn")
    parser.add_argument("--comparison-dir", type=Path, default=config.PROJECT_ROOT / "outputs" / "comparison")
    args = parser.parse_args()
    if (args.gradcam or args.target_class is not None or args.show) and args.command != "predict":
        parser.error("Grad-CAM options require the predict command")
    if (args.target_class is not None or args.show) and not args.gradcam:
        parser.error("--target-class and --show require --gradcam")
    if args.command in ("train-cnn", "evaluate-cnn", "compare"):
        from src.baseline import train_cnn, evaluate_cnn, compare_models
        if args.command == "train-cnn":
            train_cnn(args.run_dir, args.epochs if args.epochs is not None else 3,
                      args.batch_size, args.learning_rate)
        elif args.command == "evaluate-cnn":
            evaluate_cnn(args.run_dir, args.batch_size)
        else:
            compare_models(args.run_dir, args.comparison_dir)
        return
    if args.command == "predict":
        if args.image is None:
            parser.error("predict requires --image PATH")
        if args.gradcam:
            from src.predict import infer_image
            from src.gradcam_outputs import save_gradcam, show_visualization
            result = infer_image(args.image, gradcam=True, target_class=args.target_class)
            metadata = save_gradcam(result, str(args.image.resolve()))
            print(json.dumps(metadata, indent=2))
            if args.show:
                show_visualization(metadata["gradcam"]["files"]["visualization"])
        else:
            print(json.dumps(predict_image(args.image), indent=2))
        return
    splits = prepare(args.dataset_root) if args.command in ("prepare", "all") else load_splits()
    if args.command in ("train", "all"):
        train(splits, args.epochs if args.epochs is not None else config.NUM_EPOCHS, args.batch_size)
    if args.command in ("evaluate", "all"):
        evaluate(splits, args.batch_size)


if __name__ == "__main__":
    main()
