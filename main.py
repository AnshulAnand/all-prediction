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
                                           "train-cnn", "evaluate-cnn", "compare", "train-subtype",
                                           "evaluate-subtype", "evaluate-hierarchy", "hierarchy-examples"])
    parser.add_argument("--dataset-root", type=Path, default=config.DATASET_ROOT)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--gradcam", action="store_true", help="Explain the predicted EfficientNet class")
    parser.add_argument("--target-class", choices=["Benign", "ALL"], help="Explain this class instead")
    parser.add_argument("--binary-target-class", choices=["Benign", "ALL"])
    parser.add_argument("--subtype-target-class", choices=["Early", "Pre", "Pro"])
    parser.add_argument("--subtype", action="store_true", help="Use hard-gated subtype classification")
    parser.add_argument("--selection", type=Path, help="Explicit validation-selected subtype model record")
    parser.add_argument("--evaluation-dir", type=Path)
    parser.add_argument("--protocol", choices=["initial", "bounded"], default="bounded")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", choices=["initial", "selection"], default="selection")
    parser.add_argument("--show", action="store_true", help="Open Grad-CAM figure in the Windows image viewer")
    parser.add_argument("--learning-rate", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--run-dir", type=Path, default=config.PROJECT_ROOT / "outputs" / "custom_cnn")
    parser.add_argument("--comparison-dir", type=Path, default=config.PROJECT_ROOT / "outputs" / "comparison")
    args = parser.parse_args()
    if args.target_class is not None and args.binary_target_class is not None:
        parser.error("Use only one of --target-class and --binary-target-class")
    args.target_class = args.target_class or args.binary_target_class
    if args.subtype and args.command != "predict":
        parser.error("--subtype requires predict")
    if args.resume and args.command != "train-subtype":
        parser.error("--resume requires train-subtype")
    if args.selection is not None and not (args.command in {"evaluate-subtype","evaluate-hierarchy"}
                                           or (args.command=="predict" and args.subtype)):
        parser.error("--selection requires a subtype evaluation or predict --subtype")
    if args.evaluation_dir is not None and args.command != "hierarchy-examples":
        parser.error("--evaluation-dir requires hierarchy-examples")
    if (args.protocol != "bounded" or args.stop_after != "selection") and args.command != "train-subtype":
        parser.error("Training protocol options require train-subtype")
    if args.subtype_target_class is not None and not (args.command == "predict" and args.subtype and args.gradcam):
        parser.error("--subtype-target-class requires predict --subtype --gradcam")
    if (args.gradcam or args.target_class is not None or args.show) and args.command != "predict":
        parser.error("Grad-CAM options require the predict command")
    if (args.target_class is not None or args.show) and not args.gradcam:
        parser.error("--target-class and --show require --gradcam")
    if args.command == "train-subtype":
        from src.subtype_experiment import train_subtype
        if args.run_dir == config.PROJECT_ROOT / "outputs/custom_cnn":
            parser.error("train-subtype requires an explicit fresh --run-dir under outputs/subtype")
        value = train_subtype(args.run_dir, args.epochs if args.epochs is not None else 3,
                              args.batch_size, args.learning_rate, args.protocol,
                              args.resume, args.stop_after)
        print(json.dumps(value, indent=2))
        return
    if args.command in ("evaluate-subtype", "evaluate-hierarchy"):
        from src.hierarchical import evaluate_subtype, evaluate_hierarchy
        from src.experiment_artifacts import SELECTION_PATH
        evaluate = evaluate_subtype if args.command == "evaluate-subtype" else evaluate_hierarchy
        print(json.dumps(evaluate(args.selection or SELECTION_PATH, args.batch_size), indent=2))
        return
    if args.command == "hierarchy-examples":
        from src.hierarchical_report import generate_examples
        if args.evaluation_dir is None:
            parser.error("hierarchy-examples requires --evaluation-dir")
        print(json.dumps(generate_examples(args.evaluation_dir), indent=2))
        return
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
        if args.subtype:
            from src.hierarchical import HierarchicalRuntime
            from src.hierarchical_outputs import serialize_result, save_hierarchical
            from src.experiment_artifacts import SELECTION_PATH
            runtime = HierarchicalRuntime(args.selection or SELECTION_PATH)
            result = runtime.infer(args.image, gradcam=args.gradcam,
                                   binary_target=args.target_class, subtype_target=args.subtype_target_class)
            metadata = save_hierarchical(result, str(args.image)) if args.gradcam else serialize_result(result)
            print(json.dumps(metadata, indent=2))
            if args.show:
                from src.gradcam_outputs import show_visualization
                show_visualization(metadata["files"]["visualization"])
        elif args.gradcam:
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
