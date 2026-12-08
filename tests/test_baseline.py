"""Checks for metric definitions, gradient flow, and checkpoint selection."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.baseline import extra_metrics, new_directory
from src.model import CustomCNN
from src.train import fit
from src.utils import load_checkpoint


class BaselineTests(unittest.TestCase):
    def test_specificity_uses_actual_benign_denominator(self):
        metrics = extra_metrics({"confusion_matrix": [[69, 6], [1, 413]]})
        self.assertAlmostEqual(metrics["specificity"], 69 / 75)
        self.assertAlmostEqual(metrics["balanced_accuracy"], (69 / 75 + 413 / 414) / 2)

    def test_cnn_shape_and_all_blocks_receive_gradients(self):
        torch.manual_seed(42)
        model = CustomCNN()
        logits = model(torch.randn(2, 3, 224, 224))
        self.assertEqual(tuple(logits.shape), (2, 2))
        torch.nn.CrossEntropyLoss()(logits, torch.tensor([0, 1])).backward()
        for parameter in model.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_best_checkpoint_uses_loss_even_when_accuracy_increases(self):
        outcomes = [{"loss": 1., "accuracy": .5}, {"loss": .2, "accuracy": .7},
                    {"loss": .8, "accuracy": .6}, {"loss": .3, "accuracy": .9}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pth"
            with patch("src.train.run_epoch", side_effect=outcomes):
                fit(CustomCNN(), {"train": [], "val": []}, torch.device("cpu"),
                    epochs=2, checkpoint_path=path)
            self.assertEqual(load_checkpoint(path, torch.device("cpu"))["epoch"], 1)

    def test_existing_outputs_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "keep.txt").write_text("keep")
            with self.assertRaises(FileExistsError):
                new_directory(path)
            self.assertEqual((path / "keep.txt").read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
