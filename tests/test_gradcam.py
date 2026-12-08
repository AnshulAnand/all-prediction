"""Actual frozen EfficientNet attribution, invariance and failure cleanup checks."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from src.dataset import load_splits
from src.gradcam import TARGET_LAYER, normalize_heatmap, overlay_heatmap, color_heatmap
from src.gradcam_outputs import save_gradcam, show_visualization
from src.predict import load_model, infer_image, predict_image


class GradCAMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.device = load_model(device=torch.device("cpu"))
        splits = load_splits()
        cls.paths = [Path(splits.loc[(splits.split == "test") & (splits.label == k), "path"].iloc[0]) for k in (0, 1)]

    def test_real_predictions_gradient_flow_single_forward_and_no_mutation(self):
        state = {k: v.clone() for k, v in self.model.state_dict().items()}
        flags = [p.requires_grad for p in self.model.parameters()]
        for expected, path in enumerate(self.paths):
            plain = predict_image(path, model=self.model)
            forwards = []
            handle = self.model.register_forward_hook(lambda *args: forwards.append(1))
            try:
                result = infer_image(path, model=self.model, gradcam=True)
            finally:
                handle.remove()
            self.assertEqual(len(forwards), 1)
            self.assertEqual(result["predicted_label"], expected)
            self.assertEqual(result["predicted_label"], plain["predicted_label"])
            np.testing.assert_allclose(list(result["probabilities"].values()), list(plain["probabilities"].values()), atol=1e-6, rtol=1e-6)
            heatmap = result["heatmap"]
            self.assertEqual(heatmap.shape, (result["original"].height, result["original"].width))
            self.assertTrue(np.isfinite(heatmap).all())
            self.assertGreaterEqual(heatmap.min(), 0)
            self.assertLessEqual(heatmap.max(), 1)
            self.assertEqual(result["overlay"].mode, "RGB")
            self.assertEqual(result["overlay"].size, result["original"].size)
            self.assertEqual(result["gradcam"]["activation_shape"], [1, 1280, 7, 7])
        for k, v in self.model.state_dict().items():
            self.assertTrue(torch.equal(v, state[k]), k)
        self.assertEqual(flags, [p.requires_grad for p in self.model.parameters()])
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertFalse(self.model.training)

    def test_repeated_targets_pil_input_and_hooks(self):
        layer = self.model.get_submodule(TARGET_LAYER)
        count = len(layer._forward_hooks)
        with Image.open(self.paths[0]) as image:
            maps = []
            for target in ("Benign", "ALL", "Benign"):
                result = infer_image(image, model=self.model, gradcam=True, target_class=target)
                self.assertEqual(result["explained_class"], target)
                self.assertEqual(result["predicted_class"], "Benign")
                self.assertEqual(len(layer._forward_hooks), count)
                maps.append(result["heatmap"])
            np.testing.assert_array_equal(maps[0], maps[2])
            self.assertFalse(np.array_equal(maps[0], maps[1]))

    def test_gradient_map_matches_independent_linear_head_cam(self):
        # At features.8, eval-mode EfficientNet is GAP -> Linear. Therefore
        # d(logit_c)/d(A_kij) = classifier_weight[c,k] / (H*W).
        activations = []
        layer = self.model.get_submodule(TARGET_LAYER)
        handle = layer.register_forward_hook(lambda module, args, output: activations.append(output.detach()))
        try:
            result = infer_image(self.paths[1], model=self.model, gradcam=True, target_class="ALL")
        finally:
            handle.remove()
        features = activations[0]
        weights = self.model.classifier[-1].weight[1].detach()[None, :, None, None] / 49
        reference = (features * weights).sum(dim=1)[0].clamp_min(0)
        reference = reference - reference.min()
        reference = reference / reference.max() if reference.max() > 0 else torch.zeros_like(reference)
        reference = torch.nn.functional.interpolate(reference[None, None],
                    size=(result["original"].height, result["original"].width),
                    mode="bilinear", align_corners=False)[0, 0].numpy()
        np.testing.assert_allclose(result["heatmap"], reference, atol=1e-6, rtol=1e-6)

    def test_hook_removed_when_gradient_computation_fails(self):
        layer = self.model.get_submodule(TARGET_LAYER)
        count = len(layer._forward_hooks)
        with patch("torch.autograd.grad", side_effect=ValueError("test gradient failure")):
            with self.assertRaisesRegex(ValueError, "test gradient failure"):
                infer_image(self.paths[0], model=self.model, gradcam=True)
        self.assertEqual(len(layer._forward_hooks), count)

    def test_nonfinite_model_output_cleanup_and_inference_mode_rejected(self):
        layer = self.model.get_submodule(TARGET_LAYER)
        count = len(layer._forward_hooks)
        handle = self.model.register_forward_hook(lambda module, args, output: output * float("nan"))
        try:
            with self.assertRaisesRegex(ValueError, "finite two-class logits"):
                infer_image(self.paths[0], model=self.model, gradcam=True)
        finally:
            handle.remove()
        self.assertEqual(len(layer._forward_hooks), count)
        with torch.inference_mode():
            with self.assertRaisesRegex(ValueError, "outside torch.inference_mode"):
                infer_image(self.paths[0], model=self.model, gradcam=True)

    def test_nonsquare_pil_and_windows_viewer_dispatch(self):
        image = Image.new("RGBA", (137, 83), color=(100, 150, 200, 255))
        with torch.no_grad():
            result = infer_image(image, model=self.model, gradcam=True)
        self.assertEqual(result["heatmap"].shape, (83, 137))
        self.assertEqual(result["original"].mode, "RGB")
        self.assertEqual(result["overlay"].size, (137, 83))
        with patch("os.startfile", create=True) as viewer:
            show_visualization("example.png")
            viewer.assert_called_once_with(str(Path("example.png").resolve()))

    def test_zero_map_nonfinite_and_invalid_inputs(self):
        zero = normalize_heatmap(torch.zeros(7, 7))
        self.assertTrue(torch.equal(zero, torch.zeros_like(zero)))
        self.assertTrue(torch.equal(normalize_heatmap(-torch.ones(7, 7)), zero))
        image = Image.new("RGB", (8, 9), color="white")
        np.testing.assert_array_equal(np.asarray(overlay_heatmap(image, np.zeros((9, 8)))), np.asarray(image))
        with self.assertRaises(ValueError): normalize_heatmap(torch.tensor([[float("nan")]]))
        with self.assertRaises(ValueError): color_heatmap(np.array([[float("inf")]]))
        with self.assertRaises(ValueError): infer_image(image, model=self.model, gradcam=True, target_class="other")
        with self.assertRaises(ValueError): infer_image(image, model=self.model, target_class="ALL")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.png"
            path.write_text("not an image")
            with self.assertRaises(OSError): infer_image(path, model=self.model, gradcam=True)

    def test_unique_paths_for_identical_source_names(self):
        result = infer_image(self.paths[0], model=self.model, gradcam=True)
        with tempfile.TemporaryDirectory() as directory:
            first = save_gradcam(result, "same.jpg", root=Path(directory))
            second = save_gradcam(result, "same.jpg", root=Path(directory))
            self.assertNotEqual(first["gradcam"]["files"], second["gradcam"]["files"])
            for name, path in first["gradcam"]["files"].items():
                self.assertTrue(Path(path).is_file())
                if name != "prediction":
                    with Image.open(path) as image: image.verify()


if __name__ == "__main__":
    unittest.main()
