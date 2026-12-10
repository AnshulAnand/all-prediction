"""Routing, probability semantics, metrics and attribution without training."""
import unittest
from unittest.mock import Mock
import numpy as np
import torch
from PIL import Image

from src.hierarchical import infer_hierarchical_image
from src.multiclass_evaluate import compute_multiclass_metrics
from src.model import create_efficientnet_b0
from src.inference_core import infer_preprocessed, prepare_image
from src.tasks import SUBTYPE


class Fixed(torch.nn.Module):
    def __init__(self,scores):
        super().__init__();self.bias=torch.nn.Parameter(torch.tensor(scores).log());self.calls=0
    def forward(self,images):
        self.calls+=1
        return self.bias[None].expand(len(images),-1)


class HierarchicalTests(unittest.TestCase):
    def test_benign_skips_and_all_invokes_subtype(self):
        image=Image.new('RGB',(103,79),'white'); loader=Mock(side_effect=RuntimeError('must not run'))
        benign=Fixed([.8,.2])
        result=infer_hierarchical_image(image,binary_model=benign,subtype_loader=loader)
        self.assertFalse(result['subtype']['executed']);loader.assert_not_called()
        self.assertEqual(result['final']['predicted_class'],'Benign');self.assertIsNone(result['combined_scores'])
        all_model=Fixed([.49,.51]);subtype=Fixed([.34,.33,.33]);loader=Mock(return_value=subtype)
        result=infer_hierarchical_image(image,binary_model=all_model,subtype_loader=loader)
        loader.assert_called_once();self.assertEqual(subtype.calls,1)
        self.assertEqual(result['final']['predicted_class'],'Early')
        self.assertEqual(max(result['combined_scores'],key=result['combined_scores'].get),'Benign')
        self.assertAlmostEqual(sum(result['combined_scores'].values()),1,places=6)
        self.assertAlmostEqual(result['subtype']['conditional_probabilities']['Early'],.34,places=6)
        with self.assertRaises(FileNotFoundError): infer_hierarchical_image(image,binary_model=all_model)
        with self.assertRaises(ValueError): infer_hierarchical_image(image,binary_model=benign,subtype_target='ALL')

    def test_multiclass_metrics_order_support_and_empty_predictions(self):
        result=compute_multiclass_metrics([0,0,1,1,2,2],[0,1,1,1,0,2],SUBTYPE.class_names)
        self.assertEqual(result['confusion_matrix'],[[1,1,0],[0,2,0],[1,0,1]])
        self.assertAlmostEqual(result['accuracy'],4/6)
        self.assertAlmostEqual(result['balanced_accuracy'],2/3)
        self.assertAlmostEqual(result['macro']['precision'],(.5+2/3+1)/3)
        self.assertEqual(sum(x['support'] for x in result['per_class'].values()),6)
        result=compute_multiclass_metrics([0,1,2],[0,0,0],SUBTYPE.class_names)
        self.assertEqual(result['no_predicted_samples'],['Pre','Pro'])
        self.assertEqual(result['per_class']['Pre']['precision'],0)
        self.assertEqual(len(compute_multiclass_metrics([0,1,2,3],[0,1,2,3],['Benign','Early','Pre','Pro'])['confusion_matrix']),4)
        with self.assertRaises(ValueError): compute_multiclass_metrics([3],[0],SUBTYPE.class_names)

    def test_three_class_gradcam_targets_and_state(self):
        torch.manual_seed(42);model=create_efficientnet_b0(False,num_classes=3).eval()
        state={k:v.clone() for k,v in model.state_dict().items()}
        image,tensor=prepare_image(Image.new('RGB',(137,83),'red'),torch.device('cpu'))
        plain=infer_preprocessed(model,tensor,image,SUBTYPE)
        for target in ('Early','Pre','Pro','Early'):
            with unittest.mock.patch.object(model,'forward',wraps=model.forward) as forward:
                cam=infer_preprocessed(model,tensor,image,SUBTYPE,True,target)
                self.assertEqual(forward.call_count,1)
            self.assertEqual(cam['explained_class'],target)
            self.assertEqual(cam['heatmap'].shape,(83,137))
            self.assertTrue(np.isfinite(cam['heatmap']).all())
            self.assertGreaterEqual(cam['heatmap'].min(),0);self.assertLessEqual(cam['heatmap'].max(),1)
            np.testing.assert_allclose(list(cam['probabilities'].values()),list(plain['probabilities'].values()),atol=1e-6)
        self.assertEqual(len(model.features[8]._forward_hooks),0)
        self.assertTrue(all(torch.equal(v,state[k]) for k,v in model.state_dict().items()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))


if __name__=='__main__':unittest.main()
