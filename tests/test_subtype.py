"""Task, split, model and resumable-training regression tests; no real training."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
import pandas as pd

from src import config
from src.dataset import load_splits
from src.subtype_data import derive_subtype_frame
from src.tasks import BINARY, SUBTYPE, FINAL
from src.model import create_efficientnet_b0
from src.train import fit
from src.baseline import sha256
from src.utils import seed_everything
from src.inference_core import load_task_model


class SubtypeTests(unittest.TestCase):
    def test_mapping_projection_and_preservation(self):
        digest = sha256(config.SPLIT_PATH)
        original = load_splits()
        before = original.copy(deep=True)
        subset = derive_subtype_frame(original)
        self.assertEqual(SUBTYPE.mapping, {"Early": 0, "Pre": 1, "Pro": 2})
        self.assertEqual(FINAL.mapping, {"Benign": 0, "Early": 1, "Pre": 2, "Pro": 3})
        self.assertEqual(subset.groupby('split').size().to_dict(), {'test':414,'train':1926,'val':412})
        self.assertNotIn('Benign', subset.source_class.values)
        self.assertTrue((subset.binary_label == 1).all())
        pd.testing.assert_frame_equal(original, before)
        self.assertEqual(sha256(config.SPLIT_PATH), digest)
        broken = original.copy(); broken.loc[0,'source_class'] = 'unknown'
        with self.assertRaises(ValueError): derive_subtype_frame(broken)

    def test_models_and_old_checkpoint(self):
        for n in (2,3):
            model = create_efficientnet_b0(False, num_classes=n).eval()
            with torch.inference_mode(): result = model(torch.zeros(1,3,224,224))
            self.assertEqual(tuple(result.shape), (1,n))
            self.assertEqual(sum(p.numel() for p in model.classifier.parameters()),1281*n)
        saved = torch.load(config.MODEL_PATH,map_location='cpu',weights_only=False)
        create_efficientnet_b0(False).load_state_dict(saved['model_state_dict'],strict=True)
        with self.assertRaises(ValueError): SUBTYPE.target('ALL')
        with self.assertRaises(ValueError): BINARY.target(2)

    def test_resume_keeps_best_loss_and_task_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); model=torch.nn.Linear(2,3)
            metadata={'split_sha256':'fixture','task_id':SUBTYPE.task_id}
            def run(loss, accuracy): return {'loss':loss,'accuracy':accuracy}
            with patch('src.train.run_epoch',side_effect=[run(.9,.4),run(.4,.5),run(.7,.6),run(.5,.7)]):
                fit(model,{'train':None,'val':None},torch.device('cpu'),epochs=2,checkpoint_path=root/'best.pth',
                    class_names=SUBTYPE.class_names,checkpoint_metadata=metadata,last_checkpoint_path=root/'last.pth')
            with patch('src.train.run_epoch',side_effect=[run(.5,.8),run(.45,.9)]):
                history=fit(model,{'train':None,'val':None},torch.device('cpu'),epochs=1,checkpoint_path=root/'next.pth',
                    class_names=SUBTYPE.class_names,checkpoint_metadata=metadata,
                    resume_checkpoint=root/'last.pth',epoch_offset=2)
            self.assertEqual(history[0]['epoch'],3)
            self.assertFalse((root/'next.pth').exists())
            saved=torch.load(root/'best.pth',weights_only=False)
            self.assertEqual(saved['class_names'],SUBTYPE.class_names)
            self.assertEqual(saved['epoch'],1)

    def test_resume_matches_uninterrupted_optimizer_and_rng_trajectory(self):
        def model():
            return torch.nn.Sequential(torch.nn.Linear(2,4),torch.nn.ReLU(),torch.nn.Dropout(.3),torch.nn.Linear(4,3))
        batch=(torch.tensor([[.1,.4],[.6,.2],[.3,.9]]),torch.tensor([0,1,2]),['a','b','c'])
        loaders={'train':[batch],'val':[batch]};metadata={'split_sha256':'unit-fixture','task_id':'all_subtype'}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            seed_everything(42);full=model()
            full_history=fit(full,loaders,torch.device('cpu'),epochs=4,patience=0,
                checkpoint_path=root/'full.pth',class_names=SUBTYPE.class_names,checkpoint_metadata=metadata)
            seed_everything(42);partial=model()
            fit(partial,loaders,torch.device('cpu'),epochs=2,patience=0,checkpoint_path=root/'part.pth',
                class_names=SUBTYPE.class_names,checkpoint_metadata=metadata,last_checkpoint_path=root/'last.pth')
            resumed=model()
            continuation=fit(resumed,loaders,torch.device('cpu'),epochs=2,patience=0,
                checkpoint_path=root/'resume.pth',class_names=SUBTYPE.class_names,checkpoint_metadata=metadata,
                resume_checkpoint=root/'last.pth',epoch_offset=2)
            for name,value in full.state_dict().items():self.assertTrue(torch.equal(value,resumed.state_dict()[name]),name)
            for expected,actual in zip(full_history[2:],continuation):
                self.assertEqual(expected['train_loss'],actual['train_loss'])
                self.assertEqual(expected['val_loss'],actual['val_loss'])

    def test_incompatible_checkpoint_rejected(self):
        with self.assertRaises(ValueError):load_task_model(config.MODEL_PATH,SUBTYPE)
        with self.assertRaises(FileNotFoundError):load_task_model(Path('missing_checkpoint.pth'),BINARY)


if __name__=='__main__': unittest.main()
