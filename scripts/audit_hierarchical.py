"""Non-training audit of the completed hierarchy and its protected predecessors."""
from pathlib import Path
import sys
import json
import unittest
from io import StringIO
from contextlib import redirect_stdout
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src import config
from src.baseline import sha256
from src.dataset import load_splits
from src.experiment_artifacts import AUDIT_ROOT,SELECTION_PATH,write_json,verify_preservation
from src.inference_core import read_selection
from src.hierarchical import HierarchicalRuntime
from src.multiclass_evaluate import compute_multiclass_metrics
from src.tasks import SUBTYPE,FINAL


def run_audit(subtype_dir,hierarchy_dir):
    directory=AUDIT_ROOT
    selection=read_selection(SELECTION_PATH)
    protocol=json.loads(Path(selection['protocol']).read_text())
    assert protocol['head_max_epochs']==10 and protocol['fine_tune_max_epochs']==5
    assert selection['selected']['validation']['loss']==min(c['validation']['loss'] for c in selection['candidates'])
    for candidate in selection['candidates']:
        assert sha256(Path(candidate['checkpoint']))==candidate['checkpoint_sha256']
        history=json.loads((Path(candidate['checkpoint']).parent/'training_history.json').read_text())['history']
        assert candidate['validation']['loss']==min(r['val_loss'] for r in history)
    f=load_splits();test=f.loc[f.split=='test']
    for task,base,count in [(SUBTYPE,Path(subtype_dir),414),(FINAL,Path(hierarchy_dir),489)]:
        assert SELECTION_PATH.stat().st_mtime_ns < (base/'metrics.json').stat().st_mtime_ns
        rows=pd.read_csv(base/'test_predictions.csv');metrics=json.loads((base/'metrics.json').read_text())
        expected=test.loc[test.label==1] if task==SUBTYPE else test
        assert len(rows)==count and rows.path.tolist()==expected.path.tolist()
        assert rows.actual_class.tolist()==expected.source_class.tolist()
        assert rows.actual_label.tolist()==[task.mapping[name] for name in expected.source_class]
        recomputed=compute_multiclass_metrics(rows.actual_label.tolist(),rows.predicted_label.tolist(),task.class_names)
        for key in ['accuracy','balanced_accuracy']:
            assert abs(recomputed[key]-metrics[key])<1e-12
        assert recomputed['confusion_matrix']==metrics['confusion_matrix']
        for average in ['macro','weighted']:
            for key in ['precision','recall','f1-score']:
                assert abs(recomputed[average][key]-metrics[average][key])<1e-12
        for name in task.class_names:
            for key,value in recomputed['per_class'][name].items():
                assert abs(value-metrics['per_class'][name][key])<1e-12
    rows=pd.read_csv(Path(hierarchy_dir)/'hierarchical_predictions.csv')
    assert int(rows.stage2_executed.sum())==419
    assert rows.loc[~rows.stage2_executed,'conditional_confidence'].isna().all()
    assert rows.loc[rows.actual_binary_label==0,'actual_subtype_label'].isna().all()
    actual_counts=rows.error_origin.value_counts().to_dict()
    breakdown=json.loads((Path(hierarchy_dir)/'error_propagation.json').read_text())
    for key in ['stage1_false_positive','stage1_false_negative','stage2_subtype_error','correct']:
        assert actual_counts.get(key,0)==breakdown[key]
    assert sum(actual_counts.values())==489
    old=pd.read_csv(ROOT/'report_assets/source_data/efficientnet_test_predictions.csv')
    current=pd.read_csv(Path(hierarchy_dir)/'stage1_predictions.csv')
    assert old.path.tolist()==current.path.tolist()
    assert old.predicted_label.tolist()==current.predicted_label.tolist()
    np.testing.assert_allclose(old[['benign_probability','all_probability']],
                               current[['benign_probability','all_probability']],atol=1e-6,rtol=0)
    runtime=HierarchicalRuntime(SELECTION_PATH,device=torch.device('cpu'));runtime.ensure_subtype()
    states=[{k:v.clone() for k,v in model.state_dict().items()} for model in [runtime.binary_model,runtime.subtype_model]]
    smokes=[]
    for source in FINAL.class_names:
        path=f.loc[(f.split=='val')&(f.source_class==source),'path'].iloc[0]
        plain=runtime.infer(path);cam=runtime.infer(path,gradcam=True)
        assert plain['final']==cam['final']
        for stage in ['binary','subtype']:
            item=cam[stage]
            if item['heatmap'] is None:continue
            key='probabilities' if stage=='binary' else 'conditional_probabilities'
            np.testing.assert_allclose(list(plain[stage][key].values()),list(item[key].values()),atol=1e-6,rtol=0)
            assert np.isfinite(item['heatmap']).all() and 0<=item['heatmap'].min()<=item['heatmap'].max()<=1
            assert item['heatmap'].shape==(cam['original'].height,cam['original'].width)
        smokes.append({'source':source,'path':path,'final_class':cam['final']['predicted_class'],
                       'subtype_executed':cam['subtype']['executed'],'probability_tolerance':1e-6})
    path=f.loc[(f.split=='val')&(f.source_class=='Early'),'path'].iloc[0]
    for target in ['Early','Pre','Pro','Early']:
        cam=runtime.infer(path,gradcam=True,binary_target='Benign',subtype_target=target)
        assert cam['binary']['explained_class']=='Benign'
        assert cam['subtype']['explained_class']==target
    for model,state in zip([runtime.binary_model,runtime.subtype_model],states):
        assert not model.training and len(model.features[8]._forward_hooks)==0
        assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items())
        assert all(p.grad is None for p in model.parameters())
    stream=StringIO();suite=unittest.TestSuite()
    for pattern in ['test_baseline.py','test_gradcam.py','test_subtype.py','test_hierarchical.py','test_hierarchical_cli.py']:
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=pattern))
    with redirect_stdout(stream): result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (directory/'core_tests.txt').write_text(stream.getvalue(),encoding='utf-8')
    assert result.wasSuccessful(),stream.getvalue()
    record={'core_tests_passed':result.testsRun,'subtype_test_images':414,'hierarchy_test_images':489,
            'metrics_recomputed_from_predictions':True,'stage1_predictions_match_historical':True,
            'stage2_invocations':419,'gradcam_smokes':smokes,'all_targets_verified':True,
            'hooks_remaining':0,'inference_state_unchanged':True,'selection_before_test':True,
            'subtype_evaluation_dir':str(subtype_dir),'hierarchy_evaluation_dir':str(hierarchy_dir),
            'no_experiment_training_or_split_regeneration_in_audit':True,
            'preservation':verify_preservation(destination=directory/'preservation_after.json')}
    write_json(directory/'verification.json',record)
    print(json.dumps(record,indent=2))
    return record


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--subtype-dir',required=True,type=Path)
    parser.add_argument('--hierarchy-dir',required=True,type=Path);args=parser.parse_args()
    run_audit(args.subtype_dir,args.hierarchy_dir)
