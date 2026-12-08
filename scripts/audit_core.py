"""Read-only audit of completed ML experiments; writes new report evidence only."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hashlib
import importlib.metadata as md
import json
import platform
import subprocess
import unittest
from io import StringIO

import numpy as np
import pandas as pd
from PIL import Image
import torch

from src import config
from src.dataset import load_splits, get_transforms, discover_images
from src.evaluate import compute_metrics
from src.model import CustomCNN
from src.predict import load_model, infer_image
from src.utils import load_checkpoint

OUT = ROOT / 'report_assets'
if OUT.exists():
    raise FileExistsError('report_assets already exists; preserve/review existing evidence first')
(OUT / 'audit').mkdir(parents=True)
(OUT / 'source_data').mkdir()

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')

def extended(m):
    (tn,fp),(fn,tp)=m['confusion_matrix']
    specificity=tn/(tn+fp)
    return {**m,'specificity':specificity,'balanced_accuracy':(specificity+tp/(tp+fn))/2,
            'false_positive_rate':fp/(tn+fp),'false_negative_rate':fn/(tp+fn)}

f=load_splits()
assert not f.isna().any().any() and not f.path.str.lower().duplicated().any()
assert (f.source_class.map(config.FOLDER_LABELS)==f.label).all()
actual=discover_images(verify=True)
assert set(actual.path)==set(f.path) and len(actual)==3256
test=f.loc[f.split=='test'].reset_index(drop=True)
report_path=next((ROOT/'outputs/gradcam/report_examples').rglob('report_examples.json'))
report=json.loads(report_path.read_text())
saved_predictions=[pd.read_csv(report_path.parent/'heldout_predictions.csv'),pd.read_csv(ROOT/'outputs/custom_cnn/test_predictions.csv')]
metric_paths=['outputs/metrics/test_metrics.json','outputs/custom_cnn/test_metrics.json']
history_paths=['outputs/metrics/training_history.json','outputs/custom_cnn/training_history.json']
checkpoint_paths=[config.MODEL_PATH,ROOT/'outputs/custom_cnn/best_custom_cnn.pth']
models={}
model,device=load_model(device=torch.device('cpu'))
cnn=CustomCNN()
cnn.load_state_dict(load_checkpoint(checkpoint_paths[1],torch.device('cpu'))['model_state_dict'])
cnn.eval()
shape_records={}
for name, net in [('EfficientNet-B0',model),('Custom CNN',cnn)]:
    shapes=[]
    handles=[]
    modules=list(net.features.named_children())
    for key,module in modules:
        handles.append(module.register_forward_hook(lambda module,args,out,key=key:shapes.append({'module':'features.'+key,'shape':list(out.shape)})))
    with torch.inference_mode():
        result=net(torch.zeros(1,3,224,224))
    for handle in handles:handle.remove()
    shape_records[name]={'input':[1,3,224,224],'features':shapes,'output':list(result.shape)}
for index,(name,net,preds) in enumerate(zip(('EfficientNet-B0','Custom CNN'),(model,cnn),saved_predictions)):
    assert list(preds.path)==list(test.path)
    assert list(preds.actual_label)==list(test.label)
    assert np.isfinite(preds[['confidence','benign_probability','all_probability']].to_numpy()).all()
    assert np.allclose(preds.benign_probability+preds.all_probability,1,atol=1e-6)
    saved=json.loads((ROOT/metric_paths[index]).read_text())
    measured=compute_metrics(preds.to_dict('records'))
    for key,value in measured.items(): assert value==saved[key],(name,key,value,saved[key])
    history=json.loads((ROOT/history_paths[index]).read_text())
    checkpoint=load_checkpoint(checkpoint_paths[index],torch.device('cpu'))
    best=min(history['history'],key=lambda row:row['val_loss'])
    assert checkpoint['epoch']==saved['checkpoint_epoch']==best['epoch']
    assert checkpoint['validation']['loss']==best['val_loss']
    assert checkpoint['class_names']==('Benign','ALL') or checkpoint['class_names']==['Benign','ALL']
    assert checkpoint['image_size']==224
    hp={'seed':42,'batch_size':history['batch_size'],'learning_rate':history['learning_rate'],
        'loss':'unweighted CrossEntropyLoss','optimizer':'AdamW',
        'optimizer_checkpoint_settings':{k:v for k,v in checkpoint['optimizer_state_dict']['param_groups'][0].items() if k!='params'},
        'epochs_completed':len(history['history']),'num_workers':0,'patience':4,
        'checkpoint_selection':'lowest validation loss; test data not used for selection'}
    pred_name=('efficientnet_test_predictions.csv','custom_cnn_test_predictions.csv')[index]
    preds.to_csv(OUT/'source_data'/pred_name,index=False)
    models[name]={'metrics':extended(saved),'history':history['history'],'hyperparameters':hp,
        'checkpoint':{'source_path':str(checkpoint_paths[index].relative_to(ROOT)),'sha256':digest(checkpoint_paths[index]),'bytes':checkpoint_paths[index].stat().st_size,'epoch':checkpoint['epoch'],'validation':checkpoint['validation']},
        'total_parameters':sum(p.numel() for p in net.parameters()),'trainable_parameters':sum(p.numel() for p in net.parameters() if p.requires_grad),
        'epoch_train_validation_seconds':sum(r['seconds'] for r in history['history']),
        'fit_wall_seconds':history.get('fit_wall_seconds'),
        'historical_environment':{key:history.get(key) for key in ('device','platform','processor','python','torch','torch_threads','started_utc')},
        'historical_device_evidence':'CPU in saved executed notebook' if index==0 else 'CPU in saved training metadata',
        'prediction_evidence':'source_data/'+pred_name,
        'false_negative_images':preds.loc[(preds.actual_label==1)&(preds.predicted_label==0),'path'].tolist()}
    for source in (metric_paths[index],history_paths[index]):
        (OUT/'source_data'/Path(source).name.replace('test_metrics',('efficientnet','custom_cnn')[index]+'_metrics').replace('training_history',('efficientnet','custom_cnn')[index]+'_history')).write_bytes((ROOT/source).read_bytes())
f.to_csv(OUT/'source_data/image_splits.csv',index=False)
state={k:v.clone() for k,v in model.state_dict().items()}
smoke=[]
for case in report['cases']:
    plain=infer_image(case['path'],model=model)
    cam=infer_image(case['path'],model=model,gradcam=True)
    assert plain['predicted_label']==case['predicted_label']==cam['predicted_label']
    delta=max(abs(plain['probabilities'][k]-cam['probabilities'][k]) for k in plain['probabilities'])
    assert delta<=1e-6 and np.isfinite(cam['heatmap']).all()
    assert cam['heatmap'].min()>=0 and cam['heatmap'].max()<=1
    assert cam['heatmap'].shape==(cam['original'].height,cam['original'].width)
    smoke.append({'image':Path(case['path']).name,'case':case['case'],'probability_delta':delta,'metadata':cam['gradcam']})
for label in (0,1):
    row=test.loc[test.label==label].iloc[0]
    tensor=get_transforms(False)(Image.open(row.path).convert('RGB')).unsqueeze(0)
    with torch.inference_mode():probs=torch.softmax(cnn(tensor),dim=1)[0].tolist()
    recorded=saved_predictions[1].loc[saved_predictions[1].path==row.path].iloc[0]
    assert abs(probs[1]-recorded.all_probability)<1e-6
explicit=infer_image(report['cases'][1]['path'],model=model,gradcam=True,target_class='Benign')
assert explicit['predicted_class']=='ALL' and explicit['explained_class']=='Benign'
assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items())
assert len(model.features[8]._forward_hooks)==0 and all(p.grad is None for p in model.parameters())
notebooks=[]
for path in sorted((ROOT/'notebooks').glob('*.ipynb')):
    nb=json.loads(path.read_text(encoding='utf-8'))
    errors=[o for c in nb['cells'] for o in c.get('outputs',[]) if o.get('output_type')=='error']
    assert not errors
    notebooks.append({'path':str(path.relative_to(ROOT)),'cells':len(nb['cells']),'executed_code_cells':sum(c.get('execution_count') is not None for c in nb['cells']),'saved_errors':0,'executed_during_audit':False})
suite=unittest.TestSuite()
for pattern in ('test_baseline.py','test_gradcam.py'):
    suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=pattern))
stream=StringIO()
result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
(OUT/'audit/core_tests.txt').write_text(stream.getvalue(),encoding='utf-8')
assert result.wasSuccessful()
cli=[]
for case,flags in [(report['cases'][0],[]),(report['cases'][0],['--gradcam']),(report['cases'][1],['--gradcam','--target-class','Benign'])]:
    command=[sys.executable,'-B','main.py','predict','--image',case['path'],*flags]
    run=subprocess.run(command,cwd=ROOT,text=True,capture_output=True,check=True)
    value=json.loads(run.stdout[run.stdout.index('{'):])
    if flags:
        assert all(Path(path).is_file() for path in value['gradcam']['files'].values())
    cli.append({'command':subprocess.list2cmdline(command),'result':value})
dump(OUT/'audit/cli_smoke.json',cli)
pair=saved_predictions[0].merge(saved_predictions[1],on='path',suffixes=('_efficientnet','_cnn'),validate='one_to_one')
e=pair.actual_label_efficientnet==pair.predicted_label_efficientnet
c=pair.actual_label_cnn==pair.predicted_label_cnn
paired={'both_correct':int((e&c).sum()),'efficientnet_only_correct':int((e&~c).sum()),'cnn_only_correct':int((~e&c).sum()),'both_wrong':int((~e&~c).sum()),'inference_status':'descriptive paired image-level counts only; no independence or significance claim'}
current={'python':platform.python_version(),'platform':platform.platform(),'processor':platform.processor(),'device':str(device),'cuda_available':torch.cuda.is_available(),'torch_threads':torch.get_num_threads(),'packages':{p:md.version(p) for p in ('torch','torchvision','numpy','pandas','scikit-learn','matplotlib','Pillow','notebook')}}
details={'project':{'title':'Deep Learning-Based Detection of Acute Lymphoblastic Leukemia from Microscopic Blood Smear Images','level':'7th-semester BTP mini-project','scope':['Phase 1 — EfficientNet-B0','Phase 2 — Explainable AI using Grad-CAM','Phase 3 — Comparative Model Analysis'],'output_unit':'individual image; academic screening only'},
    'dataset':{'root':str(config.DATASET_ROOT),'subset':'Original','total_images':len(f),'source_counts':{k:int(v) for k,v in f.source_class.value_counts().items()},'binary_counts':{'Benign':int((f.label==0).sum()),'ALL':int((f.label==1).sum())},'binary_percentages':{'Benign':100*(f.label==0).mean(),'ALL':100*(f.label==1).mean()},'mapping':config.FOLDER_LABELS,'class_order':config.CLASS_NAMES,'patient_identifiers':None,'provenance_status':'local download metadata/version/checksum unavailable; public candidate matches folder structure and exact counts'},
    'split':{'seed':42,'unit':'image','stratification':'source_class','requested_ratios':[.70,.15,.15],'counts':{k:int(v) for k,v in f.split.value_counts().items()},'by_source':{k:{s:int(v) for s,v in g.source_class.value_counts().items()} for k,g in f.groupby('split')},'manifest':'source_data/image_splits.csv','original_manifest_sha256':digest(config.SPLIT_PATH)},
    'preprocessing':{'mode':'RGB','size':[224,224],'tensor':'float32 CHW, pixel values /255 before normalization','mean':[.485,.456,.406],'std':[.229,.224,.225],'resize_interpolation':'bilinear, antialias=True'},
    'augmentation':{'training_only':True,'initial_resize':[240,240],'random_resized_crop':{'size':[224,224],'scale':[.9,1.],'aspect_ratio':[.75,4/3]},'horizontal_flip_probability':.5,'rotation_degrees':[-10,10],'rotation_interpolation':'nearest','rotation_fill':0},
    'models':models,'verified_tensor_shapes':shape_records,'paired_comparison':paired,
    'majority_all_baseline':{'full_dataset_accuracy':float((f.label==1).mean()),'test_accuracy':float((test.label==1).mean()),'test_confusion_matrix':[[0,75],[0,414]],'test_specificity':0.,'test_all_recall':1.,'test_balanced_accuracy':.5},
    'audit_environment':current,'notebook_audit':notebooks,
    'gradcam':{'target_layer':'features.8','activation_shape':[1,1280,7,7],'score':'selected raw class logit','channel_weights':'spatial mean of class-logit gradients','map':'ReLU weighted activations; subtract minimum, divide maximum; zero-safe','resize':'bilinear to original image dimensions, align_corners=False','overlay_alpha':.4,'colormap':'inferno','model_mode':'eval','frozen_backbone_strategy':'input requires_grad=True; autograd.grad with respect to captured activation','hook_cleanup':'finally; no retained hooks','examples':report['cases'],'report_source_path':str(report_path.relative_to(ROOT))},
    'audit':{'readable_original_images':len(actual),'manifest_unique_paths':True,'predictions_exactly_aligned':True,'metrics_match_saved_artifacts':True,'checkpoints_load_strictly':True,'checkpoint_selection_verified':True,'unit_tests_passed':result.testsRun,'smoke_cases':smoke,'explicit_target_verified':True,'model_state_unchanged_in_memory':True,'notebooks_executed':False,'no_training_performed':True,'no_split_regeneration':True},
    'reproducibility':{'safe_commands':['.venv\\Scripts\\python.exe -B -m unittest discover -s tests -p test_baseline.py -v','.venv\\Scripts\\python.exe -B -m unittest discover -s tests -p test_gradcam.py -v','python main.py predict --image PATH','python main.py predict --image PATH --gradcam','python main.py predict --image PATH --gradcam --target-class Benign'],
    'historical_commands_not_executed_during_audit':['python main.py train --epochs 3 --batch-size 16','python main.py evaluate','python main.py train-cnn --epochs 3 --batch-size 16 --learning-rate 0.001','python main.py evaluate-cnn --batch-size 16','python main.py compare']},
    'limitations':['Image-level split; possible patient overlap and optimistic performance.','Imbalanced classes; accuracy alone is insufficient.','One seed and three epochs per model; CNN maximum performance is unknown.','Architecture and external pretraining differ; no causal isolation of transfer learning.','Timing from separate sessions is not a controlled benchmark.','Softmax confidence is uncalibrated.','Grad-CAM is model attribution, not validated malignant-cell localization or biological reasoning.','No independent clinical, external dataset or patient-level validation.','No localization labels, calibration study or repeated-seed uncertainty estimates.','Dataset archive version and license were not independently established from local metadata.']}
dump(OUT/'EXPERIMENT_DETAILS.json',details)
print('Audit passed:',result.testsRun,'core tests;',len(actual),'readable images;',len(test),'aligned held-out predictions per model')
print('Paired:',paired)
