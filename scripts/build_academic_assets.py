"""Build academic narratives and figures only from audited saved experiments."""
from pathlib import Path
import json
import shutil
import textwrap
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import src
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

OUT=ROOT/'report_assets'
D=json.loads((OUT/'EXPERIMENT_DETAILS.json').read_text())
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
(OUT/'diagrams').mkdir(exist_ok=True)
E=D['models']['EfficientNet-B0']; C=D['models']['Custom CNN']
E['architecture']={'constructor':'torchvision.models.efficientnet_b0','pretraining':'IMAGENET1K_V1','features_parameters_frozen':True,'batchnorm_statistics_separately_frozen':False,'final_features':[1280,7,7],'pooling':'AdaptiveAvgPool2d(1)','head':'Dropout(0.2) then Linear(1280,2)','source':'src/model.py:create_efficientnet_b0; torchvision 0.29'}
C['architecture']={'constructor':'src.model.CustomCNN','pretraining':None,'blocks':[{'in_channels':i,'out_channels':o,'kernel':3,'stride':1,'padding':1,'bias':True,'activation':'ReLU','maxpool_kernel_stride':2} for i,o in [(3,16),(16,32),(32,64)]],'pooling':'AdaptiveAvgPool2d(1)','head':'Linear(64,2)','batchnorm':False,'dropout':False}
def write(name,text):
    (OUT/name).write_text(text.strip()+'\n',encoding='utf-8')
def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)
def pct(value):return f'{100*value:.4f}%'
comparison_keys=[('Accuracy','accuracy'),('ALL precision','precision'),('ALL recall/sensitivity','recall'),('ALL F1','f1'),('Specificity/Benign recall','specificity'),('Balanced accuracy','balanced_accuracy'),('False-positive rate','false_positive_rate'),('False-negative rate','false_negative_rate')]
comparison=table(['Statistic','EfficientNet-B0','Custom CNN'],[(label,pct(E['metrics'][key]),pct(C['metrics'][key])) for label,key in comparison_keys]+[
    ('TN / FP / FN / TP','69 / 6 / 1 / 413','27 / 48 / 1 / 413'),
    ('Best epoch / completed epochs','3 / 3','3 / 3'),
    ('Total parameters',f"{E['total_parameters']:,}",f"{C['total_parameters']:,}"),
    ('Trainable parameters',f"{E['trainable_parameters']:,}",f"{C['trainable_parameters']:,}"),
    ('Recorded epoch time (s)',f"{E['epoch_train_validation_seconds']:.6f}",f"{C['epoch_train_validation_seconds']:.6f}"),
    ('Fit wall time (s)','Unavailable',f"{C['fit_wall_seconds']:.6f}"),
    ('Checkpoint bytes',f"{E['checkpoint']['bytes']:,}",f"{C['checkpoint']['bytes']:,}")])
split_table=table(['Source','Binary label','Train','Validation','Test','Total'],[(s,0 if s=='Benign' else 1,D['split']['by_source']['train'][s],D['split']['by_source']['val'][s],D['split']['by_source']['test'][s],D['dataset']['source_counts'][s]) for s in ['Benign','Early','Pre','Pro']]+[('Total','—',2279,488,489,3256)])
case_table=table(['Case','Image','Dataset truth','Predicted / explained','Confidence'],[(c['title'],Path(c['path']).name,c['actual_class'],c['predicted_class']+' / '+c['gradcam']['explained_class'],pct(c['confidence'])) for c in D['gradcam']['examples']])
limitations='''The split is image-level, not patient-level. Potential patient overlap cannot be ruled out, so the reported classification performance may be optimistic for unseen patients. The dataset is substantially imbalanced; accuracy alone is insufficient. Both experiments use one seed and three completed epochs. Architecture, trainable parameter count and external pretraining differ, preventing a causal claim that pretraining alone explains the gap. Softmax confidence is uncalibrated. Grad-CAM is model attribution, not validated malignant-cell localization or proof of medically meaningful features. There is no independent clinical, external-dataset or patient-separated validation. These results describe an academic image-screening prototype, not a clinical diagnostic system.'''

# Existing pixels are copied, not regenerated or interpolated to imply more detail.
index=[]
def add_figure(filename,title,caption,observation,section,source=None):
    if source:
        shutil.copyfile(ROOT/source,FIG/filename)
    index.append({'filename':filename,'title':title,'caption':caption,'demonstrates':caption,'observations':observation,'section':section,'source':source or 'Generated from verified numerical artifacts during final audit'})
existing=[
('dataset_class_distribution.png','Original dataset source-class distribution','outputs/plots/class_distribution.png','Counts are 504 Benign, 985 Early, 963 Pre and 804 Pro. All malignant source categories map to ALL.','ALL contributes 2,752 of 3,256 images; this imbalance motivates class-specific metrics.','Dataset'),
('dataset_samples.png','Representative original microscopic images','outputs/plots/sample_images.png','One original image from each source folder is shown with its binary mapping.','Visible stain, background and cell-density variation motivates cautious generalization; these are examples, not localization annotations.','Dataset'),
('efficientnet_accuracy.png','EfficientNet-B0 recorded accuracy','outputs/plots/training_accuracy.png','Training and validation accuracy over the three completed head-training epochs.','Validation accuracy reaches 98.3607%; the selected checkpoint is determined by loss, not this accuracy.','Training results'),
('efficientnet_loss.png','EfficientNet-B0 recorded cross-entropy loss','outputs/plots/training_loss.png','Training and validation cross-entropy decrease over three epochs.','The minimum recorded validation loss is 0.082006 at epoch 3; later epochs were not tested.','Training results'),
('efficientnet_confusion_matrix.png','EfficientNet-B0 held-out confusion matrix','outputs/plots/confusion_matrix.png','Actual rows and predicted columns follow Benign, ALL ordering: [[69,6],[1,413]].','One of 414 ALL images is missed, and six of 75 Benign images are flagged.','Evaluation'),
('efficientnet_predictions.png','EfficientNet-B0 selected held-out predictions','outputs/predictions/sample_predictions.png','Selected real test predictions include errors first, with dataset labels and uncalibrated model confidence.','A wrong prediction can still carry a substantial score; confidence is not clinical certainty.','Error analysis'),
('cnn_accuracy.png','Custom CNN recorded accuracy','outputs/custom_cnn/plots/training_accuracy.png','Accuracy curves from the randomly initialized CNN on the same manifest.','The first two epochs are near majority-class accuracy; validation accuracy rises to 88.9344% at epoch 3. This is not evidence of convergence.','Baseline training'),
('cnn_loss.png','Custom CNN recorded cross-entropy loss','outputs/custom_cnn/plots/training_loss.png','Training and validation loss for three from-scratch CNN epochs.','Validation loss falls to 0.288134; the short initial run does not establish maximum achievable CNN performance.','Baseline training'),
('cnn_confusion_matrix.png','Custom CNN held-out confusion matrix','outputs/custom_cnn/plots/confusion_matrix.png','Actual rows and predicted columns follow Benign, ALL: [[27,48],[1,413]].','ALL recall is high but 48 false positives yield only 36% specificity.','Comparative evaluation'),
('cnn_predictions.png','Custom CNN selected held-out predictions','outputs/custom_cnn/plots/sample_predictions.png','Real test examples show CNN correct predictions and errors, without hiding the false negative.','Its false-negative image differs from EfficientNet’s false-negative image even though the counts agree.','Error analysis'),
('comparison_metrics.png','Held-out classification performance comparison','outputs/comparison/metric_comparison.png','Six metrics compare the two selected checkpoints on exactly the same 489 images.','Identical 99.7585% ALL recall coexists with 92% versus 36% specificity.','Comparative evaluation'),
('comparison_confusion_matrices.png','Side-by-side held-out confusion matrices','outputs/comparison/confusion_matrices.png','Both models have 413 TP and one FN; Benign predictions differ strongly.','EfficientNet has 42 fewer false positives. Matrices are descriptive image-level results.','Comparative evaluation'),
('comparison_training_curves.png','Recorded training and validation curves','outputs/comparison/training_curves.png','Loss and accuracy compare both three-epoch runs with separate train/validation curves.','The models begin from different initial knowledge; equal epochs do not equal equal optimization difficulty.','Training comparison')]
for filename,title,source,caption,obs,section in existing:add_figure(filename,title,caption,obs,section,source)
for case in D['gradcam']['examples']:
    filename='gradcam_'+case['case']+'.png'
    source=str(Path(case['gradcam']['files']['visualization']).relative_to(ROOT))
    obs={'true_negative':'The map is spatially coarse and does not delineate cells. Benign prediction score is 96.9881%.',
         'true_positive':'The ALL score is 99.9425%, but bright attribution at peripheral/background regions does not prove medically meaningful reasoning.',
         'false_positive':'Benign is predicted ALL at 58.4051%. Attribution near a peripheral region is descriptive and does not diagnose the cause of the error.',
         'false_negative':'ALL (Pre source) is predicted Benign at 58.6592%; the explanation targets Benign, the model decision, not the ground truth.'}[case['case']]
    add_figure(filename,case['title']+' with Grad-CAM',f"Ground truth {case['actual_class']}; predicted and explained class {case['predicted_class']}; model confidence {pct(case['confidence'])}. Original, heatmap and overlay share the original dimensions.",obs,'Explainability and error analysis',source)
report_source=Path(D['gradcam']['report_source_path']).parent/'report_examples.png'
add_figure('gradcam_four_cases.png','Four verified held-out Grad-CAM cases','Four actual test examples cover correct Benign, correct ALL, false positive and false negative decisions. Figures annotate ground truth, prediction, explained class and model confidence.','All maps are attribution evidence; no localization ground truth or clinical validity is established.','Explainability and error analysis',str(report_source))

f=pd.read_csv(OUT/'source_data/image_splits.csv')
counts=pd.crosstab(f['split'],f['source_class']).reindex(['train','val','test'])[['Benign','Early','Pre','Pro']]
fig,ax=plt.subplots(figsize=(9,5))
counts.plot.bar(stacked=True,ax=ax,color=['#367e8d','#cc6377','#e9aa52','#8f79ac'],rot=0)
ax.set(xlabel='Saved image-level split',ylabel='Images',title='Fixed split distribution by source class')
for i,value in enumerate(counts.sum(axis=1)):ax.text(i,value+25,str(value),ha='center')
ax.set_ylim(0,2600);fig.tight_layout();fig.savefig(FIG/'dataset_split_distribution.png',dpi=300);plt.close(fig)
add_figure('dataset_split_distribution.png','Source-stratified image split','The unchanged seed-42 manifest assigns 2,279 training, 488 validation and 489 test images, preserving all four source categories.','Stratification preserves source proportions but does not establish patient independence.','Dataset and split methodology')
fig,axes=plt.subplots(1,3,figsize=(13,4.6))
for ax,label,values,unit in zip(axes,['Total parameters','Recorded epoch time','Serialized checkpoint'],[[E['total_parameters'],C['total_parameters']],[E['epoch_train_validation_seconds'],C['epoch_train_validation_seconds']],[E['checkpoint']['bytes']/2**20,C['checkpoint']['bytes']/2**20]],['Parameters (log scale)','Train + validation seconds','MiB (log scale)']):
    bars=ax.bar(['EfficientNet-B0','Custom CNN'],values,color=['#367e8d','#e9aa52'])
    ax.set(title=label,ylabel=unit)
    ax.bar_label(bars,labels=[f'{v:,.2f}' if isinstance(v,float) else f'{v:,}' for v in values],padding=4,fontsize=8)
    if label!='Recorded epoch time':ax.set_yscale('log');ax.set_ylim(min(values)/2,max(values)*4)
    else:ax.set_ylim(0,max(values)*1.25)
fig.suptitle('Descriptive computational comparison — separate recorded CPU sessions',fontsize=12)
fig.text(.5,.01,'Time includes training and validation; checkpoint bytes include optimizer state. No inference-latency or controlled hardware benchmark.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.06,1,.91));fig.savefig(FIG/'computational_efficiency.png',dpi=300);plt.close(fig)
add_figure('computational_efficiency.png','Descriptive computational efficiency comparison','Total parameters, recorded train-plus-validation epoch seconds and checkpoint MiB compare the completed runs. Parameter and storage panels use logarithmic axes.','CNN is smaller and has lower recorded time, but CPU sessions and training regimes differ; this is not an inference speed benchmark.','Computational efficiency')

# Diagrams share one explicit graph definition for Mermaid and static exports.
diagrams=[
('01_end_to_end','Complete project architecture',[
 ['Original images\nBenign / Early / Pre / Pro'],['Fixed image manifest\n2279 train / 488 val / 489 test'],['EfficientNet-B0\nImageNet + two-class head','Custom CNN\nrandom initialization'],['Train on training split\nselect by validation loss'],['Held-out evaluation\nmetrics + per-image predictions'],['Comparative analysis\ncounts, metrics, curves'],['EfficientNet CLI prediction\noptional Grad-CAM artifacts']],[(0,0,1,0),(1,0,2,0),(1,0,2,1),(2,0,3,0),(2,1,3,0),(3,0,4,0),(4,0,5,0),(3,0,6,0)]),
('02_dataset','Dataset and preprocessing',[
 ['Original directory\nexclude Segmented'],['Verify readable images\npreserve source_class'],['Benign = 0\nEarly / Pre / Pro = ALL = 1'],['Existing seed-42 manifest\nsource-stratified image split'],['Training: RGB + resize 240\ncrop 224 / flip / rotate','Validation and test: RGB\nresize directly to 224'],['ToTensor + ImageNet normalization\nCHW float32 [3,224,224]'],['DataLoaders: batch 16\ntraining shuffle; workers 0']],[(0,0,1,0),(1,0,2,0),(2,0,3,0),(3,0,4,0),(3,0,4,1),(4,0,5,0),(4,1,5,0),(5,0,6,0)]),
('03_efficientnet','EfficientNet-B0 transfer learning',[
 ['Normalized RGB batch\n[B,3,224,224]'],['Torchvision EfficientNet-B0\nImageNet IMAGENET1K_V1'],['Frozen feature parameters\nMBConv / depthwise / SE'],['Final features.8 block\n[B,1280,7,7]'],['Adaptive average pooling\n[B,1280,1,1] -> flatten'],['Dropout 0.2 + Linear(1280,2)\n2,562 trainable parameters'],['Two logits [B,2]\nBenign / ALL']],[(i,0,i+1,0) for i in range(6)]),
('04_cnn','Custom CNN verified tensor dimensions',[
 ['Input\n[B,3,224,224]'],['Conv3x3 3->16 + ReLU\n[B,16,224,224]'],['MaxPool2\n[B,16,112,112]'],['Conv3x3 16->32 + ReLU\nthen pool: [B,32,56,56]'],['Conv3x3 32->64 + ReLU\nthen pool: [B,64,28,28]'],['AdaptiveAvgPool 1 + flatten\n[B,64]'],['Linear(64,2)\n[B,2] logits; 23,714 parameters']],[(i,0,i+1,0) for i in range(6)]),
('05_training','Training and validation workflow',[
 ['Seed Python / NumPy / Torch\n42; load unchanged manifest'],['Create model and AdamW\nLR 0.001; batch 16'],['Training batches\nforward -> cross-entropy'],['zero_grad -> backward\noptimizer.step'],['Validation pass after epoch\neval mode; no weight update'],['If validation loss improves\nsave selected checkpoint'],['Record history and time\nrepeat requested epochs'],['Test is not used for\ncheckpoint selection']],[(i,0,i+1,0) for i in range(7)]),
('06_evaluation','Held-out evaluation workflow',[
 ['Load selected checkpoint\nepoch 3 for both runs'],['Only test manifest rows\n489 images; fixed transforms'],['model.eval + inference_mode\nforward logits -> softmax'],['Record path, actual label\nprediction and both scores'],['Confusion matrix\n[[TN,FP],[FN,TP]]'],['Accuracy / precision / recall / F1\nspecificity / balanced accuracy'],['Persist separate model artifacts\nno checkpoint changes']],[(i,0,i+1,0) for i in range(6)]),
('07_gradcam','Native PyTorch Grad-CAM computation',[
 ['Eval model + normalized image\ninput requires_grad=True'],['Forward hook on features.8\nactivation [1,1280,7,7]'],['One forward -> two logits\nchoose predicted or explicit class'],['autograd.grad(class logit, A)\nno optimizer or parameter update'],['Spatial mean of gradients\nchannel weights alpha_k'],['ReLU(sum alpha_k * A_k)\nzero-safe normalization'],['Bilinear resize to original size\ninferno heatmap + RGB overlay'],['finally: remove hook\nreturn detached data']],[(i,0,i+1,0) for i in range(7)]),
('08_cli','Unified CLI inference and explainability',[
 ['main.py predict --image PATH\noptional --gradcam / --target-class'],['load_model: restore checkpoint\npretrained=False; eval mode'],['infer_image: PIL RGB +\nshared deterministic transform'],['Plain inference\noriginal four-field JSON','Grad-CAM enabled\none forward + class gradient'],['Predicted label / confidence\nboth class probabilities'],['Optional unique output directory\noriginal / heatmap / overlay'],['visualization.png + prediction.json\n--show uses Windows PNG viewer']],[(0,0,1,0),(1,0,2,0),(2,0,3,0),(2,0,3,1),(3,0,4,0),(3,1,4,0),(3,1,5,0),(5,0,6,0)]),
('09_comparison','Comparative model evaluation',[
 ['Same saved test manifest\nBenign 75 / ALL 414'],['EfficientNet saved predictions\n[[69,6],[1,413]]','CNN saved predictions\n[[27,48],[1,413]]'],['Check path and truth alignment\n489 one-to-one records'],['Compare actual metrics\nALL positive + Benign specificity'],['Paired correctness counts\n439 both correct / 6 both wrong'],['Record budget and provenance\npretraining / parameters / time'],['Descriptive comparison\nno causal or clinical superiority claim']],[(0,0,1,0),(0,0,1,1),(1,0,2,0),(1,1,2,0),(2,0,3,0),(3,0,4,0),(4,0,5,0),(5,0,6,0)])]
arch=['# Implemented architecture and methodology','These nine graphs describe the actual completed ML pipeline. Tensor dimensions were observed with forward hooks during the audit. The static vector/Matplotlib exports use the same graph definitions as the Mermaid sources. Native Mermaid rendering was not available locally.']
for number,(stem,title,levels,edges) in enumerate(diagrams,1):
    nodes={};lines=['flowchart TD']
    for i,level in enumerate(levels):
        for j,label in enumerate(level):
            node=f'N{i}_{j}';nodes[i,j]=node
            lines.append(f'    {node}["{label.replace(chr(10),"<br/>")}"]')
    for i,j,k,l in edges:lines.append(f'    {nodes[i,j]} --> {nodes[k,l]}')
    mermaid='\n'.join(lines)
    (OUT/'diagrams'/f'{stem}.mmd').write_text(mermaid+'\n',encoding='utf-8')
    arch.extend([f'## {number}. {title}',f'```mermaid\n{mermaid}\n```',f'Export: [PNG](figures/architecture_{stem}.png) · [SVG](figures/architecture_{stem}.svg)'])
    fig,ax=plt.subplots(figsize=(11,1.18*len(levels)+1.1));ax.set_xlim(-.02,1.04);ax.set_ylim(-.55,len(levels)-.3);ax.axis('off')
    coords={}
    for i,level in enumerate(levels):
        for j,label in enumerate(level):
            x=(j+.5)/len(level);y=len(levels)-1-i;coords[i,j]=(x,y)
            width=.88 if len(level)==1 else .42
            ax.add_patch(FancyBboxPatch((x-width/2,y-.27),width,.54,boxstyle='round,pad=0.02',linewidth=1,edgecolor='#367e8d',facecolor='#eef6f8'))
            ax.text(x,y,label,ha='center',va='center',fontsize=10,color='#17364a')
    for i,j,k,l in edges:
        x,y=coords[i,j];xx,yy=coords[k,l]
        # Long branches travel beside the central flow to keep labels legible.
        if k-i>1:
            right_x=x+(.46 if len(levels[i])==1 else .23)
            destination_x=xx+(.46 if len(levels[k])==1 else .23)
            ax.plot([right_x,1.01,1.01],[y,y,yy],color='#617785',linewidth=1)
            ax.annotate('',xy=(destination_x,yy),xytext=(1.01,yy),arrowprops={'arrowstyle':'->','color':'#617785'})
        else:ax.annotate('',xy=(xx,yy+.29),xytext=(x,y-.29),arrowprops={'arrowstyle':'->','color':'#617785'})
    fig.suptitle(title,fontsize=15,color='#17364a');fig.tight_layout(rect=(0,0,1,.96))
    for ext in ('png','svg'):
        filename=f'architecture_{stem}.{ext}';fig.savefig(FIG/filename,dpi=300,bbox_inches='tight')
        add_figure(filename,title,f'Implementation-derived workflow for {title.lower()}; boxes and arrows follow the repository functions and verified tensor shapes.','The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.','Architecture and methodology',None)
    plt.close(fig)
arch.append('The training workflow has early stopping patience 4 in code; neither three-epoch run reached it. EfficientNet BatchNorm running statistics were not separately fixed during head training. The comparison graph is descriptive; it does not imply inferential significance or patient independence.')
write('ARCHITECTURE.md','\n\n'.join(arch))
D['figures']=index
D['artifact_paths']={'original_efficientnet_metrics':'outputs/metrics/test_metrics.json','original_cnn_metrics':'outputs/custom_cnn/test_metrics.json','original_manifest':'data/splits/image_splits.csv','original_comparison':'outputs/comparison/model_comparison.json','package_figures':'figures/','package_sources':'source_data/','audit':'audit/'}
(OUT/'EXPERIMENT_DETAILS.json').write_text(json.dumps(D,indent=2,allow_nan=False),encoding='utf-8')
figure_index=['# Figure index','Existing experimental PNG files are copied byte-for-byte at their original resolution (typically 160 or 200 dpi); source pixels are not enlarged to simulate higher fidelity. Newly derived charts and methodology diagrams are exported at 300 dpi. SVG diagrams are vector files. Captions distinguish observed performance from clinical claims.']
for i,item in enumerate(index,1):
    figure_index.append(f"## {i}. `{item['filename']}`\n\n**Suggested title:** {item['title']}\n\n**Caption:** {item['caption']}\n\n**Demonstrates:** {item['demonstrates']}\n\n**Key observations:** {item['observations']}\n\n**Recommended section:** {item['section']}\n\n**Source:** `{item['source']}`")
write('FIGURE_INDEX.md','\n\n'.join(figure_index))

# Numerical evidence is programmatically formatted from the audited source.
results=f'''# Final measured experimental results

All model results below refer to held-out **images**, not patients. Directly measured values are checkpoint/history/prediction artifacts. Rates computed from confusion counts, parameter counts counted from loaded models, file sizes, class percentages and time sums are derived quantities. No new training was run for this audit.

## Dataset and unchanged split

{split_table}

Binary totals: Benign {D['dataset']['binary_counts']['Benign']} ({D['dataset']['binary_percentages']['Benign']:.6f}%); ALL {D['dataset']['binary_counts']['ALL']} ({D['dataset']['binary_percentages']['ALL']:.6f}%). The test has 75 Benign and 414 ALL; validation has 76/412 and training 353/1,926. Requested ratios are 70/15/15; integer rounding produces 2,279/488/489. Source-folder stratification uses seed 42. The manifest hash is `{D['split']['original_manifest_sha256']}`. No reliable patient IDs are present, so patient independence is not established.

## Hyperparameters and selection

Both runs used seed 42, batch size 16, LR 0.001, unweighted CrossEntropyLoss, AdamW, zero workers and 224x224 normalized RGB images. AdamW checkpoint groups verify weight decay 0.01, betas (0.9,0.999), epsilon 1e-8 and amsgrad=False. There is no scheduler, class weighting or validation-driven learning-rate change in these runs. Training augmentation is resize 240, random resized crop to 224 (scale 0.9–1.0, aspect ratio 0.75–1.3333), horizontal flip p=0.5, rotation ±10 degrees (nearest, zero fill). Validation/test have deterministic bilinear resize and ImageNet normalization.

EfficientNet uses ImageNet IMAGENET1K_V1 features with frozen feature parameters and a new 1,280-to-2 head. CNN uses random initialization and all parameters train. Both completed three epochs. Only minimum validation loss selects the checkpoint; epoch 3 is selected in each history. Patience 4 exists but did not trigger. The code default of ten epochs for a future EfficientNet invocation is not the saved completed budget.

## Consolidated test results and efficiency

{comparison}

Confusion matrices use actual rows / predicted columns in Benign, ALL order:

```text
EfficientNet-B0: [[69, 6], [1, 413]]
Custom CNN:     [[27,48], [1, 413]]
```

## Definitions and derived rates

For ALL as positive: accuracy=(TP+TN)/N; precision=TP/(TP+FP); recall=TP/(TP+FN); F1=2TP/(2TP+FP+FN); specificity=TN/(TN+FP); balanced accuracy=(recall+specificity)/2; FPR=FP/(TN+FP); FNR=FN/(TP+FN). The two models both have recall 413/414, while specificity is 69/75 versus 27/75. Thus identical recall masks 42 additional CNN false positives. FPR is 8% versus 64%; FNR is 1/414 = 0.241546% for both. Accuracy differs by 42/489 = 8.588957 percentage points, and balanced accuracy by 28 percentage points.

Equal false-negative **counts do not mean equal missed images**: EfficientNet misses `WBC-Malignant-Pre-153.jpg`; CNN misses `WBC-Malignant-Pre-414.jpg`. On the paired saved predictions, both are correct on 439 images, only EfficientNet is correct on 43, only CNN is correct on one, and both are wrong on six. These are derived descriptive statistics. No patient-independent p-value, confidence interval, repeated-seed variance or causal significance claim is supplied.

## Majority-class baseline

An always-ALL rule gives full-dataset accuracy 2,752/3,256 = {pct(D['majority_all_baseline']['full_dataset_accuracy'])}, and test accuracy 414/489 = {pct(D['majority_all_baseline']['test_accuracy'])}. Its test matrix is [[0,75],[0,414]], recall 100%, specificity 0%, balanced accuracy 50%, precision 414/489 and F1 828/903. This is an arithmetic comparator, not a trained third model. It illustrates why accuracy and ALL recall alone are inadequate.

## Selected actual EfficientNet prediction scores

{case_table}

Both class probabilities and all 489 per-model prediction rows are available in `source_data/` and `EXPERIMENT_DETAILS.json`. Confidence is the larger softmax score; it is not calibrated disease probability.
'''
for name,model in D['models'].items():
    rows=[(r['epoch'],f"{r['train_loss']:.9f}",pct(r['train_accuracy']),f"{r['val_loss']:.9f}",pct(r['val_accuracy']),f"{r['seconds']:.6f}") for r in model['history']]
    results+=f"\n## {name}: epoch-wise directly recorded history\n\n"+table(['Epoch','Train loss','Train accuracy','Validation loss','Validation accuracy','Seconds'],rows)+'\n'
results+=f'''
## Hardware and execution environment

Both recorded runs used CPU. CNN metadata records Windows 11 build 26200, processor `AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD`, Python 3.13.2, torch 2.14.0+cpu and six Torch threads. The saved EfficientNet notebook confirms CPU and Python 3.13.2; exact historical CPU identity, thread count and package versions were not logged. Current audit versions are explicitly separate: `{json.dumps(D['audit_environment']['packages'])}`.

Recorded training time sums include training plus validation passes, excluding a separately measured end-to-end benchmark. EfficientNet sums to {E['epoch_train_validation_seconds']:.9f} s; CNN sums to {C['epoch_train_validation_seconds']:.9f} s, with CNN fit wall time {C['fit_wall_seconds']:.9f} s including checkpoint saves. The raw epoch-time ratio is {E['epoch_train_validation_seconds']/C['epoch_train_validation_seconds']:.4f}, but different sessions/hardware recording and optimization regimes prevent a controlled speedup claim. Inference latency, FLOPs, peak RAM and energy were not measured.

Checkpoint sizes are actual bytes, including optimizer state and metadata, not pure weight footprints. EfficientNet has {E['total_parameters']/C['total_parameters']:.4f} times as many total parameters but fewer trainable parameters in this head-training regime. A smaller model and a shorter recorded time do not by themselves imply better clinical utility.

## Boundaries of the conclusion

The three-epoch CNN run is an initial baseline, not its maximum achievable performance. No optimal hyperparameter, architecture or training-budget search was performed. {limitations}
'''
write('FINAL_RESULTS.md',results)

summary=f'''# Project final academic summary

**Title:** Deep Learning-Based Detection of Acute Lymphoblastic Leukemia from Microscopic Blood Smear Images  
**Level:** Seventh-semester BTP mini-project  
**Final demonstration:** Unified command-line image prediction with optional Grad-CAM

## Abstract

This project studies binary classification of microscopic blood-smear images as Benign or acute lymphoblastic leukemia (ALL). It completes three linked phases: EfficientNet-B0 transfer learning, native PyTorch Grad-CAM integrated into prediction, and a custom CNN baseline with comparative evaluation. The unchanged source-stratified image-level manifest assigns 3,256 Original images to 2,279 training, 488 validation and 489 test images. Early, Pre and Pro source folders are merged into ALL while retaining their provenance. Both models use the same RGB 224x224 preprocessing and three-epoch, seed-42 experimental budget; validation loss alone selects checkpoints. EfficientNet obtains 98.5685% accuracy, 99.7585% ALL recall and 92% specificity. The custom CNN obtains 89.9796% accuracy with the same ALL recall but 36% specificity. The respective confusion matrices are [[69,6],[1,413]] and [[27,48],[1,413]]. Grad-CAM computes logit gradients through a frozen backbone and exports original/heatmap/overlay figures from the existing classifier without retraining. The findings are preliminary image-level results: patient identities are unavailable, classes are imbalanced, experiments are short and single-seed, and no external or clinical validation exists.

## 1. Problem statement

Given one dataset-like microscopic RGB image, predict which of two dataset labels has the larger model score, retain both scores, and expose a class-specific attribution map for inspection. This is image classification, not a patient decision rule. The research question is whether the selected EfficientNet transfer-learning configuration and a deliberately small from-scratch CNN produce different measured error patterns on an identical held-out image set. A second engineering objective is to connect explanation to the exact prediction being displayed, rather than loading another model or using a mismatched transform.

## 2. Introduction, motivation and ALL background

ALL is a rapidly progressing cancer involving immature lymphoid blood cells; it can affect blood and bone marrow. Medical diagnosis requires professional interpretation and clinical/laboratory evidence beyond this model's input. The NCI background reference [R2] establishes the disease context; this project makes no treatment recommendation or clinical claim. Microscopy offers visible morphology, but acquisition, staining, cell density and background can also affect a learned classifier. A reproducible experiment should therefore expose both performance and errors, and distinguish relative model attribution from medically validated explanation.

The final three phases are: **Phase 1 — EfficientNet-B0**, implementing data preparation, train/validation/test separation, transfer learning, checkpoint selection, evaluation and inference; **Phase 2 — Explainable AI using Grad-CAM**, implementing class-logit attribution and unified CLI visualization; **Phase 3 — Comparative Model Analysis**, implementing a small CNN and descriptive comparison on the same manifest. These are completed core ML capabilities.

## 3. Objectives

1. Retain original image provenance and fixed seed-42 source-stratified splits.
2. Train and evaluate EfficientNet-B0 with a two-class head using real checkpoints and measured results.
3. Compare a randomly initialized CNN using identical split and evaluation definitions.
4. Report ALL precision, recall and F1 alongside Benign specificity, balanced accuracy and complete confusion counts.
5. Explain the selected class logit with native PyTorch Grad-CAM while preserving model state and prediction semantics.
6. Produce an auditable CLI demonstration, reproducible artifacts and transparent limitations.

## 4. Deep learning and CNN fundamentals

A neural network composes parameterized operations to map tensors to scores. A convolution shares a learned local kernel across spatial positions, allowing the same pattern detector to respond at many image locations. Channels represent different learned responses. Stride and pooling reduce resolution, while padding controls border size. ReLU computes max(0,x) and supplies a nonlinear transformation; stacking linear convolutions without nonlinearities would severely restrict the represented function. Max pooling retains the largest activation in each local window. Adaptive average pooling summarizes each channel to a chosen spatial size independently of its input extent.

For a batch B, inputs are float tensors [B,3,224,224]. Each model outputs two raw logits [B,2], not probabilities. Training applies cross-entropy directly to logits and integer labels. Inference applies softmax to produce two normalized relative scores. Backpropagation uses the chain rule to compute derivatives, while an optimizer uses those derivatives to update permitted parameters. Model evaluation mode changes operations such as Dropout and BatchNorm; gradient tracking is a separate control, so eval mode can still support Grad-CAM derivatives.

## 5. Dataset, binary mapping and provenance

The repository reads `C:\\Users\\anand\\Downloads\\archive\\Original`; the separate Segmented subset is not used in these experiments. The observed counts and split are:

{split_table}

Benign=0; Early=Pre=Pro=ALL=1. ALL has 2,752 images ({D['dataset']['binary_percentages']['ALL']:.4f}%), compared with 504 Benign ({D['dataset']['binary_percentages']['Benign']:.4f}%). Early/Pre/Pro are retained source labels; the trained binary model does not predict subtypes or clinical disease stages. An input image may contain multiple cells; a file label is not a localized cell annotation.

Public candidate [R1] has the same name, class counts and Original/Segmented organization. Its DOI resolves to a Kaggle dataset version, and published data-availability statements corroborate authors and year. However, the local archive has no source manifest, download receipt, license record or archive-version checksum. Exact byte-level linkage of this local download to that version cannot be independently proven. The evidence therefore documents both the matching public citation and this provenance gap, without inventing patient counts or asserting identities for local images.

## 6. Splitting and preprocessing

`src.dataset.create_splits` originally used two source-class-stratified train_test_split operations with seed 42 and requested proportions 70/15/15. The completed manifest is reused, not regenerated. Sequential class filenames supply no validated patient ID. Distinct image paths across partitions do not establish distinct patients, and related images may inflate validation/test performance.

Pillow converts images to RGB. Deterministic validation/test and single-image inference resize directly to 224x224 with bilinear interpolation and antialiasing, convert pixels to float CHW tensors in [0,1], then normalize by ImageNet mean (0.485,0.456,0.406) and standard deviation (0.229,0.224,0.225). Training first resizes to 240x240, randomly crops to 224x224 with scale 0.9–1.0 and aspect ratio 0.75–1.3333, flips horizontally with probability 0.5 and rotates within ±10 degrees using nearest interpolation and zero fill. Transform randomness is applied on access; augmentation does not increase the number of unique source images. DataLoaders use batch 16, training-only shuffling and zero workers for Windows stability.

## 7. EfficientNet-B0 architecture and transfer learning

Torchvision supplies the architecture with ImageNet IMAGENET1K_V1 weights; the project does not implement EfficientNet's architecture search. The original EfficientNet work balances depth, width and resolution through compound scaling [R3]. Its B0 implementation uses MBConv blocks, depthwise convolution and squeeze-and-excitation to build visual representations. The observed final features are [B,1280,7,7]; adaptive global average pooling produces [B,1280], and Dropout(0.2) precedes the replacement Linear(1280,2) layer.

Feature **parameters** have requires_grad=False and the optimizer filters on requires_grad. Only 2,562 head parameters train out of 4,010,110 total. The full model still enters train mode, so BatchNorm running statistics are not separately frozen and could update. This distinction prevents the inaccurate statement that all internal backbone state was immutable. No later-block fine-tuning experiment was run. Transfer learning imports external visual knowledge; it is a practical initialization strategy, not proof that ImageNet features encode clinically relevant morphology [R6].

## 8. Custom CNN implementation

The from-scratch baseline has three Conv2d(3x3,padding=1,stride=1,bias=True) blocks with 16,32,64 channels, each followed by ReLU and MaxPool2d(2). Spatial dimensions are 224→112→56→28 after successive pools. AdaptiveAvgPool2d(1), flattening and Linear(64,2) produce logits. There is no pretrained initialization, BatchNorm or Dropout in this baseline. All 23,714 parameters are trainable. Runtime hooks verified its tensor dimensions; the detailed diagram is `figures/architecture_04_cnn.png`.

## 9. Loss, optimization and training methodology

For an image with logits z and true label y, cross-entropy is `-z_y + log(sum_j exp(z_j))`; batch loss averages image losses. This is unweighted despite class imbalance. AdamW uses LR 0.001, betas (0.9,0.999), epsilon 1e-8 and decoupled weight decay 0.01, verified in checkpoint optimizer groups [R7]. Each training batch clears previous gradients, computes logits and loss, backpropagates, then applies an optimizer step. Validation runs after the epoch in eval mode without updates. The test loader is not used by fit.

Both saved runs completed three epochs with seed 42 and batch 16. Epoch 3 has the lowest recorded validation loss: 0.082006 for EfficientNet and 0.288134 for CNN. Patience 4 is implemented but did not stop these three-epoch runs. Best validation loss, not test performance or maximum validation accuracy, is the actual selection rule. Histories and durations are in `FINAL_RESULTS.md` and machine-readable JSON. Short training budgets are not optimized or convergence-proven budgets, especially for random initialization.

## 10. Evaluation and descriptive statistical comparison

Evaluation loads selected weights, uses only the 489 test rows with deterministic transforms, disables training behavior and computes class scores. The positive class is ALL. Metrics are derived from TN,FP,FN,TP with actual rows / predicted columns ordered Benign, ALL. The audit checked exact path and ground-truth alignment and recomputed saved metrics from both per-image prediction files.

{comparison}

EfficientNet correctly classifies 482/489 images, compared with 440/489 for CNN. Both detect 413/414 ALL images; their one missed ALL image is different (`Pre-153` versus `Pre-414`). Of 75 Benign images, EfficientNet recognizes 69 and CNN recognizes 27. Consequently identical ALL recall conceals a 56-percentage-point specificity gap and 42 additional CNN false positives. Paired records show 439 both-correct, 43 EfficientNet-only-correct, one CNN-only-correct and six both-wrong images. This is a descriptive single-test-set statistical analysis; no patient-independent significance test, causal effect or repeated-seed uncertainty estimate is claimed.

## 11. Class imbalance and majority baseline

An always-ALL rule attains 84.6564% test accuracy because 414 of 489 test images are ALL, but it recognizes no Benign images and has 50% balanced accuracy. The CNN's 89.9796% accuracy exceeds this arithmetic baseline, yet its 36% specificity remains poor in this run. EfficientNet's stronger accuracy is accompanied by substantially better Benign recognition. The complete matrix is necessary to distinguish a useful error balance from majority-class behavior; high recall alone can be achieved by predicting ALL for every input.

## 12. False-positive and false-negative analysis

{case_table}

These are observed EfficientNet scores, not selected idealized outcomes. The false positive is dataset-labeled Benign but predicted ALL; the false negative is dataset-labeled ALL but predicted Benign. Different screening errors have different practical meanings, but this project has no clinical utility or cost study. Scores around 58% for the selected errors do not make the errors negligible, and other errors may have higher confidence. No claim is made that expert review confirmed the underlying dataset labels or established a biological cause of each mistake.

## 13. Grad-CAM foundations and actual implementation

For activation channel A_k and selected raw logit y_c, Grad-CAM computes `alpha_k^c = mean_ij(d y_c / d A_kij)` and `L^c = ReLU(sum_k alpha_k^c A_k)`. It is a class-attribution procedure [R4]. The target `features.8` is the post-activation output of EfficientNet's final Conv2dNormActivation block: Conv2d(320,1280,1), BatchNorm2d and in-place SiLU. Capturing the entire block avoids an earlier tensor that is subsequently modified by the in-place activation. Its 7x7 grid offers late semantic features with remaining spatial structure.

The model remains in eval mode. Input gradients are enabled on a detached clone, allowing derivatives through frozen feature parameters without changing their requires_grad flags. A temporary forward hook records activations, and the same single forward supplies both prediction and attribution logits. `autograd.grad` differentiates the selected logit with respect to those maps without accumulating parameter gradients. There is no loss optimization or optimizer step. A finally clause removes hooks even on errors. Numerical checks reject non-finite logits, features, gradients and maps; zero/constant maps safely become zero. The positive map is min-shifted and max-normalized, bilinearly resized to original dimensions and clamped to [0,1]. Inferno colors and a 40% heatmap/60% original blend form the RGB overlay. Different images have independently normalized maps, so colors are not cross-image effect sizes.

## 14. Actual attribution examples and interpretation

`figures/gradcam_four_cases.png` shows the four cases above with the explanation targeting the **predicted** class. Thus the false negative explains Benign, not ALL. `--target-class` can inspect the alternative logit while leaving prediction and both probabilities unchanged. The correct ALL example includes relatively bright peripheral/background attribution; this warns against equating confidence with medically meaningful focus. In the false-positive example, bright response appears near a peripheral image region. In the false-negative example, bright attribution does not form an accurate cell boundary. These are visual observations, not causal diagnoses of model errors.

The 7x7 attribution grid is coarse; interpolation smooths the display without adding localization evidence. No expert localization labels, overlap scores, segmentation masks or validated malignant-cell localization result exists. High-quality rendering does not turn attribution into a biological explanation.

## 15. Unified single-image CLI pipeline

`python main.py predict --image PATH` retains its original four JSON fields: predicted class, integer label, confidence and both probabilities. Adding `--gradcam` loads the same checkpoint, opens/preprocesses the image once and uses one forward for prediction and attribution. `--target-class Benign` or `ALL` selects an explicit explanatory class. A fresh collision-resistant directory stores original.png, heatmap.png, overlay.png, visualization.png and prediction.json. Optional `--show` opens the saved figure using the Windows image viewer independently of Matplotlib Agg. Core `infer_image` also accepts PIL images, but the final user-facing academic demonstration is the CLI.

## 16. Computational efficiency

The custom CNN has 23,714 total parameters versus 4,010,110 in EfficientNet. Recorded train-plus-validation epoch time is 91.828176 s versus 201.349905 s. CNN fit wall time is separately recorded as 91.840501 s. Checkpoints occupy 296,371 versus 16,361,415 bytes and include optimizer state, so they are not model-only storage measurements. These statistics favor CNN's compactness and lower recorded time, while EfficientNet's transfer-learning head updates fewer parameters. Historical EfficientNet hardware details were not logged, and times are from separate sessions; no controlled inference-latency, FLOPs, memory or energy benchmark was executed.

## 17. Achievements and audit evidence

The completed work provides fixed data lineage, both strict-loading checkpoints, measured histories and per-image predictions, reproducible metric definitions, a compact baseline, native logit-gradient explanations and a unified CLI. Core unit tests cover checkpoint selection, shape/gradient flow, numerical edge cases, repeated attribution, hook cleanup, prediction invariance and model-state preservation. An independent linear-head activation-map calculation verifies Grad-CAM at the chosen global-pooling/linear layer. The audit inspects saved notebook outputs without executing preparation or training cells. The evidence package contains all report figures with captions and structured values; original experimental files remain intact.

## 18. Limitations

{limitations}

Additional unknowns are exact dataset archive version/license and detailed historical EfficientNet hardware/software configuration. Sequential filenames cannot reconstruct patient membership. Neither three epochs nor one seed establishes optimal or robust model performance. A source-folder-stratified image split is reproducible but cannot compensate for missing patient groups.

## 19. Future research

Obtain authoritative patient IDs and create group-separated development/external evaluation sets. Evaluate multiple seeds and validation-selected budgets without tuning on the current test set. Study calibration, uncertainty, subgroup/source performance and decision thresholds using proper held-out validation. Compare architecture and initialization under controlled compute if the aim is causal attribution to pretraining. Audit stain/background shortcuts and assess explanations with expert annotations and appropriate controls. A separate segmented-image study must avoid leakage between paired original/segmented images. These are proposed studies, not completed experiments or claimed improvements.

## 20. Conclusion

The completed three-phase project demonstrates a reproducible academic image-classification and explanation pipeline. On the fixed held-out image set, EfficientNet-B0 has better overall and Benign-specific performance than the initial custom CNN, although their ALL recall is identical. Grad-CAM is integrated without retraining or altering classification results and supports explicit class inspection. The defensible conclusion concerns these measured image-level experiments; stronger patient-generalization, localization and clinical claims require new evidence.

## Evidence navigation

Use `FINAL_RESULTS.md` for exact statistics, `ARCHITECTURE.md` for nine diagrams, `FIGURE_INDEX.md` for captions, `EXPERIMENT_DETAILS.json` for full-precision values, `VIVA_GUIDE.md` for oral preparation and `REFERENCES.md` for verified bibliography and provenance caveats. Bibliographic identifiers [R1]–[R9] refer to that reference list. See `COMPLETION_CHECKLIST.md` for final verification and unresolved information.
'''
write('PROJECT_FINAL_SUMMARY.md',summary)
print('Built figures, architecture, summary and results; figures:',len(index))
