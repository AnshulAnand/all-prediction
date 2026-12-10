"""Build a new academic evidence package from measured artifacts only."""
from pathlib import Path
import argparse
import json
import re
import shutil
import sys
import platform

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import src  # Configure local cache/Agg before importing Matplotlib.
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from src import config
from src.baseline import sha256
from src.experiment_artifacts import SELECTION_PATH,AUDIT_ROOT,write_json
from src.inference_core import read_selection
from src.tasks import BINARY,SUBTYPE,FINAL,PREPROCESSING


LIMITATIONS=[
 'Splitting is image-level, not patient-level; patient overlap and optimistic performance cannot be ruled out.',
 'The same test set was reused from the mini-project; it is not a new independent dataset.',
 'Class imbalance requires class-specific and balanced metrics alongside accuracy.',
 'The experiments use one seed and short bounded budgets; neither architecture is shown to achieve its maximum performance.',
 'Architecture, pretraining and training budgets differ; comparisons are descriptive, not causal or patient-independent significance claims.',
 'Hard gating propagates Stage 1 errors and prevents subtype analysis of missed ALL images.',
 'Softmax and product scores are uncalibrated model outputs, not clinical certainty.',
 'Grad-CAM is model attribution, not validated malignant-cell localization or proof of medically meaningful features.',
 'No external dataset, patient-separated or clinical validation has been performed.',
 'Exact local archive version, license and patient membership are unverified; publisher abstract reports 3562 images versus 3256 local Original images.',
 'Historical binary EfficientNet CPU identity and detailed software versions were not recorded.',
 'This remains an academic microscopic-image screening prototype, not a clinical diagnostic system.'
]


def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)


def percent(value):return f'{100*value:.4f}%'


def build(subtype_dir,hierarchy_dir):
    out=ROOT/'report_assets_v2'
    out.mkdir(exist_ok=False);(out/'figures').mkdir();(out/'diagrams').mkdir();(out/'source_data').mkdir();(out/'audit').mkdir()
    def write(name,text):(out/name).write_text(text.strip()+'\n',encoding='utf-8')
    def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
    subtype_dir,hierarchy_dir=Path(subtype_dir).resolve(),Path(hierarchy_dir).resolve()
    selection=read_selection(SELECTION_PATH);family=SELECTION_PATH.parent
    protocol=read(family/'protocol.json');sub=read(subtype_dir/'metrics.json');hier=read(hierarchy_dir/'metrics.json')
    old=read(ROOT/'report_assets/EXPERIMENT_DETAILS.json');manifest=pd.read_csv(config.SPLIT_PATH)
    histories=[read(p) for p in [family/name/'training_history.json' for name in ['head_initial','head_continuation','fine_tune']] if p.is_file()]
    reports=sorted((hierarchy_dir/'report_examples').glob('*/report_examples.json'))
    report=read(reports[-1]) if reports else {'cases':[],'unavailable':[]}
    registry=[]
    def figure(filename,title,caption,observation,section,source=None):
        if source:shutil.copyfile(source,out/'figures'/filename)
        registry.append({'filename':filename,'title':title,'caption':caption,'demonstrates':caption,
                         'observations':observation,'section':section,'source':str(source) if source else 'Derived from saved numerical artifacts'})
    # Preserve original experimental pixels, identifying all legacy diagrams as v1.
    for item in old['figures']:
        filename=item['filename']
        figure(filename,('Historical v1: ' if filename.startswith('architecture_') else '')+item['title'],
               'Historical binary mini-project evidence. '+item['caption'],item['observations'],
               'Original binary experiments',ROOT/'report_assets/figures'/filename)
    for task,base,metrics in [('subtype',subtype_dir,sub),('hierarchical',hierarchy_dir,hier)]:
        for stem,title in [('confusion_matrix','Held-out confusion matrix'),('per_class_metrics','Per-class precision, recall and F1'),('sample_predictions','Actual representative predictions')]:
            figure(f'{task}_{stem}.png',f'{task.title()}: {title}',
                f"Rows are ground truth and columns predictions where applicable; ordered classes: {', '.join(metrics['class_names'])}. Evaluation uses {metrics['test_images']} images.",
                f"Accuracy {percent(metrics['accuracy'])}; balanced accuracy {percent(metrics['balanced_accuracy'])}; macro F1 {percent(metrics['macro']['f1-score'])}. Images are selected from actual prediction records, including available errors.",
                'Subtype evaluation' if task=='subtype' else 'Hierarchical evaluation',base/'plots'/f'{stem}.png')
    figure('hierarchical_error_propagation.png','Stage-wise hierarchical outcomes',
        'Mutually exclusive outcomes separate Stage 1 routing errors, subtype errors after correct routing and correct final decisions.',
        str(hier['error_propagation'])+'; Stage 2 invocation count '+str(hier['stage2_invocations']),
        'Error propagation',hierarchy_dir/'plots/error_propagation.png')
    for history in histories:
        for metric in ['accuracy','loss']:
            figure(f"subtype_{history['phase']}_{metric}.png",f"Subtype {history['phase']} {metric}",
                f"Saved train/validation {metric} over {history['completed_epochs']} epochs in this phase. Selection uses validation loss.",
                f"Minimum phase validation loss: {min(r['val_loss'] for r in history['history']):.8f}. This phase is part of a bounded single-seed protocol.",
                'Training methodology',family/history['phase']/'plots'/f'training_{metric}.png')
    for case in report['cases']:
        name=f"hierarchical_gradcam_{case['case']}.png"
        b=case['binary'];s=case['subtype']
        observation=f"Binary {b['predicted_class']} score {percent(b['confidence'])}. "
        observation+=(f"Conditional subtype {s['predicted_class']} score {percent(s['conditional_confidence'])}." if s['executed'] else 'Subtype inference and attribution are skipped by the gate.')
        figure(name,f"Measured attribution: {case['case']}",
            f"Ground truth {case['actual_class']}; final predicted category {case['final']['predicted_class']}. Binary and subtype maps use separate model-logit gradients and independent normalization.",
            observation+' The maps do not establish localization or medically meaningful reasoning.',
            'Explainability and error analysis',Path(case['files']['visualization']))
        case['package_figure']='figures/'+name
    if report['cases']:
        figure('hierarchical_gradcam_report_cases.png','Actual hierarchical attribution examples',
            'Measured correct categories and available routing/subtype errors; unavailable categories are listed in the experiment JSON.',
            f"{len(report['cases'])} selected cases; no assumed or synthetic error examples.",'Explainability',Path(report['report_figure']))

    # Dataset charts and a phase-aware combined training figure.
    for filename,counts,title in [
        ('subtype_class_distribution.png',manifest.loc[manifest.label==1].source_class.value_counts().reindex(SUBTYPE.class_names),'Ground-truth ALL subtype distribution'),
        ('binary_class_distribution.png',manifest.label.map(dict(enumerate(BINARY.class_names))).value_counts().reindex(BINARY.class_names),'Original binary distribution')]:
        fig=Figure(figsize=(8,5));ax=fig.subplots();bars=ax.bar(counts.index,counts.values,color=['#317e91','#ca727b','#ad91c9'][:len(counts)])
        ax.bar_label(bars);ax.set(title=title,ylabel='Images');fig.tight_layout();fig.savefig(out/'figures'/filename,dpi=300);fig.clear()
        figure(filename,title,'Counts derived directly from the preserved manifest.',str(counts.to_dict()),'Dataset')
    counts=pd.crosstab(manifest.loc[manifest.label==1].split,manifest.loc[manifest.label==1].source_class).reindex(['train','val','test'])[list(SUBTYPE.class_names)]
    fig=Figure(figsize=(8,5));ax=fig.subplots();counts.plot.bar(stacked=True,ax=ax,rot=0)
    ax.set(title='Subtype allocation inherited from the original split',ylabel='Images');fig.tight_layout();fig.savefig(out/'figures/subtype_split_distribution.png',dpi=300);fig.clear()
    figure('subtype_split_distribution.png','Unchanged subtype split allocation','Ground-truth ALL rows are filtered without repartitioning.',
        'Training 1926, validation 412, test 414. Patient independence remains unverified.','Dataset')
    fig=Figure(figsize=(12,5));axes=fig.subplots(1,2);offset=0
    for history in histories:
        rows=history['history'];xs=np.arange(offset+1,offset+len(rows)+1)
        for ax,metric in zip(axes,['loss','accuracy']):
            for split,style in [('train','--'),('val','-')]:ax.plot(xs,[r[f'{split}_{metric}'] for r in rows],style,marker='o',label=f"{history['phase']} {split}")
            ax.set(xlabel='Cumulative executed epoch',ylabel=metric,title=f'Subtype {metric} by phase');ax.legend(fontsize=6);ax.grid(alpha=.2)
        offset+=len(rows)
    fig.tight_layout();fig.savefig(out/'figures/subtype_training_curves.png',dpi=300);fig.clear()
    figure('subtype_training_curves.png','Phase-aware subtype learning curves','Head continuation preserves training state; fine-tuning starts from the best head with a new low-rate optimizer.',
        f"Executed {offset} total epochs; selected {selection['selected']['phase']} epoch {selection['selected']['epoch']} by validation loss.",'Training')
    resources=[('Binary EfficientNet',old['models']['EfficientNet-B0']['total_parameters'],old['models']['EfficientNet-B0']['checkpoint']['bytes']),
               ('Binary CNN',old['models']['Custom CNN']['total_parameters'],old['models']['Custom CNN']['checkpoint']['bytes']),
               ('Subtype EfficientNet',sub['total_parameters'],selection['selected']['checkpoint_size_bytes'])]
    fig=Figure(figsize=(12,5));axes=fig.subplots(1,2)
    for ax,index,label in zip(axes,[1,2],['Parameters','Checkpoint bytes']):
        bars=ax.bar([r[0] for r in resources],[r[index] for r in resources]);ax.bar_label(bars,fmt='%d',fontsize=8);ax.set(title=label);ax.tick_params(axis='x',labelsize=8)
    fig.tight_layout();fig.savefig(out/'figures/hierarchical_computational_resources.png',dpi=300);fig.clear()
    figure('hierarchical_computational_resources.png','Model parameter and checkpoint-size comparison','Counts and saved file sizes; checkpoint files include optimizer state and metadata.',
        'Hierarchy retains two independent EfficientNet models; Stage 2 executes for 419 of 489 observed test images. File size is not inference latency.','Computational efficiency')

    diagrams={
      '10_hierarchical_system':('Complete hierarchical system', ['Original images','Immutable image-level manifest','Binary stage preserved / subtype ALL-only training','Validation-selected subtype model','Hard-gated CLI inference','Saved subtype and hierarchical evaluation','Academic evidence v2']),
      '11_hierarchical_inference':('Hard-gated inference',['RGB image; preprocess once','Binary EfficientNet: Benign / ALL','Benign: stop; ALL: subtype EfficientNet','Conditional Early / Pre / Pro argmax','Final dataset category; separate model scores']),
      '12_subtype_architecture':('Subtype EfficientNet-B0',['N x 3 x 224 x 224','ImageNet EfficientNet-B0 features','N x 1280 x 7 x 7 at features.8','Adaptive average pool -> N x 1280','Dropout 0.2 -> Linear(1280,3)','Early / Pre / Pro logits']),
      '13_subtype_training':('Validation-only bounded training',['1926 train / 412 validation; no test iteration','Initial 3 head epochs','Continue to max 10 head epochs; patience 3','Fine-tune features.7/.8; max 5 epochs; LR 1e-5','Lowest validation loss across phase checkpoints','Freeze selection hash before test']),
      '14_subtype_evaluation':('Known-ALL evaluation',['414 ground-truth ALL test images','Selected subtype checkpoint','Ordered Early / Pre / Pro scores','3 x 3 matrix and per-class / macro / weighted metrics']),
      '15_hierarchical_evaluation':('End-to-end evaluation',['489 existing test images','Preserved binary model','Stage 2 on predicted ALL tensors only','Benign / Early / Pre / Pro final labels','4 x 4 matrix and routing error attribution']),
      '16_paired_gradcam':('Paired model attribution',['One preprocessed image','Stage-specific forward activation at features.8','Selected class-logit gradient; input requires_grad','Spatially averaged channel weights','ReLU / zero-safe normalization / resize','Separate binary and conditional subtype overlays; finally remove hooks']),
      '17_error_propagation':('Stage-wise error accounting',['Benign truth / ALL truth','Stage 1 FP or FN -> irreversible gate error','Correct ALL route -> subtype correct or incorrect','Correct final = correct Benign + correct routed subtype','Mutually exclusive counts sum to 489']),
      '18_dataset_projection':('Subtype labels without resplitting',['Read original path / source_class / label / split','Validate binary mapping and exact membership','Filter label == ALL; copy DataFrame','Early=0 / Pre=1 / Pro=2','Reuse existing transforms, Dataset and DataLoaders'])}
    for stem,(title,nodes) in diagrams.items():
        mermaid='flowchart TD\n'+'\n'.join(f'  n{i}["{label}"]' for i,label in enumerate(nodes))+'\n'+'\n'.join(f'  n{i} --> n{i+1}' for i in range(len(nodes)-1))
        # The inference branch is explicit in Mermaid; other diagrams are workflow summaries.
        if stem=='11_hierarchical_inference':
            mermaid='flowchart TD\n  A["RGB; preprocess once"] --> B["Binary EfficientNet"]\n  B --> C{"Benign or ALL?"}\n  C -->|Benign| D["Final Benign; skip subtype"]\n  C -->|ALL| E["Subtype EfficientNet"]\n  E --> F["Early / Pre / Pro argmax"]\n  B --> G["Binary Grad-CAM"]\n  E --> H["Subtype Grad-CAM"]'
        (out/'diagrams'/f'{stem}.mmd').write_text(mermaid+'\n',encoding='utf-8')
        fig=Figure(figsize=(11,max(6,len(nodes)*1.15)));ax=fig.subplots();ax.axis('off')
        if stem=='11_hierarchical_inference':
            positions=[(.5,.92),(.5,.76),(.5,.59),(.21,.36),(.77,.36),(.77,.13)]
            labels=['RGB; preprocess once','Preserved binary EfficientNet','Binary argmax','Benign: stop','ALL: subtype EfficientNet','Early / Pre / Pro argmax']
            edges=[(0,1),(1,2),(2,3),(2,4),(4,5)]
        else:
            positions=[(.5,.94-i*.86/max(1,len(nodes)-1)) for i in range(len(nodes))];labels=nodes;edges=[(i,i+1) for i in range(len(nodes)-1)]
        for (x,y),label in zip(positions,labels):ax.text(x,y,label,ha='center',va='center',fontsize=10,wrap=True,bbox=dict(boxstyle='round,pad=.6',facecolor='#e7f1f4',edgecolor='#267487'),transform=ax.transAxes)
        for a,b in edges:
            x1,y1=positions[a];x2,y2=positions[b];ax.annotate('',xy=(x2,y2+.035),xytext=(x1,y1-.035),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',color='#267487'))
        ax.set_title(title,pad=20);fig.tight_layout()
        for extension in ['png','svg']:
            filename=f'architecture_{stem}.{extension}';fig.savefig(out/'figures'/filename,dpi=300)
            figure(filename,title,'Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.',
                'No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.','Architecture')
        fig.clear()

    for name,base in [('subtype',subtype_dir),('hierarchical',hierarchy_dir)]:
        for source in base.glob('*'):
            if source.is_file() and source.suffix in {'.csv','.json','.txt'}:
                shutil.copyfile(source,out/'source_data'/f'{name}_{source.name}')
    for source in (ROOT/'report_assets/source_data').iterdir():shutil.copyfile(source,out/'source_data'/f'historical_{source.name}')
    for history in histories:write_json(out/'source_data'/f"subtype_{history['phase']}_history.json",history)
    write_json(out/'source_data/protocol.json',protocol);write_json(out/'source_data/selection.json',selection)
    for name in ['verification.json','core_tests.txt','preservation_after.json','cli_smoke.json','commands.json']:
        source=AUDIT_ROOT/name
        if source.is_file():shutil.copyfile(source,out/'audit'/name)
    details={'schema_version':2,'project':{'title':'Deep Learning-Based Detection of Acute Lymphoblastic Leukemia from Microscopic Blood Smear Images','scope':'Original three-phase binary mini-project plus hierarchical dataset subtype extension','student_name':None,'institution':None},
        'dataset':{'subset':'Original','root':str(config.DATASET_ROOT),'total_images':len(manifest),
            'source_counts':{name:int((manifest.source_class==name).sum()) for name in FINAL.class_names},
            'binary_counts':{'Benign':504,'ALL':2752},
            'binary_percentages':{'Benign':100*504/3256,'ALL':100*2752/3256},
            'binary_mapping':config.FOLDER_LABELS,'subtype_mapping':SUBTYPE.mapping,'final_mapping':FINAL.mapping,
            'patient_ids':None,'local_archive_version':None,'license_verified':None},
        'split':{'seed':42,'nominal_ratios':{'train':.7,'val':.15,'test':.15},'method':'source-stratified image-level; reused without regeneration','sha256':sha256(config.SPLIT_PATH),
            'by_source':pd.crosstab(manifest.source_class,manifest.split).to_dict(),
            'subtype_counts':{'train':1926,'val':412,'test':414}},
        'preprocessing':PREPROCESSING,'augmentation':old['augmentation'],
        'historical_binary_experiments':old['models'],'historical_majority_baseline':old['majority_all_baseline'],
        'subtype_architecture':{'model':'EfficientNet-B0','pretraining':'ImageNet IMAGENET1K_V1','head':'Dropout(0.2), Linear(1280,3)','activation_shape':[1,1280,7,7]},
        'protocol':protocol,'histories':histories,'selection':selection,'subtype_metrics':sub,'hierarchical_metrics':hier,
        'majority_baselines_derived':{'subtype_test_early':148/414,'hierarchy_test_early':148/489},
        'recorded_training_seconds':sum(h['training_seconds'] for h in histories),
        'combined_hierarchy_parameters_derived':old['models']['EfficientNet-B0']['total_parameters']+sub['total_parameters'],
        'reproducibility':read(AUDIT_ROOT/'commands.json'),
        'gradcam':{'target_layer':'features.8','score':'raw model-specific class logit','input_requires_grad':True,'model_mode':'eval','hook_cleanup':'finally','colormap':'inferno','overlay_alpha':.4,'examples':report['cases'],'unavailable':report['unavailable']},
        'environment':histories[0]['environment'],'historical_environment':old.get('audit_environment'),
        'artifact_paths':{'selection':str(SELECTION_PATH),'subtype_evaluation':str(subtype_dir),'hierarchy_evaluation':str(hierarchy_dir),'original_package':'report_assets.zip'},
        'limitations':LIMITATIONS,'figures':registry,'diagram_renderer':'Matplotlib exports with companion Mermaid sources',
        'optional_experiments':{'subtype_custom_cnn':'not executed','direct_four_class_efficientnet':'not executed'},
        'references':{'dataset':'https://www.kaggle.com/datasets/mehradaria/leukemia','associated_publication':'https://doi.org/10.1002/int.22753','publisher_abstract_image_count':3562,'local_original_count':3256,'discrepancy_resolution':None}}
    write_json(out/'EXPERIMENT_DETAILS.json',details)
    split_table=table(['Source','Binary','Subtype','Train','Validation','Test','Total'],[
        [name,config.FOLDER_LABELS[name],SUBTYPE.mapping.get(name,'N/A'),*[int(((manifest.source_class==name)&(manifest.split==s)).sum()) for s in ['train','val','test']],int((manifest.source_class==name).sum())] for name in FINAL.class_names])
    task_table=table(['Task','Test denominator','Accuracy','Balanced accuracy','Macro F1'],[
        ['Binary EfficientNet','489',percent(old['models']['EfficientNet-B0']['metrics']['accuracy']),percent(old['models']['EfficientNet-B0']['metrics']['balanced_accuracy']),'See historical binary positive-class definitions'],
        ['Standalone subtype','414 ground-truth ALL',percent(sub['accuracy']),percent(sub['balanced_accuracy']),percent(sub['macro']['f1-score'])],
        ['Complete hierarchy','489',percent(hier['accuracy']),percent(hier['balanced_accuracy']),percent(hier['macro']['f1-score'])]])
    class_tables='\n\n'.join('### '+title+'\n\n'+table(['Class','Precision','Recall','F1','Support'],[[name,percent(v['precision']),percent(v['recall']),percent(v['f1-score']),v['support']] for name,v in metrics['per_class'].items()]) for title,metrics in [('Subtype',sub),('Hierarchy',hier)])
    history_tables='\n\n'.join('### '+h['phase']+'\n\n'+table(['Epoch','Train loss','Validation loss','Train accuracy','Validation accuracy','Seconds'],[[r['epoch'],f"{r['train_loss']:.8f}",f"{r['val_loss']:.8f}",percent(r['train_accuracy']),percent(r['val_accuracy']),f"{r['seconds']:.4f}"] for r in h['history']]) for h in histories)
    case_table=table(['Case','Image','Truth','Final','Binary confidence','Conditional subtype confidence'],[[c['case'],Path(c['path']).name,c['actual_class'],c['final']['predicted_class'],percent(c['binary']['confidence']),percent(c['subtype']['conditional_confidence']) if c['subtype']['executed'] else 'Skipped'] for c in report['cases']])
    formula='''For class i, TP_i=C_ii, FN_i=sum_j(C_ij)-TP_i, FP_i=sum_j(C_ji)-TP_i. Precision=TP/(TP+FP), recall=TP/(TP+FN), and F1=2TP/(2TP+FP+FN). Macro averages weight classes equally; weighted averages weight by ground-truth support. Balanced accuracy is mean class recall. Undefined precision/F1 uses zero_division=0. Matrices use actual rows and predicted columns in the declared class order. These multiclass values are not binary ALL-positive specificity.'''
    write('FINAL_RESULTS.md',f'''# Measured results: original binary work and hierarchical extension

## Dataset and immutable allocation

{split_table}

Binary counts: 504 Benign ({504/3256:.4%}), 2752 ALL ({2752/3256:.4%}). Overall splits: 2279 / 488 / 489. ALL-only splits: 1926 / 412 / 414. Manifest SHA-256: `{details['split']['sha256']}`.

## Separate evaluation tasks

{task_table}

These denominators and prediction tasks differ. The subtype classifier sees all 414 ground-truth ALL images, including the one Stage 1 misses. End-to-end inference invokes Stage 2 on 419 images: 413 true ALL and six Benign false positives.

{class_tables}

## Matrices, averaging and error propagation

Subtype order Early/Pre/Pro: `{sub['confusion_matrix']}`.

Hierarchy order Benign/Early/Pre/Pro: `{hier['confusion_matrix']}`.

{formula}

Subtype macro precision/recall/F1: {sub['macro']}. Weighted: {sub['weighted']}.

Hierarchy macro precision/recall/F1: {hier['macro']}. Weighted: {hier['weighted']}.

Mutually exclusive outcome counts: {hier['error_propagation']}. Their sum is 489. The preserved binary gate contributes six false positives and one false negative; subtype classification cannot repair them. With c correct subtypes among 413 correctly routed ALL images, end-to-end accuracy=(69+c)/489. Its derived ceiling on these records is 482/489 (98.5685%).

## Hyperparameters and checkpoint selection

Seed 42; batch 16; workers 0; unweighted cross entropy; AdamW weight decay 0.01; ImageNet initialization. Head LR 0.001; up to ten total head epochs including the initial three. Fine-tuning unfreezes features.7 and features.8 plus the head at LR 0.00001 for at most five epochs. Early-stopping patience is three continuation epochs and two fine-tuning epochs, with significant improvement threshold 0.0001. Every strict validation-loss improvement remains eligible for selection.

Selected phase `{selection['selected']['phase']}`, epoch {selection['selected']['epoch']}, validation {selection['selected']['validation']}. Selection was frozen before test evaluation. Exact candidate records and hashes are in EXPERIMENT_DETAILS.json. Head continuation restores last-state optimizer/RNG; fine-tuning uses a new optimizer and resets seed 42.

## Actual training history

{history_tables}

## Computational resources

{table(['Model','Total parameters','Saved checkpoint bytes'],resources)}

Subtype trainable parameters at selected training phase: {sub['trainable_parameters']}. Loading for inference freezes feature parameters; that runtime flag count is separately recorded as {sub['inference_requires_grad_parameters']}. Recorded subtype train+validation epoch seconds across all phases: {details['recorded_training_seconds']:.6f}. Exact per-phase times and current execution environment are in the JSON. Checkpoint files contain optimizer state and metadata; bytes do not measure latency. No controlled latency, memory, energy or FLOPs benchmark was executed.

## Actual example scores

{case_table}

Unavailable example categories: {report['unavailable']}.

## Historical binary comparison

EfficientNet matrix `[[69,6],[1,413]]`; custom CNN `[[27,48],[1,413]]`. Both have ALL recall 413/414, but specificity is 69/75=92% versus 27/75=36%. Their false-negative images differ (Pre-153 versus Pre-414). Original metrics, histories and comparison figures remain unchanged. Three CNN epochs do not establish maximum achievable performance.

## Derived versus recorded values

Losses, epoch accuracies and times are recorded training observations. Per-image scores are actual model outputs. Classification metrics are deterministic mathematical derivations from measured predictions. Parameter counts are calculated from the actual architecture; file sizes are filesystem measurements. Majority baselines and the gate ceiling are analytical derivations, not trained models. Known-ALL majority Early accuracy is 148/414={148/414:.4%}; final-category majority Early accuracy is 148/489={148/489:.4%}. The original binary majority-ALL test baseline is 414/489={414/489:.4%}.

## Scientific boundaries

'''+ '\n'.join('- '+v for v in LIMITATIONS))

    foundation=read(ROOT/'report_assets/EXPERIMENT_DETAILS.json')
    write('PROJECT_FINAL_SUMMARY.md',f'''# Project summary: hierarchical B-ALL dataset classification

## Abstract

This academic project studies microscopic-image classification using preserved binary transfer learning, a from-scratch CNN baseline, native Grad-CAM and a new two-stage dataset-subtype extension. The binary EfficientNet-B0 gate predicts Benign or ALL; a separate ImageNet-initialized EfficientNet-B0 predicts Early, Pre or Pro only for predicted ALL inputs. The existing 3256-image Original manifest is reused without repartitioning. Standalone subtype accuracy is {percent(sub['accuracy'])} on 414 ground-truth ALL test images; hard-gated end-to-end accuracy is {percent(hier['accuracy'])} on 489 images. These are image-level observations with possible patient leakage, not patient-level diagnostic accuracy. Separate model attributions support inspection without claiming validated localization.

## Problem statement and motivation

The original binary task merges three malignant source folders. The extension asks whether a second learned classifier can distinguish their dataset categories while preserving the established binary screening experiment. It also measures how gate errors propagate into final-category predictions. The goal is a reproducible undergraduate experiment and explainable CLI demonstration, not clinical diagnosis or a claim of research novelty.

## Objectives and completed scope

Preserve the original three completed phases: binary EfficientNet preparation/training/evaluation/inference; Grad-CAM; and binary CNN comparative analysis. Extend them with a separate three-class model, validation-selected bounded training, standalone and gated evaluations, paired attribution, error accounting and versioned evidence. Optional subtype CNN and direct four-class comparators were not executed.

## Background and CNN foundations

ALL is a malignancy of immature lymphoid cells. Dataset source names correspond to B-ALL subtype categories; Early, Pre and Pro are not chronological cancer-progression stages. Image classification cannot replace clinical, immunophenotypic or laboratory evaluation. A convolution learns local filters, nonlinear activations enable nonlinear representations, pooling reduces spatial dimensions and adaptive average pooling produces a fixed-dimensional feature vector. Classification assigns a file-level category; localization estimates positions; segmentation assigns spatial masks. This dataset experiment implements classification and attribution, not validated localization or segmentation.

## Dataset, provenance and labels

{split_table}

Use only Original images. The binary mapping remains Benign=0 and Early/Pre/Pro=ALL=1. The separate subtype mapping is Early=0, Pre=1, Pro=2; the final mapping is Benign=0, Early=1, Pre=2, Pro=3. No reliable patient IDs exist in filenames. The public dataset citation matches the local structure and counts, but archive byte identity/version/license and patient membership are not verified. The associated publisher abstract states 3562 images; local counts are 3256. The discrepancy remains unresolved.

## Split, preprocessing and augmentation

The fixed seed-42 source-stratified image allocation is reused unchanged. Subtype frames filter ground-truth ALL rows and replace labels only in a copy. RGB images are resized to 224x224, tensorized and ImageNet-normalized for validation/test/inference. Training reuses Resize240, RandomResizedCrop224 with scale 0.9–1.0, horizontal flip probability 0.5 and rotation ±10 degrees. These augmentations are applied on access; they do not add unique source images. Batch size is 16 with zero workers. Image-level splitting permits unknown same-patient overlap.

## Architectures and transfer learning

Stage 1 remains the original two-output EfficientNet-B0 checkpoint. Stage 2 is a separate ImageNet-pretrained EfficientNet-B0 with spatial features 1280x7x7, adaptive average pooling, dropout 0.2 and Linear(1280,3). It starts from ImageNet rather than inheriting binary weights. The original custom CNN uses Conv/ReLU/MaxPool blocks with channels 16,32,64; 224x224 becomes 112x112,56x56,28x28 before adaptive pooling and Linear(64,2). Its 23714 trainable parameters and binary comparison are retained.

## Optimization, freezing and validation selection

CrossEntropyLoss receives logits and integer targets; softmax is not manually applied before the loss. AdamW updates only trainable parameters. Initially feature parameters are frozen, while BatchNorm running statistics can update under the existing train-mode policy. Head continuation restores last checkpoint state, optimizer and random generators. Fine-tuning enables the final two feature blocks and the classifier at a lower rate. Validation loss, never test accuracy, selects among recorded checkpoints. Exact budgets, stopping rules and histories are in FINAL_RESULTS.md.

## Evaluation methodology and measured results

{task_table}

{formula}

The standalone subtype experiment uses every ground-truth ALL test image, independent of gate output. The hierarchical experiment uses all 489 images with hard routing. Save every prediction and all stage-relevant scores, so aggregate metrics can be independently recomputed. Accuracy alone obscures class imbalance; per-class and balanced metrics are central.

## Error propagation and comparison

Observed end-to-end outcome counts are {hier['error_propagation']}. Stage 1 routes six Benign images to a subtype model trained only on ALL and stops one Pre image as Benign. These seven final-category errors cannot be repaired by Stage 2. Additional errors arise only when correctly routed ALL receives the wrong subtype. The old EfficientNet/CNN experiment remains a descriptive binary comparison, with identical ALL recall but substantially different Benign specificity. Binary, subtype and hierarchical accuracies have different meanings and denominators.

## Grad-CAM mathematics and implementation

For activation channel A_k and selected model logit z_c, alpha_k is the spatial mean of dz_c/dA_k. The attribution is ReLU(sum_k alpha_k A_k), followed by zero-safe normalization and bilinear resizing to original dimensions. Both EfficientNet models use features.8, a post-activation 1280x7x7 output. Input tensors require gradients so frozen backbones still support attribution. Evaluation mode stays active; inference_mode/no_grad is not used inside the attribution computation. autograd.grad avoids accumulating parameter gradients, and hooks are removed in finally. No weights or optimizer states are updated.

## Unified inference and probability semantics

A path or PIL image is prepared once. Stage 1 produces binary logits/scores. Benign stops immediately; predicted ALL invokes Stage 2. Conditional subtype scores remain distinct from binary confidence. Optional products P(ALL)*P(subtype|ALL) and P(Benign) sum approximately to one when Stage 2 runs. The primary decision is the hard gate, which can differ from the maximum product score. A Benign result has no computed subtype distribution. Existing binary APIs and commands remain usable without a subtype checkpoint.

## Actual attribution examples

{case_table}

The figure index links paired maps and their exact predictions. Each map is normalized independently, so color intensity cannot be compared as an absolute cross-model importance scale. A bright region indicates positive attribution to a selected logit; it does not establish that the region contains malignant cells or that the model used medically meaningful features. Unavailable error categories are reported rather than fabricated.

## Computational efficiency

Hierarchy stores two EfficientNet models and invokes the second for 419/489 observed test images. Total recorded subtype epoch time is {details['recorded_training_seconds']:.6f} seconds. Historical binary timings came from separate sessions and are not a controlled speed comparison. Parameter and checkpoint-size figures are actual counts/bytes; no latency or energy benefit is inferred from them.

## Achievements, limitations and future research

The extension adds reproducible conditional subtype prediction while retaining every original experiment artifact. It exposes stage-specific scores and attribution, distinguishes standalone recognition from end-to-end performance, and makes errors traceable to a stage. Priorities for stronger research are authoritative patient-group splits, independent external validation, calibration, repeated seeds and expert attribution assessment. Optional task-matched CNN and direct four-class experiments may compare approaches, but are not completed here.

'''+ '\n'.join('- '+v for v in LIMITATIONS)+f'''

## Conclusion

The measured subtype model and hard-gated hierarchy execute as separate, auditable tasks. Their observed performance is summarized above and in the numerical source files. The hierarchy expands dataset-category output without establishing clinical usefulness, patient-independent generalization or validated localization.
''')

    architecture=['# Implemented hierarchical architecture','The original three-phase architectures are retained as historical figures. New diagrams below describe the implemented extension. Matplotlib exports are companion workflow illustrations, not native Mermaid renders.']
    for stem,(title,nodes) in diagrams.items():architecture.append(f"## {title}\n\n```mermaid\n{(out/'diagrams'/f'{stem}.mmd').read_text()}\n```\n\n![{title}](figures/architecture_{stem}.png)")
    write('ARCHITECTURE.md','\n\n'.join(architecture))
    index=['# Figure index','Every entry identifies measured evidence or an implemented workflow. Original binary figures are retained with historical scope.']
    for i,item in enumerate(registry,1):
        index.append(f"## {i}. `{item['filename']}`\n\n**Suggested title:** {item['title']}\n\n**Caption:** {item['caption']}\n\n**Demonstrates:** {item['demonstrates']}\n\n**Key observations:** {item['observations']}\n\n**Recommended section:** {item['section']}\n\n**Source:** `{item['source']}`")
    write('FIGURE_INDEX.md','\n\n'.join(index))
    original_viva=(ROOT/'report_assets/VIVA_GUIDE.md').read_text(encoding='utf-8')
    original_viva=original_viva.replace('**Technical:** Source subtype stays in `source_class` for stratification and analysis. The classifier emits two logits and does not distinguish malignant subtypes or clinical stages.','**Technical:** The preserved binary classifier emits two logits. The extension separately predicts subtype using three logits, only after an ALL gate decision.')
    original_viva=original_viva.replace('Also do not claim subtype prediction, a completed segmented-image comparison','For the historical binary experiment, subtype prediction was absent. Do not claim a completed segmented-image comparison')
    qa=[
      ('What changed in the major-project extension?','A separate three-class EfficientNet predicts Early/Pre/Pro only for predicted ALL images. The original binary experiments remain intact.'),
      ('Are Early, Pre and Pro cancer progression stages?','No. They are categorical source labels for B-ALL subtype classification; do not interpret them as chronological progression.'),
      ('Why two models?','The preserved binary model supplies the gate, and an independent subtype model learns conditional distinctions without replacing the completed experiment.'),
      ('How are subtype labels derived?', 'Filter ground-truth ALL rows from the fixed manifest and map Early=0, Pre=1, Pro=2 in a copy. No split is regenerated.'),
      ('Why are there 414 standalone versus 489 hierarchical test images?','Standalone evaluation conditions on known ALL. Hierarchical evaluation includes Benign and gate errors.'),
      ('How many times does Stage 2 run?',f"On the recorded test set, {hier['stage2_invocations']} times: 413 true ALL and six Benign false positives."),
      ('Can Stage 2 repair a binary false negative?','No. Hard routing stops a Benign prediction before subtype inference.'),
      ('What are the actual new results?',f"Standalone subtype accuracy {percent(sub['accuracy'])}, macro F1 {percent(sub['macro']['f1-score'])}; hierarchy accuracy {percent(hier['accuracy'])}, macro F1 {percent(hier['macro']['f1-score'])}. These are image-level measurements."),
      ('What selects the checkpoint?',f"Lowest validation loss across the declared phases selected {selection['selected']['phase']} epoch {selection['selected']['epoch']}. Test metrics do not select it."),
      ('What is the bounded training strategy?','Three initial head epochs, continuation to at most ten head epochs, then at most five low-rate final-block fine-tuning epochs. Early stopping and selection rules were declared in protocol.json.'),
      ('Are frozen features entirely unchanged during training?','Feature parameters are frozen, but the existing train-mode policy allows BatchNorm running-statistic updates. Inference and Grad-CAM do not update buffers.'),
      ('How does continuation differ from fine-tuning?','Continuation restores the last state, optimizer and RNG at the next head epoch. Fine-tuning starts from the best head, unfreezes two final blocks and creates a new lower-rate optimizer.'),
      ('What is macro F1?', 'The arithmetic mean of per-class F1. It gives each subtype equal weight; weighted F1 instead uses actual supports.'),
      ('What is multiclass balanced accuracy?','Mean class recall; it prevents the largest class from dominating a simple accuracy summary.'),
      ('What if a class is never predicted?','Keep its matrix row/column and support; use zero_division=0 for undefined precision/F1 and explicitly list the missing predicted class.'),
      ('What are the conditional score semantics?','Stage 2 estimates uncalibrated softmax scores over Early/Pre/Pro conditional on the ALL task. They are not patient-level disease probabilities.'),
      ('Why can hard decisions and product-score argmax differ?','The gate commits to ALL before subtype selection. P(Benign) can exceed each individual subtype product even when P(ALL)>P(Benign). The implementation retains the hard decision.'),
      ('Why are product scores absent for a Benign gate?','Computing the subtype distribution would require running Stage 2, which the hard gate deliberately skips.'),
      ('How does multiclass Grad-CAM differ?','The same class-logit gradient computation is applied to the appropriate model and one of its valid target indices. Binary and subtype explanations remain separate.'),
      ('Why can gradients be computed with frozen parameters?','The input requires gradients, so autograd records operations through the frozen backbone and differentiates the selected logit with respect to spatial activations.'),
      ('Can a target override routing or classification?','No. A target changes attribution only. A requested subtype target does not invoke Stage 2 for a Benign gate.'),
      ('Do two heatmaps establish medical reasoning?','No. The models have different learned logits and independently normalized maps; visual plausibility is not localization or clinical validation.'),
      ('What were the original binary comparison findings?','Both models detect 413/414 ALL images, but EfficientNet specificity is 92% versus 36% for the three-epoch CNN. The missed Pre images differ.'),
      ('Is the reused test set independent new evidence?','No. It is the existing image-level test allocation, already inspected in the mini-project. No independent clinical or external validation is claimed.'),
      ('What optional research was not executed?','A subtype custom CNN and direct four-class EfficientNet comparator remain optional. Neither is required for the completed hard hierarchy.'),
      ('What provenance discrepancy remains?','The publisher abstract states 3562 images; the local Original folders and preserved manifest contain 3256. Exact local version and patient membership are unavailable.'),
      ('How is reproducibility checked?','Task-specific checkpoint metadata, manifest/checkpoint hashes, saved per-image scores, declared training protocol, metric recomputation and historical preservation checks.'),
      ('What is the most important next validation?','Obtain authoritative patient identities for group-separated evaluation and test on an independent external cohort before any clinical claim.')]
    write('VIVA_GUIDE.md','# Viva guide: hierarchical extension\n\n'+ '\n\n'.join(f'## {i}. {q}\n\n**Short answer:** {a}\n\n**Technical evidence:** See the task definitions, training protocol, FINAL_RESULTS.md, saved prediction CSVs and EXPERIMENT_DETAILS.json. No answer implies patient-level clinical validation.' for i,(q,a) in enumerate(qa,1))+'\n\n## Original binary foundations\n\nThe following foundation questions refer to the preserved binary experiment. Its two-output architecture and three-epoch budget remain historically accurate; the extension above adds a separate task.\n\n'+original_viva)
    references=(ROOT/'report_assets/REFERENCES.md').read_text(encoding='utf-8')
    write('REFERENCES.md',references+'''

## R10. Associated dataset publication and author repository

Mustafa Ghaderzadeh, Mehrad Aria, Azamossadat Hosseini, Farkhondeh Asadi, Davood Bashash and Hassan Abolghasemi. “A fast and efficient CNN model for B-ALL diagnosis and its subtypes classification using peripheral blood smear images.” International Journal of Intelligent Systems, 37(8), 5113–5133, 2022; first published online 17 November 2021. DOI: https://doi.org/10.1002/int.22753. Publisher: https://onlinelibrary.wiley.com/doi/10.1002/int.22753. Author repository: https://github.com/MehradAria/ALL-Subtype-Classification.

The accessible abstract and author repository state 3562 images, differing from the local Original count of 3256. No reconciliation is established. Their published model results are not results of this project and are not compared as if evaluated on our split. The primary full subtype discussion and dynamic Kaggle metadata were not fully accessible during verification.

## R11. Corroboration of subtype terminology and local count pattern

“Explainable Ensemble Learning With Stain Normalization and Deep Feature Extraction for Acute Lymphoblastic Leukaemia Classification.” Full-text source: https://pmc.ncbi.nlm.nih.gov/articles/PMC13366783/. Its dataset discussion identifies the 3256-image dataset as 504 Benign, 985 Early Pre-B, 963 Pre-B and 804 Pro-B images. This is secondary corroboration, not proof of local archive byte identity, patient membership or license. Bibliographic fields not independently checked are deliberately not invented.
''')
    slides=[
      ('Project title and scope','Original binary mini-project plus a separately evaluated hierarchical subtype extension.','architecture_11_hierarchical_inference.png'),
      ('Problem and motivation','Distinguish dataset subtypes after screening, while measuring gate-error propagation.','dataset_samples.png'),
      ('Objectives','Preserve binary evidence; train subtype model; evaluate standalone and gated tasks; inspect paired attribution.','architecture_10_hierarchical_system.png'),
      ('Dataset and mappings',f'3256 Original images; binary ALL=2752; subtype order Early/Pre/Pro; no progression-stage interpretation.','subtype_class_distribution.png'),
      ('Fixed split and preprocessing','1926/412/414 ALL images; no resplitting; RGB224 and existing augmentation.','subtype_split_distribution.png'),
      ('Original binary EfficientNet','Preserved checkpoint: 98.5685% image accuracy, matrix [[69,6],[1,413]].','efficientnet_confusion_matrix.png'),
      ('Original custom CNN comparison','Three from-scratch epochs; 89.9796% accuracy; same ALL recall but lower specificity.','comparison_metrics.png'),
      ('Hierarchical architecture','Hard binary gate; subtype classifier invoked only for predicted ALL.','architecture_11_hierarchical_inference.png'),
      ('Subtype EfficientNet','Separate ImageNet initialization; 1280x7x7 features; dropout and Linear(1280,3).','architecture_12_subtype_architecture.png'),
      ('Training and selection',f"Bounded protocol; selected {selection['selected']['phase']} epoch {selection['selected']['epoch']}; validation loss only.",'subtype_training_curves.png'),
      ('Standalone subtype results',f"414 known-ALL images; accuracy {percent(sub['accuracy'])}; macro F1 {percent(sub['macro']['f1-score'])}.",'subtype_confusion_matrix.png'),
      ('End-to-end results',f"489 images; accuracy {percent(hier['accuracy'])}; macro F1 {percent(hier['macro']['f1-score'])}.",'hierarchical_confusion_matrix.png'),
      ('Error propagation',str(hier['error_propagation'])+'; 419 subtype calls.','hierarchical_error_propagation.png'),
      ('Grad-CAM methodology','Raw-logit gradients at features.8; input gradient flow; safe hook cleanup.','architecture_16_paired_gradcam.png'),
      ('Actual attribution examples','Separate binary/subtype maps; labels and model scores are actual predictions.','hierarchical_gradcam_report_cases.png'),
      ('Unified CLI demonstration','predict --image PATH remains binary; add --subtype --gradcam --selection PATH for the hierarchy.','architecture_11_hierarchical_inference.png'),
      ('Limitations and future research','Image-level leakage risk, reused test, one seed, uncalibrated scores, no external validation; optional comparators unexecuted.','hierarchical_computational_resources.png'),
      ('Conclusion and references','Report separate task results; preserve clinical and attribution limitations. Cite dataset, EfficientNet, Grad-CAM, PyTorch and AdamW.','subtype_per_class_metrics.png')]
    write('PRESENTATION_CONTENT.md','# Presentation content: 18 slides\n\n'+ '\n\n'.join(f'## Slide {i} — {title}\n\n**Content and statistics:** {content}\n\n**Figure:** `figures/{filename}`\n\n**Speaker note:** Explain this as an image-level academic experiment, separating recorded observations from derived metrics.' for i,(title,content,filename) in enumerate(slides,1)))
    # Completion is finalized only by the verifier, not asserted here.
    write('COMPLETION_CHECKLIST.md','# Completion checklist\n\nPackage generated from measured artifacts. Final numerical, preservation, figure and archive checks are recorded by scripts/verify_hierarchical_package.py.\n\n'+ '\n'.join('- [ ] '+v for v in ['Verify metrics from predictions','Verify all figure links','Verify historical hashes','Validate JSON and labels','Verify ZIP readback']))
    create_notebook(details,subtype_dir,hierarchy_dir)
    print(json.dumps({'report_directory':str(out),'figures':len(registry),'diagrams':len(diagrams)},indent=2))


def create_notebook(details,subtype_dir,hierarchy_dir):
    path=ROOT/'notebooks/03_hierarchical_classification.ipynb'
    if path.exists():raise FileExistsError('Preserve the existing hierarchical notebook; use a new version')
    cells=[]
    def markdown(text):cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(True)})
    def code(text):cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':text.splitlines(True)})
    markdown('# Hierarchical ALL subtype classification\nRead-only experiment record. No preparation, training, evaluation or artifact writing occurs in this notebook. The binary notebooks and original split remain unchanged.')
    code("from pathlib import Path\nimport json, pandas as pd\nfrom IPython.display import display, Image\nROOT=Path.cwd().resolve()\nif ROOT.name=='notebooks': ROOT=ROOT.parent\nPACKAGE=ROOT/'report_assets_v2'\nD=json.loads((PACKAGE/'EXPERIMENT_DETAILS.json').read_text(encoding='utf-8'))\nprint('Recorded experiment; no training is triggered')\n")
    markdown('## Dataset projection, mapping and fixed allocation')
    code("display(pd.DataFrame(D['dataset']['source_counts'],index=['images']).T)\nprint(D['dataset']['subtype_mapping'])\ndisplay(pd.DataFrame(D['split']['by_source']))\nprint(D['split']['subtype_counts'])\n")
    markdown('## Model, pretraining and declared training protocol')
    code("display(pd.DataFrame([D['subtype_architecture']]))\nprint(json.dumps(D['protocol'],indent=2))\nprint(json.dumps(D['selection']['selected'],indent=2))\n")
    markdown('## Actual training history and phase-aware curves')
    code("for phase in D['histories']:\n    print(phase['phase'])\n    display(pd.DataFrame(phase['history']))\ndisplay(Image(filename=str(PACKAGE/'figures/subtype_training_curves.png')))\n")
    for key,title,prefix in [('subtype_metrics','Standalone known-ALL subtype evaluation','subtype'),('hierarchical_metrics','Complete hard-gated evaluation','hierarchical')]:
        markdown('## '+title)
        code(f"metrics=D['{key}']\nprint('Test images:',metrics['test_images'],'accuracy:',metrics['accuracy'],'balanced accuracy:',metrics['balanced_accuracy'])\ndisplay(pd.DataFrame(metrics['per_class']).T)\ndisplay(pd.DataFrame(metrics['confusion_matrix'],index=metrics['class_names'],columns=metrics['class_names']))\ndisplay(Image(filename=str(PACKAGE/'figures/{prefix}_confusion_matrix.png')))\n")
    markdown('## Stage-wise errors and actual attribution cases')
    code("print(D['hierarchical_metrics']['error_propagation'])\ndisplay(Image(filename=str(PACKAGE/'figures/hierarchical_error_propagation.png')))\nfor case in D['gradcam']['examples']:\n    print(case['case'],case['actual_class'],case['final']['predicted_class'])\n    display(Image(filename=str(PACKAGE/case['package_figure'])))\nprint('Unavailable categories:',D['gradcam']['unavailable'])\n")
    markdown('## Conclusions and limitations\nThe tasks have different denominators. Test data did not select checkpoints. Image-level splitting, reused test data and single-seed bounded training limit generalization claims. Scores are uncalibrated; Grad-CAM does not establish localization or medical reasoning. No independent clinical validation exists.')
    code("for limitation in D['limitations']:print('- '+limitation)\n")
    notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':platform.python_version()}},'nbformat':4,'nbformat_minor':4}
    path.write_text(json.dumps(notebook,indent=1),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--subtype-dir',type=Path,required=True);p.add_argument('--hierarchy-dir',type=Path,required=True)
    args=p.parse_args();build(args.subtype_dir,args.hierarchy_dir)
