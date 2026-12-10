"""Hard-gated two-stage inference and isolated held-out evaluations."""
from pathlib import Path
from threading import RLock
import json
import numpy as np
import pandas as pd
import torch

from . import config
from .baseline import sha256, checked_splits, parameter_counts
from .dataset import create_dataloaders
from .experiment_artifacts import SELECTION_PATH, unique_directory, write_json, verify_preservation
from .inference_core import prepare_image, infer_preprocessed, load_task_model, read_selection
from .multiclass_evaluate import collect_task_predictions, save_evaluation
from .subtype_data import derive_subtype_frame
from .tasks import BINARY, SUBTYPE, FINAL


def infer_hierarchical_image(image, *, binary_model, subtype_model=None, device=None,
                             subtype_loader=None, gradcam=False, binary_target=None, subtype_target=None):
    """In-memory inference. Shared models must be called under one runtime lock."""
    if not gradcam and (binary_target is not None or subtype_target is not None):
        raise ValueError("Explanation targets require gradcam=True")
    BINARY.target(binary_target); SUBTYPE.target(subtype_target)
    device = device or next(binary_model.parameters()).device
    original, tensor = prepare_image(image, device)
    binary = infer_preprocessed(binary_model, tensor, original, BINARY, gradcam, binary_target)
    subtype = {"executed": False, "predicted_label": None, "predicted_class": None,
               "logits": None, "conditional_confidence": None, "conditional_probabilities": None,
               "skipped_reason": "Stage 1 predicted Benign", "heatmap": None, "overlay": None,
               "explained_class": None, "gradcam": None}
    combined = None
    final = "Benign"
    if binary["predicted_label"] == 1:
        if subtype_model is None:
            if subtype_loader is None:
                raise FileNotFoundError("Stage 1 predicted ALL, but a subtype model is unavailable")
            subtype_model = subtype_loader()
        stage = infer_preprocessed(subtype_model, tensor, original, SUBTYPE, gradcam, subtype_target)
        subtype.update(stage)
        subtype["executed"] = True
        subtype["skipped_reason"] = None
        subtype["conditional_confidence"] = subtype.pop("confidence")
        subtype["conditional_probabilities"] = subtype.pop("probabilities")
        final = subtype["predicted_class"]
        combined = {"Benign": binary["probabilities"]["Benign"],
                    **{name: binary["probabilities"]["ALL"] * score
                       for name, score in subtype["conditional_probabilities"].items()}}
        if not np.isclose(sum(combined.values()), 1, atol=1e-6):
            raise ValueError("Derived four-category scores do not sum to one")
    return {"schema_version": 2, "decision_policy": "hard_hierarchy", "binary": binary,
            "subtype": subtype, "final": {"predicted_class": final, "predicted_label": FINAL.mapping[final]},
            "combined_scores": combined, "original": original,
            "score_semantics": "Uncalibrated softmax outputs; subtype scores conditional on ALL. Products are not the hard decision policy."}


class HierarchicalRuntime:
    """Cache an isolated model pair; serialize hooks and rendering across callers."""
    def __init__(self, selection_path=SELECTION_PATH, binary_checkpoint=config.MODEL_PATH, device=None):
        self.selection_path = Path(selection_path)
        self.binary_checkpoint = Path(binary_checkpoint)
        self.binary_model, self.device = load_task_model(self.binary_checkpoint, BINARY, device)
        self.binary_sha256 = sha256(self.binary_checkpoint)
        self.subtype_model = None
        self.selection = None
        self.lock = RLock()

    def ensure_subtype(self):
        with self.lock:
            if self.subtype_model is None:
                selection = read_selection(self.selection_path)
                model, _ = load_task_model(selection["selected"]["checkpoint"], SUBTYPE, self.device)
                self.subtype_model, self.selection = model, selection
            return self.subtype_model

    def infer(self, image, **kwargs):
        with self.lock:
            result = infer_hierarchical_image(image, binary_model=self.binary_model,
                subtype_model=self.subtype_model, subtype_loader=self.ensure_subtype, device=self.device, **kwargs)
            result["model_provenance"] = {"binary_checkpoint": str(self.binary_checkpoint),
                "binary_sha256": self.binary_sha256,
                "subtype_selection": str(self.selection_path) if result['subtype']['executed'] else None,
                "subtype_sha256": self.selection['selected']['checkpoint_sha256'] if result['subtype']['executed'] else None}
            return result


def evaluate_subtype(selection_path=SELECTION_PATH, batch_size=16):
    if batch_size < 1: raise ValueError("batch_size must be positive")
    selection = read_selection(selection_path)
    frame = derive_subtype_frame()
    model, device = load_task_model(selection['selected']['checkpoint'], SUBTYPE)
    records = collect_task_predictions(model, create_dataloaders(frame,batch_size)['test'], device, SUBTYPE)
    expected = frame.loc[frame.split=='test']
    if [r['path'] for r in records] != expected.path.tolist():
        raise ValueError("Subtype predictions are not in manifest order")
    root = Path(selection_path).resolve().parent/'evaluations'
    directory = unique_directory(root,'subtype')
    metadata = {'task_id':SUBTYPE.task_id,'selection':str(Path(selection_path).resolve()),
                'selection_sha256':sha256(Path(selection_path)), 'checkpoint_sha256':selection['selected']['checkpoint_sha256'],
                'split_sha256':sha256(config.SPLIT_PATH),'device':str(device),
                'denominator':'all ground-truth ALL test images, independent of Stage 1',
                'evaluation_dir':str(directory),**parameter_counts(model)}
    trained=torch.load(selection['selected']['checkpoint'],map_location='cpu',weights_only=False)['experiment']
    metadata['inference_requires_grad_parameters']=metadata['trainable_parameters']
    metadata['trainable_parameters']=trained['trainable_parameters']
    metrics=save_evaluation(records,SUBTYPE,directory,metadata)
    verify_preservation(destination=directory/'preservation.json')
    return metrics


def evaluate_hierarchy(selection_path=SELECTION_PATH, batch_size=16):
    if batch_size < 1: raise ValueError("batch_size must be positive")
    runtime=HierarchicalRuntime(selection_path); subtype=runtime.ensure_subtype()
    frame=checked_splits(); test=frame.loc[frame.split=='test'].set_index('path')
    rows=[]; stage1=[]; stage2=[]
    runtime.binary_model.eval(); subtype.eval()
    with torch.inference_mode():
        for images,labels,paths in create_dataloaders(frame,batch_size)['test']:
            images=images.to(runtime.device)
            binary_logits=runtime.binary_model(images)
            if binary_logits.shape != (len(paths),2) or not torch.isfinite(binary_logits).all():
                raise ValueError('Invalid binary logits')
            binary_scores=binary_logits.softmax(1).cpu().numpy()
            binary_preds=binary_scores.argmax(1)
            routed=np.flatnonzero(binary_preds==1)
            conditional={}
            if len(routed):
                subtype_logits=subtype(images[torch.as_tensor(routed,device=runtime.device)])
                if subtype_logits.shape != (len(routed),3) or not torch.isfinite(subtype_logits).all():
                    raise ValueError('Invalid subtype logits')
                conditional=dict(zip(routed,subtype_logits.softmax(1).cpu().numpy()))
            for index,(path,actual_binary,binary_prob) in enumerate(zip(paths,labels.tolist(),binary_scores)):
                source=test.loc[path,'source_class']; truth=FINAL.mapping[source]
                binary_pred=int(binary_preds[index]); scores=conditional.get(index)
                subtype_pred=int(scores.argmax()) if scores is not None else None
                final=SUBTYPE.class_names[subtype_pred] if scores is not None else 'Benign'
                final_label=FINAL.mapping[final]
                origin=('stage1_false_positive' if actual_binary==0 and binary_pred==1 else
                        'stage1_false_negative' if actual_binary==1 and binary_pred==0 else
                        'stage2_subtype_error' if final_label!=truth else 'correct')
                binary_record={'path':path,'actual_label':actual_binary,'predicted_label':binary_pred,
                               'confidence':float(binary_prob[binary_pred]),
                               'benign_probability':float(binary_prob[0]),'all_probability':float(binary_prob[1])}
                stage1.append(binary_record)
                row={'path':path,'source_class':source,'split':'test','actual_label':truth,
                     'actual_class':source,'actual_binary_label':actual_binary,
                     'actual_subtype_label':SUBTYPE.mapping[source] if actual_binary==1 else None,
                     'actual_final_label':truth,'predicted_label':final_label,'predicted_class':final,
                     'stage1_predicted_label':binary_pred,'stage1_predicted_class':BINARY.class_names[binary_pred],
                     'binary_confidence':binary_record['confidence'],'p_benign':float(binary_prob[0]),'p_all':float(binary_prob[1]),
                     'stage2_executed':scores is not None,'stage2_predicted_label':subtype_pred,
                     'stage2_predicted_class':final if scores is not None else None,
                     'conditional_confidence':float(scores[subtype_pred]) if scores is not None else None,
                     **{f'p_{name.lower()}_given_all':float(scores[i]) if scores is not None else None
                        for i,name in enumerate(SUBTYPE.class_names)},'error_origin':origin}
                row['final_class_score']=float(binary_prob[0]) if scores is None else float(binary_prob[1]*scores[subtype_pred])
                rows.append(row)
                if scores is not None:
                    stage2.append({k:row[k] for k in ['path','source_class','actual_subtype_label','stage2_predicted_label',
                        'stage2_predicted_class','conditional_confidence','p_early_given_all','p_pre_given_all','p_pro_given_all']})
    if [r['path'] for r in rows] != test.index.tolist(): raise ValueError('Hierarchical prediction ordering mismatch')
    from .evaluate import compute_metrics
    binary_metrics=compute_metrics(stage1)
    saved=json.loads((config.METRICS_PATH/'test_metrics.json').read_text())
    if binary_metrics['confusion_matrix'] != saved['confusion_matrix']:
        raise ValueError('Stage 1 no longer reproduces the preserved binary experiment')
    directory=unique_directory(config.PROJECT_ROOT/'outputs/hierarchical','evaluation')
    breakdown={name:sum(row['error_origin']==name for row in rows) for name in
               ['stage1_false_positive','stage1_false_negative','stage2_subtype_error','correct']}
    metadata={'task_id':FINAL.task_id,'decision_policy':'hard_hierarchy','evaluation_dir':str(directory),
              'selection':str(Path(selection_path).resolve()),'selection_sha256':sha256(Path(selection_path)),
              'binary_checkpoint_sha256':sha256(config.MODEL_PATH),
              'subtype_checkpoint_sha256':runtime.selection['selected']['checkpoint_sha256'],
              'split_sha256':sha256(config.SPLIT_PATH),'device':str(runtime.device),
              'stage2_invocations':len(stage2),'error_propagation':breakdown,'binary_metrics':binary_metrics,
              'score_semantics':'hard gate is primary; final_class_score is an uncalibrated product for subtype outputs'}
    metrics=save_evaluation(rows,FINAL,directory,metadata)
    pd.DataFrame(rows).to_csv(directory/'hierarchical_predictions.csv',index=False)
    pd.DataFrame(stage1).to_csv(directory/'stage1_predictions.csv',index=False)
    pd.DataFrame(stage2).to_csv(directory/'stage2_predictions.csv',index=False)
    write_json(directory/'error_propagation.json',{**breakdown,'stage2_invocations':len(stage2),'test_images':len(rows)})
    write_json(directory/'metadata.json',metadata)
    from matplotlib.figure import Figure
    fig=Figure(figsize=(10,5));ax=fig.subplots()
    bars=ax.bar(list(breakdown),list(breakdown.values()),color=['#c56b71','#ae535f','#e4ad53','#2a8191'])
    ax.bar_label(bars);ax.set(ylabel='Images',title='Mutually exclusive hierarchical outcomes')
    ax.tick_params(axis='x',labelsize=8);fig.tight_layout();fig.savefig(directory/'plots/error_propagation.png',dpi=300);fig.clear()
    verify_preservation(destination=directory/'preservation.json')
    return metrics
