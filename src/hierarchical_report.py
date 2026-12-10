"""Select explainability cases from measured, manifest-aligned predictions only."""
from io import BytesIO
from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image
from matplotlib.figure import Figure

from .baseline import checked_splits, sha256
from .hierarchical import HierarchicalRuntime
from .hierarchical_outputs import save_hierarchical
from .experiment_artifacts import unique_directory, write_json
from .gradcam_outputs import DISCLAIMER
from .tasks import FINAL, SUBTYPE


def generate_examples(evaluation_dir):
    evaluation_dir=Path(evaluation_dir).resolve()
    metadata=json.loads((evaluation_dir/'metrics.json').read_text())
    if metadata.get('task_id')!=FINAL.task_id: raise ValueError('Expected a hierarchical evaluation')
    predictions=pd.read_csv(evaluation_dir/'hierarchical_predictions.csv')
    manifest=checked_splits();test=manifest.loc[manifest.split=='test']
    if predictions.path.tolist()!=test.path.tolist(): raise ValueError('Example predictions do not align with the test manifest')
    if predictions.actual_class.tolist()!=test.source_class.tolist(): raise ValueError('Example labels differ from the manifest')
    directory=unique_directory(evaluation_dir/'report_examples','cases')
    runtime=HierarchicalRuntime(metadata['selection'])
    choices=[]
    for name in FINAL.class_names:
        choices.append((f'correct_{name.lower()}',predictions.loc[
            (predictions.actual_class==name)&(predictions.predicted_class==name)]))
    for name in ['stage1_false_positive','stage1_false_negative']:
        choices.append((name,predictions.loc[predictions.error_origin==name]))
    for name in SUBTYPE.class_names:
        choices.append((f'subtype_error_{name.lower()}',predictions.loc[
            (predictions.error_origin=='stage2_subtype_error')&(predictions.actual_class==name)]))
    records=[];unavailable=[]
    for case,rows in choices:
        if rows.empty:
            unavailable.append({'case':case,'status':'unavailable: no matching measured prediction'})
            continue
        row=rows.iloc[0]
        result=runtime.infer(row.path,gradcam=True)
        if result['final']['predicted_class']!=row.predicted_class or not np.isclose(
            result['binary']['confidence'],row.binary_confidence,atol=1e-5):
            raise ValueError('Single-image explanation differs from the saved evaluation')
        exported=save_hierarchical(result,row.path,row.actual_class,root=directory/case)
        records.append({'case':case,'path':row.path,'actual_class':row.actual_class,'split':'test',**exported})
    figure=Figure(figsize=(19,5.2*len(records)));axes=figure.subplots(len(records),1,squeeze=False)
    for ax,record in zip(axes.flat,records):
        with Image.open(record['files']['visualization']) as image: ax.imshow(image.convert('RGB'))
        ax.axis('off')
    figure.tight_layout(pad=.2);figure.savefig(directory/'report_examples.png',dpi=220);figure.clear()
    report={'selection':metadata['selection'],'evaluation_dir':str(evaluation_dir),
            'prediction_sha256':sha256(evaluation_dir/'hierarchical_predictions.csv'),
            'selection_policy':'first manifest-ordered measured image per category',
            'cases':records,'unavailable':unavailable,'report_figure':str(directory/'report_examples.png'),
            'limitation':DISCLAIMER}
    write_json(directory/'report_examples.json',report)
    return report
