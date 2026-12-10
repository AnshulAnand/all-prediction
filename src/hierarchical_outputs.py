"""Paired attribution rendering and explicit exports, separate from inference."""
from io import BytesIO
from pathlib import Path
import re
from matplotlib.figure import Figure

from . import config
from .experiment_artifacts import unique_directory, write_json
from .gradcam import color_heatmap
from .gradcam_outputs import DISCLAIMER


def serialize_result(result):
    return {key: ({k:v for k,v in value.items() if k not in {'heatmap','overlay'}}
                  if key in {'binary','subtype'} else value)
            for key,value in result.items() if key!='original'}


def render_hierarchical(result, actual_class=None):
    fig=Figure(figsize=(19,5.2));axes=fig.subplots(1,5)
    images=[result['original'],result['binary']['heatmap'],result['binary']['overlay'],
            result['subtype']['heatmap'],result['subtype']['overlay']]
    titles=['Original','Stage 1 attribution','Stage 1 overlay','Stage 2 attribution','Stage 2 overlay']
    for ax,image,title in zip(axes,images,titles):
        ax.axis('off');ax.set_title(title,fontsize=10)
        if image is None: ax.text(.5,.5,'Stage 2 skipped' if 'Stage 2' in title else 'Attribution disabled',ha='center',va='center')
        elif title.endswith('attribution'): ax.imshow(image,cmap='inferno',vmin=0,vmax=1)
        else: ax.imshow(image)
    binary=result['binary'];subtype=result['subtype']
    heading=(f"Truth: {actual_class} | " if actual_class else '')+f"Final: {result['final']['predicted_class']}"
    heading+=f" | Binary: {binary['predicted_class']} ({binary['confidence']:.2%}), explained: {binary['explained_class']}"
    if subtype['executed']:
        heading+=f"\nSubtype given ALL: {subtype['predicted_class']} ({subtype['conditional_confidence']:.2%}), explained: {subtype['explained_class']}"
    fig.suptitle(heading,fontsize=11);fig.text(.5,.02,DISCLAIMER,ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.88))
    return fig


def visualization_bytes(result,actual_class=None):
    figure=render_hierarchical(result,actual_class);output=BytesIO()
    try: figure.savefig(output,format='png',dpi=220)
    finally: figure.clear()
    return output.getvalue()


def save_hierarchical(result,source,actual_class=None,root=None):
    prefix=re.sub(r'[^A-Za-z0-9_-]+','_',Path(source).stem)[:50] or 'image'
    directory=unique_directory(root or config.PROJECT_ROOT/'outputs/hierarchical_gradcam',prefix)
    files={'original':str(directory/'original.png'),'visualization':str(directory/'visualization.png'),
           'prediction':str(directory/'prediction.json')}
    result['original'].save(files['original'])
    for stage in ['binary','subtype']:
        if result[stage]['heatmap'] is not None:
            files[f'{stage}_heatmap']=str(directory/f'{stage}_heatmap.png')
            files[f'{stage}_overlay']=str(directory/f'{stage}_overlay.png')
            color_heatmap(result[stage]['heatmap']).save(files[f'{stage}_heatmap'])
            result[stage]['overlay'].save(files[f'{stage}_overlay'])
    (directory/'visualization.png').write_bytes(visualization_bytes(result,actual_class))
    record={**serialize_result(result),'source':source,'ground_truth':actual_class,'files':files}
    write_json(directory/'prediction.json',record)
    return record
