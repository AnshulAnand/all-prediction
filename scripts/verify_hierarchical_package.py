"""Verify measured v2 evidence, preserve v1 and package a fresh archive."""
from pathlib import Path
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.baseline import sha256
from src.experiment_artifacts import verify_preservation,write_json,AUDIT_ROOT
from src.multiclass_evaluate import compute_multiclass_metrics
from src.tasks import SUBTYPE,FINAL


def verify():
    out=ROOT/'report_assets_v2';archive=ROOT/'report_assets_v2.zip'
    if archive.exists():raise FileExistsError('Refusing to replace a completed academic archive')
    details=json.loads((out/'EXPERIMENT_DETAILS.json').read_text(encoding='utf-8'))
    verification=json.loads((AUDIT_ROOT/'verification.json').read_text(encoding='utf-8'))
    preservation=verify_preservation()
    for task,prefix,key,count in [(SUBTYPE,'subtype','subtype_metrics',414),(FINAL,'hierarchical','hierarchical_metrics',489)]:
        rows=pd.read_csv(out/'source_data'/f'{prefix}_test_predictions.csv')
        assert len(rows)==count
        recalculated=compute_multiclass_metrics(rows.actual_label.tolist(),rows.predicted_label.tolist(),task.class_names)
        actual=details[key]
        assert recalculated['confusion_matrix']==actual['confusion_matrix']
        for scalar in ['accuracy','balanced_accuracy']:assert abs(recalculated[scalar]-actual[scalar])<1e-12
        for average in ['macro','weighted']:
            for value in ['precision','recall','f1-score','support']:assert abs(recalculated[average][value]-actual[average][value])<1e-12
        assert sum(v['support'] for v in actual['per_class'].values())==count
    indexed={item['filename'] for item in details['figures']}
    assert indexed=={p.name for p in (out/'figures').iterdir()}
    for item in details['figures']:
        path=out/'figures'/item['filename']
        if path.suffix=='.png':
            with Image.open(path) as image:image.verify()
        elif path.suffix=='.svg':ET.parse(path)
        source=Path(item['source'])
        if source.is_file():assert sha256(path)==sha256(source)
    # Academic records are independent of the optional interface and its tests.
    forbidden=re.compile(r'streamlit|app_validation|app_support|streamlit_app|13_STREAMLIT|screenshot',re.I)
    for path in out.rglob('*'):
        if path.is_file() and path.suffix.lower() in {'.md','.json','.txt','.csv','.mmd','.svg'}:
            text=path.read_text(encoding='utf-8');assert not forbidden.search(text),(path,forbidden.search(text).group())
            if path.suffix=='.json':json.loads(text,parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    for path in out.glob('*.md'):
        text=path.read_text(encoding='utf-8')
        for filename in re.findall(r'(?:figures/|`)([A-Za-z0-9_]+\.(?:png|svg))',text):
            assert (out/'figures'/filename).is_file(),(path,filename)
    notebook=json.loads((ROOT/'notebooks/03_hierarchical_classification.ipynb').read_text(encoding='utf-8'))
    assert all(o.get('output_type')!='error' for c in notebook['cells'] for o in c.get('outputs',[]))
    assert all(c.get('execution_count') is not None for c in notebook['cells'] if c['cell_type']=='code')
    # Source cells must remain an artifact reader, with no experiment entrypoint calls.
    code='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
    assert not re.search(r'\b(?:prepare|fit|train_subtype|evaluate_hierarchy|evaluate_subtype)\s*\(',code)
    checks={'metrics_match_prediction_records':True,'all_figures_exist_and_decode':True,
            'figure_count':len(indexed),'diagram_count':len(list((out/'diagrams').glob('*.mmd'))),
            'source_figure_copies_byte_identical':True,'json_valid':True,'academic_scope_clean':True,
            'notebook_executed_without_saved_errors':True,'historical_preservation':preservation,
            'core_tests_passed':verification['core_tests_passed']}
    write_json(out/'audit/package_verification.json',checks)
    checklist=f'''# Completion checklist

- [x] Original three-phase binary project preserved, including both checkpoints and notebooks.
- [x] Hierarchical extension implements a separate three-class ImageNet EfficientNet and hard routing.
- [x] Existing manifest reused; subtype mapping and exact 1926/412/414 allocation verified.
- [x] Initial three epochs, continuation through ten head epochs, and five fine-tuning epochs executed.
- [x] Validation loss selected fine-tuning epoch {details['selection']['selected']['epoch']}; selection frozen before final evaluation.
- [x] Standalone subtype results cover 414 ground-truth ALL images; hierarchy covers all 489 test images.
- [x] Metrics recomputed from actual ordered prediction CSVs with documented averaging.
- [x] Gate errors, subtype errors and correct outcomes sum to 489; Stage 2 invoked 419 times.
- [x] Existing binary predictions reproduced; original CLI remains usable without subtype artifacts.
- [x] Actual paired Grad-CAM examples generated; unavailable categories explicitly identified.
- [x] Finite maps, valid targets, prediction invariance, model-state preservation and hook cleanup verified.
- [x] {verification['core_tests_passed']} core tests passed. Unit-test epoch rows are fixtures, not additional experiments.
- [x] New artifact-reading notebook executed; original notebooks not executed or modified.
- [x] {len(indexed)} figure files and {checks['diagram_count']} new diagram sources validated; local figure references resolve.
- [x] All {preservation['protected_files']} protected original files retain their SHA-256 hashes.
- [x] JSON is valid and all metrics, class orders and source records are internally checked.
- [x] Versioned evidence is self-contained and contains no unrelated interface evidence.
- [x] ZIP readback and per-file identity are checked by the packaging command.

## Remaining limitations and unavailable information

'''+ '\n'.join('- '+v for v in details['limitations'])+'''

Student, supervisor and institution details remain unavailable. Optional subtype CNN and direct four-class models were not trained. No latency, memory, FLOPs, calibration, external validation or repeated-seed study is claimed. Diagram exports use Matplotlib with companion Mermaid source. The earlier continuation console denominator was displayed as the number of additional epochs; saved epoch indices and the preserved protocol correctly identify epochs 4–10.
'''
    (out/'COMPLETION_CHECKLIST.md').write_text(checklist,encoding='utf-8')
    inventory=sorted(str(p.relative_to(out)).replace('\\','/') for p in out.rglob('*') if p.is_file())
    inventory=sorted(set(inventory+['GENERATED_FILES.txt','PACKAGE_MANIFEST.json']))
    (out/'GENERATED_FILES.txt').write_text('\n'.join(inventory)+'\n',encoding='utf-8')
    write_json(out/'PACKAGE_MANIFEST.json',{'sha256':{name:sha256(out/name) for name in inventory if name!='PACKAGE_MANIFEST.json'},'self_hash_omitted':True})
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as target:
        for name in inventory:target.write(out/name,'report_assets_v2/'+name)
    with zipfile.ZipFile(archive) as target:
        assert target.testzip() is None
        for name in inventory:assert target.read('report_assets_v2/'+name)==(out/name).read_bytes()
    checks.update({'package_files':len(inventory),'archive':str(archive),'archive_sha256':sha256(archive),'archive_bytes':archive.stat().st_size})
    write_json(AUDIT_ROOT/'package_verification.json',checks)
    print(json.dumps(checks,indent=2))


if __name__=='__main__':verify()
