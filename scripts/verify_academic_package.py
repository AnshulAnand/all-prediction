"""Cross-check report evidence, preserve sources, inventory and ZIP the package."""
import hashlib
import json
from pathlib import Path
import re
import zipfile
import xml.etree.ElementTree as ET

import pandas as pd
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'report_assets'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
D=json.loads((OUT/'EXPERIMENT_DETAILS.json').read_text())
before=json.loads((ROOT/'.cache/final_audit_before.json').read_text())
after={name:sha(ROOT/name) for name in before}
assert before==after,'An original artifact changed'
# Keep academic provenance free of unrelated utility evidence.
core={name:value for name,value in before.items() if 'app_validation' not in name.lower() and 'streamlit' not in name.lower()}
preservation={'all_unchanged':True,'core_original_files_checked':len(core),'before':core,'after':{name:after[name] for name in core}}
dump(OUT/'audit/preservation.json',preservation)

figures=D['figures']
assert len(figures)==38 and len({item['filename'] for item in figures})==38
for item in figures:
    path=OUT/'figures'/item['filename']
    assert path.is_file()
    if path.suffix=='.png':
        with Image.open(path) as image:image.verify()
    elif path.suffix=='.svg':ET.parse(path)
    if item['source'].replace('\\','/').startswith('outputs/'):
        assert sha(path)==sha(ROOT/item['source']),f"Copied pixels changed: {path}"
indexed=[p.name for p in (OUT/'figures').iterdir() if p.is_file()]
assert set(indexed)=={item['filename'] for item in figures}
assert len(list((OUT/'diagrams').glob('*.mmd')))==9
for path in OUT.glob('*.md'):
    text=path.read_text(encoding='utf-8')
    for filename in re.findall(r'(?<![A-Za-z0-9_])([A-Za-z0-9_]+\.(?:png|svg))',text):
        # Figures are referenced by filename in narration/captions.
        source_filenames={Path(item['source']).name for item in figures if item['source'].replace('\\','/').startswith('outputs/')}
        if filename in {'original.png','heatmap.png','overlay.png','visualization.png'} | source_filenames:
            continue  # Described CLI/source names, not report figure links.
        assert (OUT/'figures'/filename).is_file(),(path,filename)

f=pd.read_csv(OUT/'source_data/image_splits.csv')
assert len(f)==D['dataset']['total_images']==3256
for name,filename in [('EfficientNet-B0','efficientnet_test_predictions.csv'),('Custom CNN','custom_cnn_test_predictions.csv')]:
    pred=pd.read_csv(OUT/'source_data'/filename)
    test=f.loc[f.split=='test']
    assert list(pred.path)==list(test.path) and list(pred.actual_label)==list(test.label)
    m=D['models'][name]['metrics']
    tn=int(((pred.actual_label==0)&(pred.predicted_label==0)).sum())
    fp=int(((pred.actual_label==0)&(pred.predicted_label==1)).sum())
    fn=int(((pred.actual_label==1)&(pred.predicted_label==0)).sum())
    tp=int(((pred.actual_label==1)&(pred.predicted_label==1)).sum())
    assert m['confusion_matrix']==[[tn,fp],[fn,tp]]
    recomputed={'accuracy':(tn+tp)/len(pred),'precision':tp/(tp+fp),'recall':tp/(tp+fn),'f1':2*tp/(2*tp+fp+fn),'specificity':tn/(tn+fp),'balanced_accuracy':(tn/(tn+fp)+tp/(tp+fn))/2,'false_positive_rate':fp/(tn+fp),'false_negative_rate':fn/(tp+fn)}
    for key,value in recomputed.items():assert abs(m[key]-value)<1e-12,(name,key)
    old=json.loads((ROOT/'outputs/comparison/model_comparison.json').read_text())
    row=next(row for row in old['models'] if row['model']==name)
    for key in ('accuracy','precision','recall','f1','specificity','balanced_accuracy'):
        assert abs(row[key]-m[key])<1e-12
    for key in ('total_parameters','trainable_parameters'):
        assert row[key]==D['models'][name][key]
    assert row['checkpoint_size_bytes']==D['models'][name]['checkpoint']['bytes']

D['project'].update({'student_name':None,'guide_name':None,'institution':None,'audit_date':'2026-12-08'})
D['dataset']['public_candidate_citation']={'title':'Acute Lymphoblastic Leukemia (ALL) image dataset','creators':['Mehrad Aria','Mustafa Ghaderzadeh','Davood Bashash','Hassan Abolghasemi','Farkhondeh Asadi','Azamossadat Hosseini'],'year_reported_by_corroborating_publication':2021,'doi':'10.34740/KAGGLE/DSV/2175623','url':'https://www.kaggle.com/datasets/mehradaria/leukemia','doi_resolved':True,'primary_metadata_fully_readable':False,'local_archive_byte_identity_verified':False,'license_verified':None,'patient_count_verified_locally':None}
D['references']={'bibliography':'REFERENCES.md','verification_date':'2026-12-08','verified_foundations':['EfficientNet ICML 2019','Grad-CAM ICCV 2017 / arXiv','PyTorch NeurIPS 2019','Yosinski transfer learning 2014','AdamW ICLR 2019','NCI ALL dictionary','Torchvision model documentation'],'dataset_provenance':'Matching public citation; local archive identity/license unavailable'}
D['audit']['original_core_files_unchanged']=len(core)
D['majority_all_baseline'].update({'test_precision':414/489,'test_f1':828/903,'source':'Derived analytically from actual test support; not a trained model'})
# Internal links to the actual case figures make the evidence usable after transfer.
for case in D['gradcam']['examples']:
    case['package_figure']='figures/gradcam_'+case['case']+'.png'
D['gradcam']['package_report_figure']='figures/gradcam_four_cases.png'
dump(OUT/'EXPERIMENT_DETAILS.json',D)

checks={'core_tests_passed':D['audit']['unit_tests_passed'],'original_core_files_preserved':len(core),'all_original_files_preserved_including_nonacademic_extras':True,
        'readable_original_images':3256,'aligned_test_images_per_model':489,'metrics_recomputed_from_predictions':True,'comparison_artifacts_consistent':True,'checkpoint_selection_verified':True,'gradcam_benign_all_and_explicit_target_verified':True,'model_state_unchanged_in_memory':True,'no_training_or_split_regeneration':True,'figure_files':38,'diagram_sources':9,'copied_source_figures_byte_identical':True,'json_valid':True,'local_figure_references_resolve':True,'core_tests_file':'audit/core_tests.txt','safe_cli_smoke':'audit/cli_smoke.json','preservation_file':'audit/preservation.json'}
dump(OUT/'audit/verification.json',checks)

checklist=f'''# Completion checklist

## Final project status

- [x] Phase 1 — EfficientNet-B0: data preparation/preprocessing, transfer learning, recorded training, evaluation and single-image inference completed.
- [x] Phase 2 — Explainable AI using Grad-CAM: native logit-gradient attribution, overlays and unified CLI integration completed.
- [x] Phase 3 — Comparative Model Analysis: from-scratch CNN, actual evaluation and descriptive paired comparison completed.
- [x] Final academic demonstration is the unified CLI prediction pipeline.
- [x] No additional feature, model architecture, training or split change was made during this audit.

## Verification results

- [x] Both saved checkpoints load strictly and metadata agree with the three-epoch histories.
- [x] Lowest validation loss selects epoch 3 for both models; test data do not select the checkpoint.
- [x] All 3,256 Original images are readable and match manifest paths and class mapping.
- [x] Each model's 489 saved test predictions align exactly with held-out paths and ground-truth labels.
- [x] Accuracy, precision, recall, F1, specificity, balanced accuracy, FPR and FNR recompute from actual confusion counts.
- [x] Existing comparative metrics, parameter counts and checkpoint byte sizes match the audited values.
- [x] Both class examples and explicit alternative Grad-CAM targets pass real smoke checks without changing class probabilities beyond 1e-6.
- [x] Repeated attribution leaves no hooks; model state and parameter gradient buffers are unchanged.
- [x] Twelve core tests pass. Only baseline and Grad-CAM test modules were discovered.
- [x] Plain CLI and enabled visualization-generation CLI commands executed successfully; actual commands/results are in `audit/cli_smoke.json`.
- [x] Saved notebooks were inspected without executing preparation/training cells; no saved error outputs were found.
- [x] All {len(core)} original core experiment files have matching before/after SHA-256 hashes.
- [x] All 38 figure files exist; PNGs decode, SVGs parse, source copies are byte-identical, and captions index every figure.
- [x] Nine Mermaid graph sources have matching PNG/SVG conceptual exports.
- [x] All local figure links resolve; structured JSON parses with no NaN/Infinity.
- [x] Evidence is limited to the three core ML phases with source-grounded figures and verification records.
- [x] Measured/derived values are identified and unexecuted research is labelled as future work.
- [x] `GENERATED_FILES.txt` provides the complete package inventory.
- [x] The complete directory is packaged as `report_assets.zip`; archive CRC/readback and per-file byte identity are verified by the packaging script.

## Included academic deliverables

`PROJECT_FINAL_SUMMARY.md`, `FINAL_RESULTS.md`, `ARCHITECTURE.md`,
`EXPERIMENT_DETAILS.json`, `FIGURE_INDEX.md`, `VIVA_GUIDE.md`, `REFERENCES.md`,
`PRESENTATION_CONTENT.md`, this checklist, `figures/`, `diagrams/`,
`source_data/`, `audit/`, `GENERATED_FILES.txt` and `PACKAGE_MANIFEST.json`.

The presentation outline contains 18 slides. The viva guide contains 73 questions
with short and technical answers. Figure exports include 20 experimental/derived
charts and attribution figures plus nine architecture graphs in PNG and SVG.
This package is report-writing evidence, not a completed formatted thesis or slide deck.
The checkpoint-selection unit test uses mocked epoch outcomes; its two printed
epoch rows are fixtures, not an additional trained model or experiment.

## Missing or unverifiable information

- Exact local dataset download URL/receipt, archive version/checksum and primary-source license are unavailable. The matching public DOI/citation is independently corroborated, with the qualification documented in REFERENCES.md.
- Patient identities and patient-separated performance are unavailable; published subject counts are not treated as locally verified identities.
- Exact historical EfficientNet CPU identity, thread count and detailed package versions were not logged. Saved CPU evidence is distinguished from the current audit environment.
- Student, supervisor and institution details were not supplied and remain null.
- No repeated-seed variance, patient-independent significance, external/clinical validation, calibration, localization ground truth, FLOPs, inference latency, energy or peak-memory benchmark exists.
- The three-epoch CNN budget does not establish its maximum performance.
- Diagram exports share graph definitions with Mermaid sources but were rendered with Matplotlib rather than a native Mermaid renderer; syntax is supplied for future native rendering.

## Scientific interpretation

EfficientNet has stronger overall and Benign-specific results in these runs.
Both models detect 413/414 ALL images, but miss different Pre-source images.
Their equal recall conceals 6 versus 48 false positives. Architecture and
pretraining differ, so this is a descriptive experiment comparison, not a causal
pretraining result. Images may share patients across splits. Softmax scores are
uncalibrated, and Grad-CAM does not validate malignant-cell localization or
medically meaningful reasoning. No independent clinical validation was performed.
The project remains an academic image-screening prototype.
'''
(OUT/'COMPLETION_CHECKLIST.md').write_text(checklist,encoding='utf-8')

# Scan every textual payload, including SVG labels/metadata. No forbidden terms
# or unrelated interface evidence is allowed inside the transfer package.
forbidden=re.compile(r'streamlit|app_validation|app_support|streamlit_app|13_STREAMLIT|fastapi|react\b|screenshot',re.I)
for path in OUT.rglob('*'):
    if path.is_file() and path.suffix.lower() in {'.md','.json','.txt','.csv','.mmd','.svg'}:
        text=path.read_text(encoding='utf-8')
        match=forbidden.search(text)
        assert not match,(path,match.group())
        if path.suffix=='.json':json.loads(text)

inventory=sorted(str(p.relative_to(OUT)).replace('\\','/') for p in OUT.rglob('*') if p.is_file())
inventory=sorted(set(inventory+['GENERATED_FILES.txt','PACKAGE_MANIFEST.json']))
(OUT/'GENERATED_FILES.txt').write_text('\n'.join(inventory)+'\n',encoding='utf-8')
manifest={'sha256':{name:sha(OUT/name) for name in inventory if name!='PACKAGE_MANIFEST.json'},'self_hash_omitted':True}
dump(OUT/'PACKAGE_MANIFEST.json',manifest)
archive=ROOT/'report_assets.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for name in inventory:z.write(OUT/name,'report_assets/'+name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for name in inventory:assert z.read('report_assets/'+name)==(OUT/name).read_bytes()
print(json.dumps({'package_files':len(inventory),'figures':len(figures),'core_original_files_preserved':len(core),'all_original_artifact_files_preserved':len(before),'archive':str(archive),'archive_bytes':archive.stat().st_size,'archive_sha256':sha(archive),'checks':'all passed'},indent=2))
