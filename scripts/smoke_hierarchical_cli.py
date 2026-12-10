"""Execute real old/new prediction commands and preserve their metadata."""
from pathlib import Path
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.dataset import load_splits
from src.experiment_artifacts import AUDIT_ROOT,SELECTION_PATH,write_json


def main():
    manifest=load_splits();records=[]
    def execute(arguments,expected=0):
        command=[sys.executable,'-B','main.py',*map(str,arguments)]
        run=subprocess.run(command,cwd=ROOT,text=True,capture_output=True,encoding='utf-8')
        if run.returncode!=expected:raise RuntimeError(f'{command}\n{run.stdout}\n{run.stderr}')
        value=json.loads(run.stdout[run.stdout.index('{'):]) if expected==0 else None
        records.append({'command':command,'returncode':run.returncode,'result':value,
                        'stderr':run.stderr if expected else None})
        return value
    paths={name:manifest.loc[(manifest.split=='test')&(manifest.source_class==name),'path'].iloc[0]
           for name in ['Benign','Early','Pre','Pro']}
    for name in ['Benign','Early']:
        plain=execute(['predict','--image',paths[name]])
        cam=execute(['predict','--image',paths[name],'--gradcam'])
        assert plain['predicted_class']==cam['predicted_class']
        assert max(abs(plain['probabilities'][key]-cam['probabilities'][key]) for key in plain['probabilities'])<=1e-6
        assert all(Path(path).is_file() for path in cam['gradcam']['files'].values())
    for name in paths:
        value=execute(['predict','--image',paths[name],'--subtype','--selection',SELECTION_PATH])
        assert value['subtype']['executed']==(value['binary']['predicted_class']=='ALL')
    for target in ['Early','Pre','Pro']:
        value=execute(['predict','--image',paths['Early'],'--subtype','--selection',SELECTION_PATH,
                       '--gradcam','--binary-target-class','Benign','--subtype-target-class',target])
        assert value['binary']['explained_class']=='Benign' and value['subtype']['explained_class']==target
        assert all(Path(path).is_file() for path in value['files'].values())
    skipped=execute(['predict','--image',paths['Benign'],'--subtype','--selection','missing_selection.json'])
    assert skipped['final']['predicted_class']=='Benign' and not skipped['subtype']['executed']
    execute(['predict','--image',paths['Early'],'--subtype-target-class','Pre'],2)
    execute(['predict','--image',paths['Early'],'--gradcam','--target-class','ALL','--binary-target-class','ALL'],2)
    write_json(AUDIT_ROOT/'cli_smoke.json',{'commands_executed':len(records),'all_passed':True,'records':records})
    print(f'{len(records)} actual CLI smoke commands passed')


if __name__=='__main__':main()
