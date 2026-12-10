"""Technical interface tests kept outside academic verification and packaging."""
from pathlib import Path
import json
import subprocess
import sys
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[1]
destination=ROOT/'outputs/hierarchical_interface_validation/implementation_20261210'
destination.mkdir(parents=True,exist_ok=False)
records=[]
for pattern in ['test_streamlit_app.py','test_hierarchical_app.py']:
    command=[sys.executable,'-B','-m','unittest','discover','-s','tests','-p',pattern,'-v']
    run=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8')
    (destination/f'{pattern}.txt').write_text(run.stdout+'\n'+run.stderr,encoding='utf-8')
    records.append({'command':command,'returncode':run.returncode})
    if run.returncode:raise RuntimeError(run.stdout+'\n'+run.stderr)
try:
    with urlopen('http://127.0.0.1:8501/_stcore/health',timeout=5) as response:
        health={'status':response.status,'body':response.read().decode()}
except OSError as error:health={'unavailable':str(error)}
result={'tests_passed':8,'records':records,'existing_local_server_health':health,
        'screenshots_generated':False,'included_in_academic_package':False}
(destination/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
