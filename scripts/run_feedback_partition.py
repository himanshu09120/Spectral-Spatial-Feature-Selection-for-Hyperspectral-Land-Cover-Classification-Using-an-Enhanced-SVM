"""Execute an independent seed partition with the frozen full-study fingerprint.

This scheduling helper changes only the output location and seed work list, not
any scientific setting. Completed partitions merge only into absent seed folders,
so a concurrently running main process is never overwritten.
"""
import argparse, copy, hashlib, json, shutil, sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src import feedback

parser=argparse.ArgumentParser();parser.add_argument('seed',type=int)
seed=parser.parse_args().seed
canonical=json.loads((ROOT/'config/feedback.json').read_text())
assert seed in canonical['seeds']
worker=copy.deepcopy(canonical)
worker['seeds']=[seed]
worker['output_dir']=f'tmp/feedback-worker-{seed}'
original_fingerprint=feedback.fingerprint
original_loads=json.loads

def loads(text,*args,**kwargs):
    value=original_loads(text,*args,**kwargs)
    if isinstance(value,dict) and set(value)==set(canonical) and value==canonical:
        return copy.deepcopy(worker)
    return value
feedback.json=SimpleNamespace(loads=loads,dumps=json.dumps)
feedback.fingerprint=lambda cfg,plan:original_fingerprint(cfg,copy.deepcopy(canonical))
output=feedback.run(ROOT)
merged=[];skipped=[]
for protocol in ['spatial_block','pixel','row_holdout']:
    source=output/protocol/f'seed_{seed}'
    dest=ROOT/canonical['output_dir']/protocol/f'seed_{seed}'
    if dest.exists():
        skipped.append(str(dest));continue
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copytree(source,dest)
    merged.append(str(dest.relative_to(ROOT)))
record={'seed':seed,'full_study_plan':canonical,'execution_partition':worker,'merged':merged,'skipped_existing':skipped,
        'helper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(ROOT/canonical['output_dir']/f'worker_{seed}.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print(json.dumps(record,indent=2))
