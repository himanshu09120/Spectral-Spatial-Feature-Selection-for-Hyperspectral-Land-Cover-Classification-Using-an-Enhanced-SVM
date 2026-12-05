"""Recheck historical metrics without pretending the current runtime is identical."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.evaluation import classification_metrics
from src.preprocessing import make_split, assert_spatial_separation
from src.experiment import split_digest

def audit():
 y=loadmat(ROOT/'data/raw/WHU_Hi_LongKou_gt.mat')['WHU_Hi_LongKou_gt']
 checked=[]
 for output,protocol in [(ROOT/'outputs','pixel'),(ROOT/'results/spatial_block_2026-11-05','spatial_block')]:
  manifest=json.loads((output/'manifest.json').read_text());cfg=manifest['config']
  for seed in cfg['seeds']:
   folder=output/'metrics'/protocol/f'seed_{seed}'
   split=dict(np.load(folder/'split_indices.npz'));expected=make_split(y,cfg,seed,protocol)
   for key in split:np.testing.assert_array_equal(split[key],expected[key])
   if protocol=='spatial_block':assert_spatial_separation(y.shape,[split[k] for k in ['train_pool','validation','test']],3)
   for method in [f'E{i}' for i in range(7)]:
    saved=json.loads((folder/f'{method}.json').read_text())
    pred=np.load(output/'predictions'/protocol/f'seed_{seed}'/f'{method}_test.npz')
    np.testing.assert_array_equal(pred['indices'],split['test'])
    metrics=classification_metrics(y.ravel()[pred['indices']],pred['prediction'])
    for key in ['accuracy','macro_f1','macro_precision','macro_recall']:assert abs(metrics[key]-saved[key])<1e-12
    assert metrics['confusion_matrix']==saved['confusion_matrix']
    assert metrics['per_class']==saved['per_class']
    assert saved['split_digest']==split_digest(split)
    if protocol=='pixel':
     public=json.loads((ROOT/'report/evidence/pixel'/f'seed_{seed}'/f'{method}.json').read_text())
     assert saved==public
    checked.append(f'{protocol}/{seed}/{method}')
 record={'status':'PASS','evaluations_recomputed':len(checked),'checks':['split reconstruction','spatial support separation for blocks','saved prediction indices','OA, macro-F1, macro precision/recall and all class metrics recomputed','report/evidence equals original pixel results'], 'limitation':'The historical runtime/source fingerprints are retained, not asserted equal to this updated environment.','verified_results':checked}
 (ROOT/'results/feedback_2026-12-04/historical_metrics_recheck.json').write_text(json.dumps(record,indent=2))
 print(json.dumps(record,indent=2))
 return record
if __name__=='__main__':audit()
