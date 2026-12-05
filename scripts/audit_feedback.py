"""Recompute feedback metrics from saved predictions and verify split/search provenance."""
import json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from src.data_loader import CLASS_IDS, load_scene
from src.feedback import row_split, fingerprint
from src.preprocessing import make_split, assert_disjoint, assert_spatial_separation
from src.experiment import split_digest
from src.evaluation import write_json

ROOT=Path(__file__).resolve().parents[1]

def audit(output=ROOT/'results/feedback_2026-12-04'):
    manifest=json.loads((output/'manifest.json').read_text())
    cfg,plan=manifest['config'],manifest['plan']
    assert fingerprint(cfg,plan)['fingerprint']==manifest['fingerprint'], 'Source/data/version fingerprint changed'
    cube,y,_=load_scene(cfg['dataset'],ROOT)
    expected={}
    for seed in plan['seeds']:
        expected[('spatial_block',seed)]=['threshold_selected','threshold_selected_spatial','mnf20','mnf20_spatial']
        expected[('pixel',seed)]=['mnf20','mnf20_spatial']
        expected[('row_holdout',seed)]=['selected_spatial_095']
    checked=0
    candidates=0
    for (protocol,seed),names in expected.items():
        directory=output/protocol/f'seed_{seed}'
        s=dict(np.load(directory/'split.npz'))
        rebuilt=row_split(y,cfg,seed,plan['row_train_fraction'],plan['row_validation_block_fraction']) if protocol=='row_holdout' else make_split(y,cfg,seed,protocol)
        for k in s: np.testing.assert_array_equal(s[k],rebuilt[k])
        assert_disjoint(s['train_pool'],s['validation'],s['test'])
        if protocol!='pixel': assert_spatial_separation(y.shape,[s['train_pool'],s['validation'],s['test']],3)
        if protocol in plan['mnf_protocols']:
            pairs=np.load(directory/'mnf_noise_pairs.npy')
            assert np.isin(pairs,s['train']).all()
            assert len(pairs)>=cfg['mnf']['min_noise_pairs']
            coordinates=np.stack(np.unravel_index(pairs,y.shape),axis=-1)
            assert np.all(np.abs(coordinates[:,0]-coordinates[:,1]).sum(axis=1)==1)
        for name in names:
            r=json.loads((directory/f'{name}.json').read_text())
            p=np.load(directory/f'{name}_predictions.npz')
            np.testing.assert_array_equal(p['indices'],s['test'])
            np.testing.assert_array_equal(p['truth'],y.ravel()[s['test']])
            assert r['split_digest']==split_digest(s)
            assert abs(r['accuracy']-accuracy_score(p['truth'],p['prediction']))<1e-12
            assert abs(r['macro_f1']-f1_score(p['truth'],p['prediction'],labels=CLASS_IDS,average='macro',zero_division=0))<1e-12
            np.testing.assert_array_equal(r['confusion_matrix'],confusion_matrix(p['truth'],p['prediction'],labels=CLASS_IDS))
            assert abs(r['validation_macro_f1']-max(c['validation_macro_f1'] for c in r['candidates']))<1e-12
            if name.startswith('threshold_'):
                assert [c['threshold'] for c in r['curve']]==plan['thresholds']
                winner=max(r['curve'],key=lambda c:c['validation_macro_f1'])
                assert winner['threshold']==r['selected_threshold']
                original_method='E4' if name=='threshold_selected' else 'E5'
                original=json.loads((ROOT/'results/spatial_block_2026-11-05/metrics/spatial_block'/f'seed_{seed}'/f'{original_method}.json').read_text())
                at095=next(c for c in r['curve'] if c['threshold']==.95)
                assert abs(at095['validation_macro_f1']-original['selected_configuration']['validation_macro_f1'])<1e-10
            candidates+=sum(len(c['candidates']) for c in r['curve']) if name.startswith('threshold_') else len(r['candidates'])
            checked+=1
    assert candidates==340, f'Expected 340 recorded candidate evaluations, found {candidates}'
    result={'recorded_candidate_evaluations':candidates,'status':'PASS','completed_evaluations':checked,'expected_evaluations':sum(map(len,expected.values())),
            'checks':['data/source/runtime fingerprint','split reconstruction','spatial support separation','MNF training-only pairs',
                      'validation-selected thresholds and SVM parameters','independent prediction-based OA/F1/confusion'],
            'note':'The row holdout has only six classes in test; nine-class and six-class metrics must be distinguished.'}
    write_json(output/'audit.json',result)
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__': audit()
