"""Predeclared instructor-feedback experiments; historical results stay unchanged.

Run from the repository with ``python -m src.feedback``. No interactive input.
Threshold curves use validation scores; test scores do not choose a threshold.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .data_loader import load_scene, CLASS_IDS, CLASS_NAMES
from .experiment import FeatureFactory, split_digest
from .feature_selection import FisherSelector
from .preprocessing import make_split, assert_disjoint, assert_spatial_separation
from .spatial_features import spatial_features
from .evaluation import write_json

ROOT = Path(__file__).resolve().parents[1]


def row_split(labels, config, seed, train_fraction=.7, validation_fraction=.15):
    """Top 70% development region, bottom 30% test, buffered 3x3 supports.

    Validation consists of a fixed random 15% of 40x40 blocks inside the top
    region. No resampling for class coverage: absent classes are recorded.
    """
    h, w = labels.shape
    cut = int(h * train_fraction)
    rr, cc = np.indices(labels.shape)
    block_size = config['spatial_block']['block_size']
    blocks = rr // block_size * ((w + block_size - 1) // block_size) + cc // block_size
    top = rr < cut
    ids = np.unique(blocks[top])
    perm = np.random.default_rng(seed).permutation(ids)
    nval = max(1, int(len(ids) * validation_fraction))
    val_mask = top & np.isin(blocks, perm[:nval])
    train_mask = top & ~val_mask
    test_mask = rr >= cut
    parts = []
    for mask in (train_mask, val_mask, test_mask):
        eroded = binary_erosion(mask, structure=np.ones((3, 3), bool),
                               iterations=config['spatial_block']['buffer'], border_value=0)
        parts.append(np.flatnonzero(eroded.ravel() & (labels.ravel() > 0)))
    train_pool, validation, test = parts
    assert_disjoint(*parts)
    assert_spatial_separation(labels.shape, parts, config['spatial_window'])
    flat = labels.ravel()
    rng = np.random.default_rng(seed)
    train = np.concatenate([rng.choice(train_pool[flat[train_pool] == c],
        min(config['train_cap_per_class'], np.sum(flat[train_pool] == c)), replace=False)
        for c in CLASS_IDS])
    rng.shuffle(train)
    if len(np.unique(flat[train])) < 2:
        raise ValueError('Row holdout has fewer than two fitting classes')
    return dict(train=train, train_pool=train_pool, validation=validation, test=test)


def fit_candidate(raw, split, labels, plan):
    """Fit feature scaling and SVC only on training; select using validation."""
    scaler = StandardScaler().fit(raw[split['train']])
    train = scaler.transform(raw[split['train']]).astype(np.float32)
    val = scaler.transform(raw[split['validation']]).astype(np.float32)
    audit, best = [], None
    for c, gamma in itertools.product(plan['svm_C'], plan['svm_gamma']):
        start = time.perf_counter()
        model = SVC(C=c, gamma=gamma, kernel='rbf', cache_size=256)
        model.fit(train, labels.ravel()[split['train']])
        score = float(f1_score(labels.ravel()[split['validation']], model.predict(val),
                              labels=CLASS_IDS, average='macro', zero_division=0))
        row = dict(C=c, gamma=gamma, validation_macro_f1=score,
                   fit_and_validation_seconds=time.perf_counter()-start)
        audit.append(row)
        if best is None or score > best[0]:
            best = (score, model, scaler, row)
    return best, audit


def score_test(raw, split, labels, best):
    predicted = np.concatenate([best[1].predict(best[2].transform(raw[ids]).astype(np.float32))
        for ids in np.array_split(split['test'], max(1, int(np.ceil(len(split['test'])/4096))))])
    truth = labels.ravel()[split['test']]
    cm = confusion_matrix(truth, predicted, labels=CLASS_IDS)
    return predicted.astype(np.int16), dict(
        accuracy=float(accuracy_score(truth, predicted)),
        macro_f1=float(f1_score(truth, predicted, labels=CLASS_IDS, average='macro', zero_division=0)),
        confusion_matrix=cm.tolist(), test_count=len(truth))


def mnf20_features(cube, labels, split, config, seed):
    factory = FeatureFactory(cube, labels, split, config, seed)
    rep = factory.build('E3', 20)
    flat = cube.reshape(-1, cube.shape[2])
    projected = np.concatenate([rep.transform(flat, ids) for ids in
        np.array_split(np.arange(len(flat)), max(1, int(np.ceil(len(flat)/4096))))])
    spatial = spatial_features(projected.reshape(*cube.shape[:2], 20), np.arange(20), 3)
    return projected, spatial, factory.noise_pairs


def fingerprint(config, plan):
    files = sorted((ROOT/'src').glob('*.py'))
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    import scipy, sklearn
    versions = dict(python=platform.python_version(), numpy=np.__version__,
                    scipy=scipy.__version__, sklearn=sklearn.__version__)
    data = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [ROOT/config['dataset']['cube_path'], ROOT/config['dataset']['labels_path']]}
    record = dict(config=config, plan=plan, sources=sources, data_sha256=data, versions=versions)
    record['fingerprint'] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return record


def save_result(directory, name, raw, split, labels, best, audit, extra):
    prediction, metrics = score_test(raw, split, labels, best)
    np.savez_compressed(directory/f'{name}_predictions.npz', indices=split['test'],
                        truth=labels.ravel()[split['test']], prediction=prediction)
    result = dict(**extra, **metrics, validation_macro_f1=best[0],
                  selected_parameters={k:best[3][k] for k in ('C','gamma')},
                  feature_count=raw.shape[1], split_digest=split_digest(split), candidates=audit)
    write_json(directory/f'{name}.json', result)
    print(f"{directory.name}/{name}: test macro-F1={100*metrics['macro_f1']:.3f}%", flush=True)


def run(root=ROOT, quick=False):
    config = json.loads((root/'config/config.json').read_text())
    plan = json.loads((root/'config/feedback.json').read_text())
    if quick:
        plan.update(seeds=[7], thresholds=[.9,.95,.99], mnf_protocols=['spatial_block'])
        plan['output_dir'] = 'results/feedback_demo'
    output = root/plan['output_dir']
    output.mkdir(parents=True, exist_ok=True)
    manifest = fingerprint(config, plan)
    if (output/'manifest.json').exists():
        saved = json.loads((output/'manifest.json').read_text())
        if saved['fingerprint'] != manifest['fingerprint']:
            raise ValueError('Incompatible feedback outputs: use a new output directory')
    else:
        write_json(output/'manifest.json', manifest)
    cube, labels, validation = load_scene(config['dataset'], root)
    write_json(output/'data_validation.json', validation)
    with threadpool_limits(limits=1):
        for protocol in ['spatial_block', 'pixel', 'row_holdout']:
            if protocol == 'pixel' and protocol not in plan['mnf_protocols']:
                continue
            for seed in plan['seeds']:
                directory = output/protocol/f'seed_{seed}'
                directory.mkdir(parents=True, exist_ok=True)
                split = row_split(labels, config, seed, plan['row_train_fraction'],
                                  plan['row_validation_block_fraction']) if protocol == 'row_holdout' else make_split(labels, config, seed, protocol)
                np.savez_compressed(directory/'split.npz', **split)
                write_json(directory/'coverage.json', {name:{str(c):int(np.sum(labels.ravel()[ids]==c))
                    for c in CLASS_IDS} for name,ids in split.items()})
                print(f'Start {protocol} seed {seed}', flush=True)
                if protocol == plan['sweep_protocol']:
                    for method in ['selected', 'selected_spatial']:
                        name = f'threshold_{method}'
                        if (directory/f'{name}.json').exists():
                            continue
                        curve, winner = [], None
                        for threshold in plan['thresholds']:
                            selector = FisherSelector(threshold).fit(cube.reshape(-1,cube.shape[2])[split['train']], labels.ravel()[split['train']])
                            bands = selector.selected_
                            raw = cube.reshape(-1,cube.shape[2])[:,bands] if method=='selected' else spatial_features(cube,bands,3)
                            best, audit = fit_candidate(raw,split,labels,plan)
                            entry = dict(threshold=threshold, band_count=len(bands), feature_count=raw.shape[1],
                                         validation_macro_f1=best[0], bands=[int(b) for b in bands], candidates=audit)
                            curve.append(entry)
                            write_json(directory/f'{name}_curve.json',curve)
                            print(f'  {method} tau={threshold}: {len(bands)} bands, validation F1={best[0]:.4f}',flush=True)
                            if winner is None or best[0] > winner[0][0]:
                                winner = (best, audit, entry)
                        best,audit,entry = winner
                        bands = np.array(entry['bands'])
                        raw = cube.reshape(-1,cube.shape[2])[:,bands] if method=='selected' else spatial_features(cube,bands,3)
                        save_result(directory,name,raw,split,labels,best,audit,dict(protocol=protocol,seed=seed,method=name,
                            selected_threshold=entry['threshold'], band_count=entry['band_count'], curve=curve))
                if protocol in plan['mnf_protocols']:
                    if not all((directory/f'{m}.json').exists() for m in ['mnf20','mnf20_spatial']):
                        spectral,spatial,pairs = mnf20_features(cube,labels,split,config,seed)
                        np.save(directory/'mnf_noise_pairs.npy',pairs)
                        for name,raw in [('mnf20',spectral),('mnf20_spatial',spatial)]:
                            if (directory/f'{name}.json').exists(): continue
                            best,audit = fit_candidate(raw,split,labels,plan)
                            save_result(directory,name,raw,split,labels,best,audit,dict(protocol=protocol,seed=seed,method=name))
                        del spectral,spatial
                if protocol == 'row_holdout':
                    name = 'selected_spatial_095'
                    if not (directory/f'{name}.json').exists():
                        selector = FisherSelector(.95).fit(cube.reshape(-1,cube.shape[2])[split['train']],labels.ravel()[split['train']])
                        raw = spatial_features(cube,selector.selected_,3)
                        best,audit = fit_candidate(raw,split,labels,plan)
                        save_result(directory,name,raw,split,labels,best,audit,dict(protocol=protocol,seed=seed,method=name,band_count=len(selector.selected_)))
    summarize(output)
    return output


def summarize(output):
    rows=[]
    for file in sorted(output.glob('*/seed_*/*.json')):
        entry=json.loads(file.read_text())
        if isinstance(entry,dict) and 'macro_f1' in entry:
            rows.append({k:v for k,v in entry.items() if k not in ['confusion_matrix','candidates','curve','selected_parameters']})
    frame=pd.DataFrame(rows)
    frame.to_csv(output/'per_seed.csv',index=False)
    summary=frame.groupby(['protocol','method']).agg(n=('seed','count'),macro_f1_mean=('macro_f1','mean'),
        macro_f1_sd=('macro_f1','std'),accuracy_mean=('accuracy','mean'),accuracy_sd=('accuracy','std'))
    summary.to_csv(output/'summary.csv')
    print(summary.to_string(),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick',action='store_true',help='One-seed demonstration; never replaces full-report evidence')
    args=parser.parse_args()
    run(quick=args.quick)
