"""Paired canonical-molecule cluster bootstrap of fixed E1 predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from recap.data.datasets import parse_datasets, parse_seeds
from recap.eval.metrics import score_metric

METHODS = ('residual_fixed', 'concat_fixed', 'stacking_fixed', 'residual_tuned')
RNG_SEED = 20261107


def canonical_groups(smiles, y, task):
    groups, invalid = {}, {}
    for i, value in enumerate(smiles):
        value = str(value)
        mol = Chem.MolFromSmiles(value)
        key = ('canonical', Chem.MolToSmiles(mol)) if mol is not None else ('invalid_exact', value)
        groups.setdefault(key, []).append(i)
        if mol is None:
            invalid[value] = invalid.get(value, 0) + 1
    rows = [np.asarray(v, dtype=int) for v in groups.values()]
    strata = {}
    mixed = 0
    for i, indices in enumerate(rows):
        labels = np.unique(y[indices])
        profile = 'all' if task != 'classification' else ('mixed' if len(labels) > 1 else f'all{int(labels[0])}')
        mixed += int(task == 'classification' and len(labels) > 1 and len(indices) > 1)
        strata.setdefault(profile, []).append(i)
    return rows, strata, dict(n_groups=len(rows), n_rows=len(y),
        duplicate_groups=sum(len(v) > 1 for v in rows), duplicate_rows=sum(len(v)-1 for v in rows),
        mixed_label_duplicate_groups=mixed, invalid_smiles_rows=sum(invalid.values()),
        invalid_exact_smiles=invalid, stratum_group_counts={k: len(v) for k, v in strata.items()})


def draw_rows(groups, strata, rng):
    chosen = [rng.choice(ids, size=len(ids), replace=True) for ids in strata.values()]
    return np.concatenate([groups[i] for ids in chosen for i in ids])


def scores(y, predictions, metric, indices):
    y = np.asarray(y, dtype=np.float64)  # Match E1 scoring; keep predictions unchanged.
    # Score each trained seed first; an ensemble of averaged predictions is a different estimand.
    return np.asarray([[score_metric(y[indices], p[indices], metric) for p in seed]
                       for seed in predictions])


def bootstrap(y, predictions, metric, groups, strata, resamples, rng):
    direction = -1 if metric == 'mae' else 1
    point_scores = scores(y, predictions, metric, np.arange(len(y)))
    point = direction * (point_scores[:, :1] - point_scores[:, 1:])
    replicates = np.empty((resamples, len(METHODS)-1))
    for b in range(resamples):
        # Exactly one draw shared by every method AND every seed.
        values = scores(y, predictions, metric, draw_rows(groups, strata, rng))
        replicates[b] = direction * (values[:, :1] - values[:, 1:]).mean(axis=0)
    if not np.isfinite(replicates).all() or not np.isfinite(point).all():
        raise ValueError('Undefined bootstrap metric; do not silently discard or redraw replicates')
    return point_scores, point, replicates


def load_endpoint(input_dir, dataset, seeds):
    reference = None
    predictions, source_files = [], []
    for seed in seeds:
        stem = input_dir / 'pairs' / f'{dataset}_seed{seed:03d}'
        if not stem.with_suffix('.complete.json').exists():
            raise ValueError(f'Missing completed E1 pair: {stem}')
        path = stem.with_suffix('.npz')
        with np.load(path, allow_pickle=False) as z:
            ids = list(zip(z['source'].astype(str), z['source_row_id'].tolist()))
            if len(set(ids)) != len(ids):
                raise ValueError(f'Duplicate source identifiers: {path}')
            if reference is None:
                reference = dict(ids=ids, y=z['y'].copy(), drug=z['drug'].astype(str),
                                 task=str(z['task']), metric=str(z['metric']))
            if set(ids) != set(reference['ids']):
                raise ValueError(f'Test membership differs across seeds: {path}')
            lookup = {key: i for i, key in enumerate(ids)}
            order = np.asarray([lookup[key] for key in reference['ids']])
            if (str(z['task']) != reference['task'] or str(z['metric']) != reference['metric'] or
                not np.array_equal(z['y'][order], reference['y']) or
                not np.array_equal(z['drug'][order].astype(str), reference['drug'])):
                raise ValueError(f'Test labels/SMILES/metric differ across seeds: {path}')
            pred = np.stack([z[f'pred__{m}'][order] for m in METHODS])
        table = pd.read_csv(stem.with_suffix('.csv'), float_precision='round_trip')
        for m, p in zip(METHODS, pred):
            expected = table.loc[table.variant == m, 'value']
            actual = score_metric(reference['y'].astype(np.float64), p, reference['metric'])
            if len(expected) != 1 or not np.isclose(actual, expected.iloc[0], atol=1e-12, rtol=0):
                raise ValueError(f'NPZ/table mismatch: {path} {m}')
        predictions.append(pred)
        source_files.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return reference, np.asarray(predictions), source_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', default='all')
    parser.add_argument('--seeds', default='1:6')
    parser.add_argument('--resamples', type=int, default=1000)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'Revision/phase_1/results/e1')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'Revision/phase_1/results/uncertainty')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    if list(seeds) != list(range(1, 6)) or args.resamples != 1000:
        parser.error('Frozen protocol requires --seeds 1:6 and --resamples 1000')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset in parse_datasets(args.datasets):
        start = time.time()
        ref, predictions, inputs = load_endpoint(args.input_dir, dataset, seeds)
        marker = args.output_dir / f'{dataset}.complete.json'
        if (args.resume and marker.exists() and
            (args.output_dir / f'{dataset}.csv').exists() and
            (args.output_dir / f'{dataset}.replicates.npz').exists()):
            old = json.loads(marker.read_text())
            if (old['inputs'] == inputs and old['rng_seed'] == RNG_SEED and
                old['resamples'] == args.resamples and
                old.get('protocol_version') == '2-float64-score-labels'):
                print(f'skip {dataset}', flush=True)
                continue
        marker.unlink(missing_ok=True)
        groups, strata, group_info = canonical_groups(ref['drug'], ref['y'], ref['task'])
        point_scores, point, replicates = bootstrap(ref['y'], predictions, ref['metric'], groups, strata,
                                                   args.resamples, np.random.default_rng(RNG_SEED))
        rows = []
        for j, right in enumerate(METHODS[1:]):
            lo, hi = np.percentile(replicates[:, j], [2.5, 97.5])
            rows.append(dict(dataset=dataset, task=ref['task'], metric=ref['metric'], left=METHODS[0],
                right=right, paired_mean=point[:, j].mean(), paired_seed_sd=point[:, j].std(ddof=1),
                ci_lower=lo, ci_upper=hi, n_seeds=len(seeds), resamples=args.resamples))
        pd.DataFrame(rows).to_csv(args.output_dir / f'{dataset}.csv', index=False)
        np.savez_compressed(args.output_dir / f'{dataset}.replicates.npz', replicates=replicates,
                            point_seed_scores=point_scores, point_seed_contrasts=point,
                            methods=np.asarray(METHODS), seeds=seeds)
        metadata = dict(dataset=dataset, seeds=list(seeds), rng_seed=RNG_SEED, rng='numpy.PCG64',
            resamples=args.resamples, inputs=inputs, grouping=group_info,
            protocol_version='2-float64-score-labels', score_label_dtype='float64', started_unix=start,
            finished_unix=time.time(), wall_seconds=time.time()-start,
            interval='95% percentile, linear quantiles; fixed trained models; descriptive, unadjusted')
        marker.write_text(json.dumps(metadata, indent=2))
        print(f'complete {dataset}: {len(groups)} canonical groups', flush=True)


if __name__ == '__main__':
    main()
