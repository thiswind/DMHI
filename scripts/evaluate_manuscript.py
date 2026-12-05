#!/usr/bin/env python3
"""Evaluate the dense frozen-manuscript reference on an explicitly fixed mask.

Input NPZ must contain the explicitly named X and native-observation-mask keys;
no field guessing or implicit all-observed assumption is made. A separate NPY
mask uses 1=held-out and must be a subset of native observations. Shapes must
match exactly. Values are evaluated in their stored units, without normalization.
Optional --checkpoint compares a trusted local legacy pickle on identical masks.
This small-data reference does not validate published tables or runtime claims.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from dmhi.method.manuscript import ManuscriptSettings, UnsupportedCase, impute_manuscript


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--x-key', required=True)
    parser.add_argument('--mask-key', required=True)
    parser.add_argument('--eval-mask', type=Path, required=True)
    parser.add_argument('--settings', type=Path, help='JSON object of ManuscriptSettings overrides')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, help='Evaluate the first N windows, never select by success')
    parser.add_argument('--checkpoint', type=Path, help='Optional trusted local legacy checkpoint.pkl')
    args = parser.parse_args()
    settings = ManuscriptSettings(**(json.loads(args.settings.read_text()) if args.settings else {}))
    with np.load(args.data, allow_pickle=False) as data:
        if args.x_key not in data or args.mask_key not in data:
            parser.error(f'required keys missing; actual keys: {data.files}')
        x = np.asarray(data[args.x_key])
        native = np.asarray(data[args.mask_key])
    heldout = np.load(args.eval_mask, allow_pickle=False)
    if x.shape != native.shape or x.shape != heldout.shape or x.ndim not in (2, 3):
        parser.error(f'exact matching 2D/3D shapes required: X={x.shape}, M={native.shape}, eval={heldout.shape}')
    if not np.all((native == 0) | (native == 1)) or not np.all((heldout == 0) | (heldout == 1)):
        parser.error('native and evaluation masks must be binary')
    native, heldout = native.astype(bool), heldout.astype(bool)
    if np.any(heldout & ~native):
        parser.error('evaluation mask includes entries without observed ground truth')
    if not np.isfinite(x[native]).all():
        parser.error('native observed values must be finite')
    if x.ndim == 2:
        x, native, heldout = x[None], native[None], heldout[None]
    if args.limit is not None:
        if args.limit < 1:
            parser.error('--limit must be positive')
        x, native, heldout = x[:args.limit], native[:args.limit], heldout[:args.limit]
    checkpoint = None
    checkpoint_error = None
    if args.checkpoint:
        try:
            from dmhi.method.pipeline import RiemannianImputer
            checkpoint = RiemannianImputer.load(str(args.checkpoint))
        except Exception as exc:
            checkpoint_error = f'{type(exc).__name__}: {exc}'
    report = {
        'implementation': 'dense frozen-manuscript reference',
        'claim_scope': 'small-data numerical check; not reproduction of old tables or complexity/runtime claims',
        'data': str(args.data.resolve()), 'data_sha256': sha256(args.data),
        'x_key': args.x_key, 'mask_key': args.mask_key,
        'eval_mask': str(args.eval_mask.resolve()), 'eval_mask_sha256': sha256(args.eval_mask),
        'shape_evaluated': list(x.shape), 'settings': asdict(settings),
        'software': {'python': platform.python_version(), 'numpy': np.__version__,
                     'scipy': scipy.__version__, 'platform': platform.platform()},
        'metric_units': 'stored input units; no implicit normalization',
        'methods': {},
    }
    if args.checkpoint:
        report['checkpoint'] = {'path': str(args.checkpoint.resolve()), 'sha256': sha256(args.checkpoint)}
    if checkpoint_error is not None:
        report['methods']['legacy_checkpoint'] = {
            'status': 'load_failed', 'reason': checkpoint_error,
            'failure_count': len(x), 'mae_all_requested_windows': None,
        }
    predictions = {}
    for name in (['manuscript', 'legacy_checkpoint'] if checkpoint is not None else ['manuscript']):
        windows = []
        errors = 0.0
        entries = 0
        successful = {}
        for index, (truth, obs, evaluation) in enumerate(zip(x, native, heldout)):
            mask = obs & ~evaluation
            incomplete = np.where(mask, truth, 0.0)
            start = time.perf_counter()
            row = {'index': index, 'n_eval': int(evaluation.sum())}
            try:
                if name == 'manuscript':
                    prediction, diagnostics = impute_manuscript(incomplete, mask, settings, return_diagnostics=True)
                    row['diagnostics'] = diagnostics
                else:
                    prediction = checkpoint.impute(incomplete[None], mask[None])[0]
                if prediction.shape != truth.shape or not np.isfinite(prediction).all():
                    raise ValueError('prediction shape/nonfinite failure')
                error_sum = float(np.abs(prediction[evaluation] - truth[evaluation]).sum())
                row.update(status='ok', absolute_error_sum=error_sum,
                           mae=error_sum / row['n_eval'] if row['n_eval'] else None,
                           observations_preserved=bool(np.array_equal(prediction[mask], truth[mask])))
                if not row['observations_preserved']:
                    raise ValueError('observed entries changed')
                errors += error_sum
                entries += row['n_eval']
                successful[index] = (error_sum, row['n_eval'])
            except UnsupportedCase as exc:
                row.update(status='unsupported', reason=str(exc))
            except Exception as exc:
                row.update(status='error', reason=f'{type(exc).__name__}: {exc}')
            row['seconds'] = time.perf_counter() - start
            windows.append(row)
        failures = sum(row['status'] != 'ok' for row in windows)
        report['methods'][name] = {
            'windows': windows, 'failure_count': failures,
            'unsupported_count': sum(row['status'] == 'unsupported' for row in windows),
            'n_eval_successful': entries,
            'mae_successful_windows_only': errors / entries if entries else None,
            'mae_all_requested_windows': errors / entries if entries and not failures else None,
            'mean_seconds_per_attempted_window': float(np.mean([row['seconds'] for row in windows])) if windows else None,
        }
        predictions[name] = successful
    if checkpoint is not None:
        common = sorted(set(predictions['manuscript']) & set(predictions['legacy_checkpoint']))
        report['paired_successful_window_indices'] = common
        report['paired_mae'] = {}
        for name, results in predictions.items():
            count = sum(results[i][1] for i in common)
            report['paired_mae'][name] = sum(results[i][0] for i in common) / count if count else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(args.output), 'methods': {
        name: {key: value for key, value in metrics.items() if key != 'windows'}
        for name, metrics in report['methods'].items()}}, indent=2))


if __name__ == '__main__':
    main()
