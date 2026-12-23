"""按版本目录中 targets/<target>/bundle.json 复现 B=35（v6.0）或 B=120（v7.0）模型。

用法：
  python scripts/retrain.py --version b35  --cache-dir /path/to/cache --output-dir outputs/b35_repro
  python scripts/retrain.py --version b120 --cache-dir /path/to/cache --output-dir outputs/b120_repro

流程与 pred_12.23 对应版本最终阶段一致：
1) 读取 <version>/targets/<target>/bundle.json 固定的 B/l/H/ar_p/params/fixed_epochs/seeds/feature_cols；
2) 加载 cache/bins_multi/B{B} 缓存（不存在先用 scripts/build_cache.py 构建）；
3) TUNE_DAYS 16 天重训 seeds，计算 AR(p) 基线与标准化参数；
4) test（0422-0424）只评估一次，输出权重与指标，并与 <version>/targets/<target>/metrics.json 核对。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT))

from src import bins_multi, config, metrics  # noqa: E402
from src.feature_engineering import FeatureWindow  # noqa: E402
from src.fine_search import TUNE_DAYS  # noqa: E402
from src.lstm import SeqDataset, evaluate, train_model  # noqa: E402

TARGETS = ['draw_resistance', 'draw_resistance_std', 'pass_rate',
           'seal_leak', 'ventilation', 'weight']


def write_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str),
                 encoding='utf-8')


def _bootstrap_ci(y, p, seg, n_boot=1000, seed=42):
    ids, sse, sst = metrics._segment_sums(y, p, seg)
    if len(ids) < 2:
        return [float('nan'), float('nan')]
    rng = np.random.default_rng(seed)
    vals = []
    n = len(ids)
    for _ in range(n_boot):
        pick = rng.integers(0, n, size=n)
        vals.append(1 - sse[pick].sum() / sst[pick].sum())
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def _ar_fit(win, p: int, tr: np.ndarray) -> np.ndarray:
    lags = win.lags
    X = np.column_stack([lags[:, :p], np.ones(len(lags))])
    Xtr = X[tr]
    ok = np.isfinite(Xtr).all(axis=1)
    coef, *_ = np.linalg.lstsq(Xtr[ok], win.y[tr][ok], rcond=None)
    return coef


def run_target(target: str, args) -> dict:
    t0 = time.time()
    version_dir = args.package_dir / args.version
    tdir = version_dir / 'targets' / target
    bundle = json.loads((tdir / 'bundle.json').read_text(encoding='utf-8'))
    expected = json.loads((tdir / 'metrics.json').read_text(encoding='utf-8'))
    B, H, l, p = int(bundle['B']), int(bundle['H']), int(bundle['l']), int(bundle['ar_p'])
    params = dict(bundle['params'])
    feature_cols = list(bundle['feature_cols'])
    fixed_epochs = int(bundle['fixed_epochs'])
    seeds = [42] if args.smoke else list(bundle['seeds'])

    load_dates = list(TUNE_DAYS) if args.smoke else list(config.ALL_DATES)
    df_all = bins_multi.load(B, load_dates)
    win = FeatureWindow(df_all, target, B, l, H, feature_cols=feature_cols)
    tr = win.ends['tune_all']
    inner = win.ends['f1_val']
    eval_idx = inner if args.smoke else win.ends['test']
    y, seg, dates = win.y, win.seg, win.dates

    Xraw = win.Xraw
    mu = np.nanmean(Xraw[tr], axis=0)
    sd = np.nanstd(Xraw[tr], axis=0)
    mu[~np.isfinite(mu)] = 0.0
    sd[~np.isfinite(sd) | (sd < 1e-9)] = 1.0
    saved_mu = np.load(tdir / 'scaler.npz')['mu']
    saved_sd = np.load(tdir / 'scaler.npz')['sd']
    X = np.where(np.isfinite(Xraw), (Xraw - mu) / sd, 0.0).astype(np.float32)
    base = win.ar_base_all(p)
    ar_coef = _ar_fit(win, p, tr)
    saved_ar = np.load(tdir / 'ar_coef.npz')['coef']
    y_mu = float(np.nanmean(y[tr] - base[tr]))
    y_sd = float(np.nanstd(y[tr] - base[tr])) or 1.0
    clip = float(params.get('residual_clip_sigma', 5.0))

    tr_ds = SeqDataset(X, y, base, tr, l, True, y_mu, y_sd, clip)
    va_ds = SeqDataset(X, y, base, inner, l, True, y_mu, y_sd, clip)
    ev_ds = SeqDataset(X, y, base, eval_idx, l, True, y_mu, y_sd, clip)
    tparams = dict(hidden=params['hidden'], layers=params['layers'],
                   dropout=params['dropout'], lr=params['lr'],
                   weight_decay=params['weight_decay'],
                   batch_size=params['batch_size'], loss=params.get('loss', 'mse'),
                   lr_gamma=params.get('lr_gamma', config.LR_GAMMA))
    epochs = 1 if args.smoke else fixed_epochs

    out_dir = args.output_dir / target
    if not args.smoke:
        out_dir.mkdir(parents=True, exist_ok=True)
    preds, seed_rows = [], {}
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model, best_score, hist = train_model(
            tr_ds, va_ds, y, base, seg, tparams,
            epochs=epochs, patience=999, verbose=False)
        _, pt, idx = evaluate(model, ev_ds, y, base, seg)
        preds.append(pt)
        seed_rows[str(seed)] = float(metrics.summarize(
            y[idx], pt, seg[idx], dates[idx])['seg_micro_r2'])
        if not args.smoke:
            torch.save({
                'state_dict': model.state_dict(), 'seed': seed,
                'params': tparams, 'ar_p': p, 'B': B, 'H': H, 'l': l,
                'feature_cols': feature_cols, 'y_mu': y_mu, 'y_sd': y_sd,
                'standardize_mu': mu, 'standardize_sd': sd,
                'ar_coef': ar_coef, 'target': target,
                'target_definition': bundle['target_definition'],
                'fixed_epochs': fixed_epochs, 'version': bundle['version'],
            }, out_dir / f'model_seed{seed}.pt')
    pred = np.mean(preds, axis=0)
    mt = metrics.summarize(y[idx], pred, seg[idx], dates[idx])
    ci = _bootstrap_ci(y[idx], pred, seg[idx])
    repro = {
        'target': target, 'version': args.version, 'smoke': args.smoke,
        'B': B, 'H': H, 'l': l, 'ar_p': p,
        'feature_count': len(feature_cols), 'fixed_epochs': fixed_epochs,
        'seeds': seed_rows,
        'test_metric': float(mt['seg_micro_r2']),
        'test_metric_ci': ci,
        'expected_test_metric': expected.get('test', {}).get('seg_micro_r2'),
        'max_abs_diff_scaler_mu': float(np.max(np.abs(mu - saved_mu))),
        'max_abs_diff_scaler_sd': float(np.max(np.abs(sd - saved_sd))),
        'max_abs_diff_ar_coef': float(np.max(np.abs(ar_coef - saved_ar))),
        'seconds': round(time.time() - t0, 1),
    }
    if args.smoke:
        print(f"[smoke] {args.version}/{target}: val_r2={repro['test_metric']:.4f} "
              f"scaler_diff={repro['max_abs_diff_scaler_mu']:.2e}/"
              f"{repro['max_abs_diff_scaler_sd']:.2e} "
              f"ar_diff={repro['max_abs_diff_ar_coef']:.2e}", flush=True)
        return repro
    write_json(out_dir / 'repro_metrics.json', repro)
    return repro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', choices=['b35', 'b120'], default='b35')
    ap.add_argument('--package-dir', default=str(PKG_ROOT))
    ap.add_argument('--cache-dir', default=os.environ.get(
        'PRED_12_23_MULTI_CACHE_DIR', str(PKG_ROOT / 'cache')))
    ap.add_argument('--output-dir', default=None)
    ap.add_argument('--targets', nargs='*', default=None)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    args.package_dir = Path(args.package_dir)
    args.cache_dir = Path(args.cache_dir)
    config.MULTI_CACHE_DIR = args.cache_dir / 'bins_multi'
    if args.output_dir is None:
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.output_dir = args.package_dir / 'outputs' / f'{args.version}_repro_{ts}'
    args.output_dir = Path(args.output_dir)
    targets = args.targets or TARGETS
    res = {t: run_target(t, args) for t in targets}
    if not args.smoke:
        write_json(args.output_dir / 'repro_summary.json', res)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
