"""从 4 月单支烟原始 CSV 构建 bins_multi 缓存（B=35 或 B=120）。

输入：<RAW_DIR>/MMDD单支烟_N.csv
输出：<CACHE_DIR>/bins_multi/B{B}/MMDD.parquet
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT))

from src import bins_multi, config  # noqa: E402


def _build_one(args):
    date, B, raw_dir, cache_dir, force = args
    config.RAW_DIR = Path(raw_dir)
    config.MULTI_CACHE_DIR = Path(cache_dir) / "bins_multi"
    return bins_multi.build_day(date, bs=[B], force=force, verbose=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=35, help="bin 宽度（秒），支持 35 或 120")
    ap.add_argument("--raw-dir", default=os.environ.get("PRED_12_23_RAW_DIR", str(config.RAW_DIR)))
    ap.add_argument("--cache-dir", default=os.environ.get(
        "PRED_12_23_MULTI_CACHE_DIR", str(PKG_ROOT / "cache")))
    ap.add_argument("--dates", nargs="*", default=config.ALL_DATES)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    config.RAW_DIR = Path(args.raw_dir)
    config.MULTI_CACHE_DIR = Path(args.cache_dir) / "bins_multi"
    jobs = [(d, args.B, args.raw_dir, args.cache_dir, args.force) for d in args.dates]
    if args.workers <= 1:
        for j in jobs:
            _build_one(j)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_build_one, j) for j in jobs]
            for fut in as_completed(futs):
                print(fut.result(), flush=True)
    print(f"done B={args.B} cache at {config.MULTI_CACHE_DIR / ('B' + str(args.B))}")


if __name__ == "__main__":
    main()
