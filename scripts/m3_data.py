"""M3 data prep for multi-household datasets (no changes to data.py / M0-M2 outputs).

- UCI321 (LD2011_2014): 15-min -> hourly mean, window 2012-01-01 01:00 .. 2014-01-01 00:00 (17,544 h,
  identical to London LCL hourly), select 30 households by a fixed deterministic rule:
    eligible: zero_frac <= 0.02 and mean >= 0.1 kW
    rank: (zero_frac asc, |log10(mean / median_mean_eligible)| asc, id asc); take first 30
- London LCL: already processed in M0-3 (data/processed/london_lcl_hourly_40hh.parquet); only build a
  per-household stats table for M3.

Outputs:
  data/processed/uci321_hourly_30hh.parquet
  data/processed/uci321_selected_households.csv
  results/tables/m3_uci321_stats.csv
  results/tables/m3_london_stats.csv
"""
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

RAW321 = D.RAW / "uci321" / "electricityloaddiagrams20112014.zip"
WIN_START = "2012-01-01 01:00:00"
WIN_END = "2014-01-01 00:00:00"
N_PICK = 30
MAX_ZERO_FRAC = 0.02
MIN_MEAN = 0.1


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stage_uci321():
    t0 = time.time()
    log(f"UCI321: reading {RAW321.name} ...")
    with zipfile.ZipFile(RAW321) as z:
        with z.open("LD2011_2014.txt") as f:
            df = pd.read_csv(f, sep=";", decimal=",", index_col=0, parse_dates=True)
    log(f"UCI321 raw: {df.shape[0]} rows x {df.shape[1]} cols, {df.index[0]} -> {df.index[-1]}")
    h = df.resample("1h").mean()
    w = h.loc[WIN_START:WIN_END]
    log(f"UCI321 hourly window: {w.shape[0]} h x {w.shape[1]} hh, {w.index[0]} -> {w.index[-1]}")
    stats = pd.DataFrame({
        "MT_id": w.columns,
        "mean_kw": w.mean().to_numpy(),
        "std_kw": w.std().to_numpy(),
        "q50_kw": w.quantile(0.5).to_numpy(),
        "zero_frac": (w == 0).mean().to_numpy(),
        "nan_frac": w.isna().mean().to_numpy(),
    })
    elig = stats[(stats["zero_frac"] <= MAX_ZERO_FRAC) & (stats["mean_kw"] >= MIN_MEAN) & (stats["nan_frac"] == 0)].copy()
    target = float(elig["mean_kw"].median())
    elig["rank_dist"] = np.abs(np.log10(elig["mean_kw"].to_numpy() / target))
    elig = elig.sort_values(["zero_frac", "rank_dist", "MT_id"]).reset_index(drop=True)
    picked = elig.head(N_PICK).copy()
    picked.insert(0, "pick_rank", np.arange(1, len(picked) + 1))
    picked.to_csv(D.PROC / "uci321_selected_households.csv", index=False)
    out = w[picked["MT_id"].tolist()].astype("float32")
    out.index.name = "timestamp"
    out.to_parquet(D.PROC / "uci321_hourly_30hh.parquet")
    stats["eligible"] = stats["MT_id"].isin(elig["MT_id"]).astype(int)
    stats["picked"] = stats["MT_id"].isin(picked["MT_id"]).astype(int)
    stats.to_csv(D.TAB / "m3_uci321_stats.csv", index=False)
    log(f"UCI321 eligible={len(elig)}, median_mean_eligible={target:.2f} kW, picked={len(picked)}")
    log(f"  picked mean_kw: min/median/max = {picked['mean_kw'].min():.2f}/{picked['mean_kw'].median():.2f}/{picked['mean_kw'].max():.2f}")
    log(f"  picked zero_frac max = {picked['zero_frac'].max():.5f}")
    log(f"UCI321 done in {time.time() - t0:.1f}s")


def stage_london():
    p = D.PROC / "london_lcl_hourly_40hh.parquet"
    df = pd.read_parquet(p)
    stats = pd.DataFrame({
        "LCLid": df.columns,
        "mean_kwh_h": df.mean().to_numpy(),
        "std_kwh_h": df.std().to_numpy(),
        "q50_kwh_h": df.quantile(0.5).to_numpy(),
        "zero_frac": (df == 0).mean().to_numpy(),
        "nan_frac": df.isna().mean().to_numpy(),
    })
    stats.to_csv(D.TAB / "m3_london_stats.csv", index=False)
    log(f"London: {df.shape[0]} h x {df.shape[1]} hh, {df.index[0]} -> {df.index[-1]}; "
        f"mean range {stats['mean_kwh_h'].min():.3f}..{stats['mean_kwh_h'].max():.3f} kWh/h, "
        f"nan rows={int(df.isna().any(axis=1).sum())}")


if __name__ == "__main__":
    stage_uci321()
    stage_london()
