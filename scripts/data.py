"""M0-3: data preprocessing, window construction, motivation figure, calibration-block feasibility.

Datasets:
  D1 UCI235 (single household, 1-min -> 1h / 30min)
  D3 London LCL (half-hourly, 40 households sampled by a fixed deterministic rule)

Outputs:
  data/processed/uci235_hourly.csv, uci235_30min.csv
  data/processed/london_lcl_halfhourly_40hh.parquet, london_lcl_hourly_40hh.parquet
  data/processed/london_lcl_selected_households.csv
  data/processed/m0_preprocess_meta.json
  results/tables/m0_data_stats.csv
  results/tables/m0_calibration_feasibility_uci235.csv
  results/tables/m0_calibration_feasibility_london.csv
  results/figures/fig_m0_uci235_data.png
  results/figures/fig_m0_motivation_uci235.png
  results/figures/fig_m0_london_selected.png

Usage:  python data.py --stage {uci235,london,feasibility,figures,all}
"""
import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import zipfile_deflate64  # noqa: F401  registers Deflate64 (compress_type=9)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sysutil import govern

ROOT = Path(r"D:\trae-workspace\projects\ajse-selective-forecasting")
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
LOG = ROOT / "logs"
for _p in (PROC, TAB, FIG, LOG):
    _p.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Frozen configuration for M0-3 (all rules that matter are constants here)
# ----------------------------------------------------------------------------
CFG = dict(
    L_hourly=168,                 # context length (7 days, hourly)
    horizons=[1, 24],             # short-range 1h and day-ahead 24h
    train_ratio=0.65, cal_ratio=0.15, test_ratio=0.20,
    eps_floor_kw=0.05,            # denominator floor for window nMAE
    tau=0.10, tau_grid=[0.05, 0.10, 0.15],
    impute_limit_hours=3,         # linear interpolation limit after resampling
    block_lens=["12h", "24h"],
    cal_ratios_feas=[0.15, 0.20, 0.25],
    n_min_total_grid=[80, 100, 150, 200],
    n_min=30, m_grid=30, q_lo=0.05, q_hi=0.95,
    ridge_alpha=10.0,
    london=dict(
        n_households=40,
        win_start="2012-01-01 00:30:00",
        win_end="2014-01-01 00:00:00",   # inclusive -> 731 days, 35088 half-hours
        max_missing=0.01,
        min_positive_frac=0.5,
        max_store_eligible=6000,
    ),
)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================================
# 1. UCI235
# ============================================================================
def load_uci235_raw():
    zpath = RAW / "uci235" / "household_power_consumption.zip"
    with zipfile.ZipFile(zpath) as z, z.open("household_power_consumption.txt") as f:
        df = pd.read_csv(
            f, sep=";", na_values=["?"],
            usecols=["Date", "Time", "Global_active_power"],
            dtype={"Date": str, "Time": str, "Global_active_power": "float64"},
        )
    idx = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    s = pd.Series(df["Global_active_power"].to_numpy(), index=pd.DatetimeIndex(idx), name="gap_kw")
    s = s.sort_index()
    stats = dict(
        raw_rows=int(len(s)),
        raw_nan=int(s.isna().sum()),
        raw_nan_rate=float(s.isna().mean()),
        raw_start=str(s.index.min()),
        raw_end=str(s.index.max()),
        raw_dup_index=int(s.index.duplicated().sum()),
    )
    return s, stats


def resample_uci235(s, freq, minutes_per_bin, impute_limit_steps):
    """Resample 1-min kW series -> mean per bin; impute short internal gaps; return frame + stats."""
    r = s.resample(freq)
    mean = r.mean()
    cnt = r.count()
    full = (cnt >= minutes_per_bin).to_numpy()
    first = int(np.argmax(full))
    last = len(full) - 1 - int(np.argmax(full[::-1]))
    mean = mean.iloc[first:last + 1]
    cnt = cnt.iloc[first:last + 1]
    y_raw = mean.to_numpy(dtype=np.float64)
    is_nan = np.isnan(y_raw)
    ser = pd.Series(y_raw, index=mean.index)
    filled = ser.interpolate(method="time", limit=impute_limit_steps, limit_area="inside")
    y = filled.to_numpy(dtype=np.float64)
    imputed = is_nan & ~np.isnan(y)
    gap = np.isnan(y)
    out = pd.DataFrame({
        "timestamp": mean.index,
        "y": y,
        "y_raw": y_raw,
        "n_minutes": cnt.to_numpy(),
        "imputed": imputed.astype(np.int8),
        "gap": gap.astype(np.int8),
    })
    stats = dict(
        bins=int(len(out)),
        start=str(mean.index.min()),
        end=str(mean.index.max()),
        nan_bins=int(is_nan.sum()),
        nan_bin_rate=float(is_nan.mean()),
        imputed_bins=int(imputed.sum()),
        remaining_gap_bins=int(gap.sum()),
        partial_bins_internal=int(((cnt.to_numpy() > 0) & (cnt.to_numpy() < minutes_per_bin)).sum()),
    )
    return out, stats


def split_bounds(n, cal_ratio, test_ratio=0.20):
    n_test = int(round(n * test_ratio))
    n_cal = int(round(n * cal_ratio))
    test_start = n - n_test
    cal_start = test_start - n_cal
    return {"train": (0, cal_start), "cal": (cal_start, test_start), "test": (test_start, n)}


def build_windows(y, L, H, t_start, t_end, stride):
    """Sliding windows: origin t uses y[t-L+1..t] to predict y[t+1..t+H]; drops windows touching NaN."""
    origins = np.arange(max(t_start, L - 1), t_end - H, stride, dtype=np.int64)
    X = np.empty((len(origins), L), dtype=np.float32)
    Y = np.empty((len(origins), H), dtype=np.float32)
    ok = np.zeros(len(origins), dtype=bool)
    for i, t in enumerate(origins):
        a = y[t - L + 1:t + 1]
        b = y[t + 1:t + H + 1]
        if np.isnan(a).any() or np.isnan(b).any():
            continue
        X[i] = a
        Y[i] = b
        ok[i] = True
    return X[ok], Y[ok], origins[ok]


def window_nmae(X, Y, Yhat, eps_floor):
    denom = np.maximum(X[:, -24:].mean(axis=1), eps_floor)
    return np.abs(Yhat - Y).mean(axis=1) / denom, denom


def ridge_fit_predict(Xtr, Ytr, Xte, alpha):
    mu = float(Xtr.mean())
    sd = float(Xtr.std())
    Xn = (Xtr - mu) / sd
    Yn = (Ytr - mu) / sd
    Xa = np.hstack([Xn, np.ones((len(Xn), 1), dtype=Xn.dtype)])
    A = Xa.T @ Xa
    A[-1, -1] += 1e-6
    A[:-1, :-1] += alpha * np.eye(A.shape[0] - 1)
    W = np.linalg.solve(A, Xa.T @ Yn)
    Xe = np.hstack([(Xte - mu) / sd, np.ones((len(Xte), 1), dtype=Xte.dtype)])
    Yhat = (Xe @ W) * sd + mu
    return Yhat, dict(mu=mu, sd=sd, alpha=alpha)


def vol_score(X, eps_floor):
    """Ex-ante difficulty proxy: std of last 24h / max(mean of last 24h, eps)."""
    last = X[:, -24:]
    return last.std(axis=1) / np.maximum(last.mean(axis=1), eps_floor)


def stage_uci235():
    log("UCI235: loading raw 1-min data ...")
    s, raw_stats = load_uci235_raw()
    log(f"UCI235 raw: rows={raw_stats['raw_rows']}, nan={raw_stats['raw_nan']} "
        f"({raw_stats['raw_nan_rate']:.4%}), span {raw_stats['raw_start']} -> {raw_stats['raw_end']}")

    hourly, h_stats = resample_uci235(s, "1h", 60, CFG["impute_limit_hours"])
    half, hh_stats = resample_uci235(s, "30min", 30, CFG["impute_limit_hours"] * 2)
    hourly.to_csv(PROC / "uci235_hourly.csv", index=False)
    half.to_csv(PROC / "uci235_30min.csv", index=False)
    log(f"UCI235 hourly: bins={h_stats['bins']}, nan_bins={h_stats['nan_bins']} ({h_stats['nan_bin_rate']:.4%}), "
        f"imputed={h_stats['imputed_bins']}, remaining_gap={h_stats['remaining_gap_bins']}, "
        f"partial_internal={h_stats['partial_bins_internal']}")
    log(f"UCI235 30min:  bins={hh_stats['bins']}, nan_bins={hh_stats['nan_bins']} ({hh_stats['nan_bin_rate']:.4%}), "
        f"imputed={hh_stats['imputed_bins']}, remaining_gap={hh_stats['remaining_gap_bins']}")

    y = hourly["y"].to_numpy(dtype=np.float64)
    ts = pd.DatetimeIndex(hourly["timestamp"])
    n = len(y)
    bounds = split_bounds(n, CFG["cal_ratio"], CFG["test_ratio"])
    log(f"UCI235 split (65/15/20 of {n} hours): {bounds}")

    # ---- window counts & sanity check per horizon ----
    win_rows = []
    cache = {}
    for H in CFG["horizons"]:
        for split in ("train", "cal", "test"):
            a, b = bounds[split]
            stride = 1 if split == "train" else H
            X, Y, org = build_windows(y, CFG["L_hourly"], H, a, b, stride)
            cache[(H, split)] = (X, Y, org)
            win_rows.append(dict(
                dataset="UCI235", H=H, split=split, stride=stride,
                t_first=str(ts[org[0]]) if len(org) else "", t_last=str(ts[org[-1]]) if len(org) else "",
                n_windows=int(len(org)),
            ))
            log(f"  H={H} {split}: {len(org)} windows, first={ts[org[0]]}, last={ts[org[-1]]}")
    pd.DataFrame(win_rows).to_csv(TAB / "m0_uci235_windows.csv", index=False)

    # ---- quick ridge baseline for the motivation figure (H=1 and H=24) ----
    mot = {}
    for H in CFG["horizons"]:
        Xtr, Ytr, _ = cache[(H, "train")]
        Yhat_tr, scaler = ridge_fit_predict(Xtr, Ytr, Xtr, CFG["ridge_alpha"])
        e_tr, _ = window_nmae(Xtr, Ytr, Yhat_tr, CFG["eps_floor_kw"])
        # cal+test used for the descriptive motivation figure (post-training period)
        Xc, Yc, oc = cache[(H, "cal")]
        Xt, Yt, ot = cache[(H, "test")]
        Xct = np.vstack([Xc, Xt]); Yct = np.vstack([Yc, Yt]); oct_ = np.concatenate([oc, ot])
        Yhat, _ = ridge_fit_predict(Xtr, Ytr, Xct, CFG["ridge_alpha"])
        e_ct, denom = window_nmae(Xct, Yct, Yhat, CFG["eps_floor_kw"])
        Yhat_t, _ = ridge_fit_predict(Xtr, Ytr, Xt, CFG["ridge_alpha"])
        e_test, _ = window_nmae(Xt, Yt, Yhat_t, CFG["eps_floor_kw"])
        mot[H] = dict(e_train=e_tr, e_ct=e_ct, e_test=e_test, origins_ct=oct_, origins_test=ot,
                      scaler=scaler)
        log(f"  ridge H={H}: train nMAE mean={e_tr.mean():.4f} | test nMAE mean={e_test.mean():.4f}, "
            f"risk@tau0.10 test={np.mean(e_test > CFG['tau']):.4f}")
    # persist window errors (cal+test combined, and test only) for figures
    np.savez_compressed(
        PROC / "uci235_ridge_cache.npz",
        H1_e_ct=mot[1]["e_ct"], H1_origins_ct=mot[1]["origins_ct"],
        H1_e_test=mot[1]["e_test"], H1_origins_test=mot[1]["origins_test"],
        H24_e_ct=mot[24]["e_ct"], H24_origins_ct=mot[24]["origins_ct"],
        H24_e_test=mot[24]["e_test"], H24_origins_test=mot[24]["origins_test"],
    )

    # ---- stats table ----
    rows = [
        dict(dataset="UCI235", item="raw", key="rows", value=raw_stats["raw_rows"]),
        dict(dataset="UCI235", item="raw", key="nan_rate", value=raw_stats["raw_nan_rate"]),
        dict(dataset="UCI235", item="raw", key="start", value=raw_stats["raw_start"]),
        dict(dataset="UCI235", item="raw", key="end", value=raw_stats["raw_end"]),
        dict(dataset="UCI235", item="hourly", key="bins", value=h_stats["bins"]),
        dict(dataset="UCI235", item="hourly", key="nan_bins", value=h_stats["nan_bins"]),
        dict(dataset="UCI235", item="hourly", key="nan_bin_rate", value=h_stats["nan_bin_rate"]),
        dict(dataset="UCI235", item="hourly", key="imputed_bins", value=h_stats["imputed_bins"]),
        dict(dataset="UCI235", item="hourly", key="remaining_gap_bins", value=h_stats["remaining_gap_bins"]),
        dict(dataset="UCI235", item="hourly", key="mean_kw", value=float(np.nanmean(y))),
        dict(dataset="UCI235", item="hourly", key="std_kw", value=float(np.nanstd(y))),
        dict(dataset="UCI235", item="hourly", key="q05_kw", value=float(np.nanquantile(y, 0.05))),
        dict(dataset="UCI235", item="hourly", key="q50_kw", value=float(np.nanquantile(y, 0.50))),
        dict(dataset="UCI235", item="hourly", key="q95_kw", value=float(np.nanquantile(y, 0.95))),
        dict(dataset="UCI235", item="30min", key="bins", value=hh_stats["bins"]),
        dict(dataset="UCI235", item="30min", key="nan_bin_rate", value=hh_stats["nan_bin_rate"]),
        dict(dataset="UCI235", item="30min", key="imputed_bins", value=hh_stats["imputed_bins"]),
        dict(dataset="UCI235", item="30min", key="remaining_gap_bins", value=hh_stats["remaining_gap_bins"]),
    ]
    for k, (a, b) in bounds.items():
        rows.append(dict(dataset="UCI235", item="split", key=f"{k}_start", value=str(ts[a])))
        rows.append(dict(dataset="UCI235", item="split", key=f"{k}_end", value=str(ts[b - 1])))
        rows.append(dict(dataset="UCI235", item="split", key=f"{k}_hours", value=int(b - a)))
    pd.DataFrame(rows).to_csv(TAB / "m0_uci235_stats.csv", index=False)

    meta = dict(cfg=CFG, uci235=dict(raw=raw_stats, hourly=h_stats, half_hourly=hh_stats, bounds=bounds))
    (PROC / "m0_preprocess_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log("UCI235 stage done.")
    return hourly, bounds, mot


# ============================================================================
# 2. London LCL: single streaming pass, fixed household selection rule
# ============================================================================
def stage_london():
    lc = CFG["london"]
    zpath = RAW / "london_lcl" / "LCL-FullData.zip"
    t0 = pd.Timestamp(lc["win_start"])
    t1 = pd.Timestamp(lc["win_end"])
    n_slots = int((t1 - t0).total_seconds() // 1800) + 1  # 35088 half-hour stamps (731 days)
    # date cache -> day offset
    days = pd.date_range(t0.normalize(), t1.normalize(), freq="D")
    date2day = {d.strftime("%Y-%m-%d").encode(): i for i, d in enumerate(days)}
    slot_cache = {}
    for k in range(48):
        hh = k // 2
        mm = 30 if k % 2 == 0 else 0
        slot_cache[f"{hh:02d}:{mm:02d}".encode()] = k

    log(f"London: streaming {zpath.name} (single pass), window {t0} -> {t1}, slots={n_slots}")
    z = zipfile.ZipFile(zpath)
    f = z.open("CC_LCL-FullData.csv")
    header = f.readline()
    assert b"LCLid" in header and b"KWH" in header, header

    eligible = {}
    seen_households = 0
    total_rows = 0
    reappear = 0
    finished = set()
    cur_id = None
    nan_val = float("nan")
    d2, sc, ns = date2day, slot_cache, n_slots
    n_days = int(round((t1 - t0).total_seconds() / 86400))

    def finalize(lid, buf, n_rows, n_null, n_zero, n_pos, n_dup):
        nonlocal seen_households
        seen_households += 1
        arr = np.asarray(buf, dtype=np.float32)
        n_nan = int(np.isnan(arr).sum())  # includes slots with no row at all and 'Null' values
        miss = n_nan / ns
        if miss <= lc["max_missing"] and (n_pos / ns) >= lc["min_positive_frac"] and n_nan < ns:
            if len(eligible) < lc["max_store_eligible"]:
                eligible[lid.decode()] = dict(arr=arr, n_nan=n_nan, n_rows=n_rows, n_zero=n_zero,
                                              n_pos=n_pos, n_dup=n_dup, n_null=n_null)

    tstart = time.time()
    for line in f:
        total_rows += 1
        p = line.split(b",", 3)
        if len(p) < 4:
            continue
        lid = p[0]
        if lid != cur_id:
            if cur_id is not None:
                finalize(cur_id, cur, cur_rows, cur_null, cur_zero, cur_pos, cur_dup)
                finished.add(cur_id)
            if lid in finished:
                reappear += 1
            cur_id = lid
            cur = [nan_val] * ns
            cur_rows = 0; cur_null = 0; cur_zero = 0; cur_pos = 0; cur_dup = 0
        cur_rows += 1
        # datetime "YYYY-MM-DD HH:MM:SS.ffffff": bytes 0:10 date, 11:16 HH:MM
        dt = p[2]
        day = d2.get(dt[:10])
        if day is None:
            continue
        sl = sc.get(dt[11:16])
        if sl is None:
            continue
        # slot 0 of a calendar day is the 00:00 stamp = end of the previous day's last half-hour
        idx = day * 48 + sl - 1
        if idx < 0 or idx >= ns:
            continue
        try:
            val = float(p[3])
        except ValueError:  # missing value marker in LCL is the string "Null"
            cur_null += 1
            continue
        old = cur[idx]
        if old == old:
            cur_dup += 1
        else:
            if val == 0.0:
                cur_zero += 1
            elif val > 0.0:
                cur_pos += 1
        cur[idx] = val
        if total_rows % 20_000_000 == 0:
            log(f"  ... {total_rows/1e6:.0f}M rows, households seen={seen_households}, "
                f"eligible={len(eligible)}, elapsed={time.time()-tstart:.0f}s")
    if cur_id is not None:
        finalize(cur_id, cur, cur_rows, cur_null, cur_zero, cur_pos, cur_dup)
    f.close(); z.close()
    log(f"London pass done: rows={total_rows}, households={seen_households}, eligible={len(eligible)}, "
        f"reappear_after_finish={reappear}, elapsed={time.time()-tstart:.0f}s")

    # rank deterministically: missing rate asc, zero frac asc, LCLid asc
    cand = []
    for lid, d in eligible.items():
        miss = d["n_nan"] / n_slots
        zero_frac = d["n_zero"] / n_slots
        cand.append((miss, zero_frac, lid))
    cand.sort()
    n_pick = min(lc["n_households"], len(cand))
    picked = cand[:n_pick]
    log(f"London selected {n_pick} households (rule: missing<={lc['max_missing']:.1%}, "
        f"positive>={lc['min_positive_frac']:.0%}, rank by missing asc, zero asc, ID asc)")
    log(f"  missing-rate of selected: min={picked[0][0]:.5f}, max={picked[-1][0]:.5f}")

    idx_ts = pd.date_range(t0, t1, freq="30min")
    cols = {lid: eligible[lid]["arr"] for _, _, lid in picked}
    hh_df = pd.DataFrame(cols, index=idx_ts)
    hh_df.index.name = "timestamp"
    # hourly: mean of consecutive half-hour slots (pairs (2k,2k+1) -> hour k)
    arr = hh_df.to_numpy(dtype=np.float32)
    n_h = arr.shape[0] // 2
    hourly_arr = arr[:n_h * 2].reshape(n_h, 2, arr.shape[1]).mean(axis=1)
    hourly_ts = idx_ts[1::2]  # end timestamp of each hour (01:00, 02:00, ...)
    hourly_df = pd.DataFrame(hourly_arr, index=hourly_ts, columns=hh_df.columns)
    hourly_df.index.name = "timestamp"
    hh_df.to_parquet(PROC / "london_lcl_halfhourly_40hh.parquet")
    hourly_df.to_parquet(PROC / "london_lcl_hourly_40hh.parquet")

    sel_rows = []
    for miss, zf, lid in picked:
        d = eligible[lid]
        v = d["arr"]
        sel_rows.append(dict(LCLid=lid, n_slots=n_slots, n_nan=int(d["n_nan"]), missing_rate=float(miss),
                             zero_frac=float(zf), mean_kwh_hh=float(np.nanmean(v)),
                             std_kwh_hh=float(np.nanstd(v)),
                             q50=float(np.nanquantile(v, 0.5)), q95=float(np.nanquantile(v, 0.95))))
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(PROC / "london_lcl_selected_households.csv", index=False)

    rows = [
        dict(dataset="London_LCL", item="raw", key="rows_scanned", value=total_rows),
        dict(dataset="London_LCL", item="raw", key="households_total", value=seen_households),
        dict(dataset="London_LCL", item="raw", key="households_eligible", value=len(eligible)),
        dict(dataset="London_LCL", item="raw", key="reappear_after_finish", value=reappear),
        dict(dataset="London_LCL", item="window", key="start", value=str(t0)),
        dict(dataset="London_LCL", item="window", key="end", value=str(t1)),
        dict(dataset="London_LCL", item="window", key="days", value=n_days),
        dict(dataset="London_LCL", item="window", key="slots_halfhour", value=n_slots),
        dict(dataset="London_LCL", item="selected", key="n_households", value=n_pick),
        dict(dataset="London_LCL", item="selected", key="missing_rate_max", value=float(picked[-1][0])),
        dict(dataset="London_LCL", item="selected", key="mean_kwh_hh_median", value=float(sel["mean_kwh_hh"].median())),
        dict(dataset="London_LCL", item="selected", key="zero_frac_median", value=float(sel["zero_frac"].median())),
        dict(dataset="London_LCL", item="hourly", key="hours", value=int(n_h)),
    ]
    pd.DataFrame(rows).to_csv(TAB / "m0_london_stats.csv", index=False)

    meta = json.loads((PROC / "m0_preprocess_meta.json").read_text(encoding="utf-8"))
    meta["london"] = dict(rows_scanned=total_rows, households_total=seen_households,
                          households_eligible=len(eligible), n_selected=n_pick,
                          window=[str(t0), str(t1)], days=n_days, slots=n_slots,
                          rule=dict(max_missing=lc["max_missing"], min_positive_frac=lc["min_positive_frac"],
                                    ranking="missing_rate asc, zero_frac asc, LCLid asc"))
    (PROC / "m0_preprocess_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log("London stage done.")
    return hh_df, hourly_df


# ============================================================================
# 3. Calibration-block feasibility check (08 §9 check_sample_size)
# ============================================================================
def _blocks_from_series(y, ts, start, end, block_len, eps_floor):
    """Non-overlapping blocks in [start, end): block start floored to block_len; needs full prior 24 steps."""
    step = 24 if block_len == "24h" else 12
    t = ts[start:end]
    bstart = t.floor("D" if block_len == "24h" else "12h")
    starts = pd.Series(bstart)
    out = []
    for bs in starts.unique():
        i = int(ts.get_loc(bs)) if bs in ts else None
        if i is None:
            # block start may be before series start; locate first timestamp >= bs
            i = int(ts.searchsorted(bs))
        if i - 24 < 0 or i + step > len(y):
            continue
        hist = y[i - 24:i]
        body = y[i:i + step]
        if np.isnan(hist).any() or np.isnan(body).any():
            continue
        s = float(np.std(hist) / max(np.mean(hist), eps_floor))
        out.append(dict(block_start=bs, day_type="weekend" if bs.day_of_week >= 5 else "weekday",
                        halfday="AM" if bs.hour < 12 else "PM",
                        season=["DJF", "MAM", "JJA", "SON"][(bs.month % 12) // 3],
                        s_block=s))
    return pd.DataFrame(out)


def _add_vol_tercile(blocks_tr, blocks_cal):
    q = blocks_tr["s_block"].quantile([1 / 3, 2 / 3]).to_numpy()
    def lab(s):
        return np.where(s <= q[0], "low", np.where(s <= q[1], "mid", "high"))
    blocks_tr = blocks_tr.assign(vol3=lab(blocks_tr["s_block"].to_numpy()))
    blocks_cal = blocks_cal.assign(vol3=lab(blocks_cal["s_block"].to_numpy()))
    return blocks_tr, blocks_cal, q


def _grid_quantiles(m, q_lo, q_hi):
    return np.linspace(q_lo, q_hi, m)


def check_sample_size(blocks_cal, group_col, n_min_total, n_min, m, q_lo, q_hi,
                      lam_grid=None, lam_grid_blocks=None):
    """Feasibility for one grouping on the calibration blocks.

    Fallback chain (single unit): subgroup -> unit overall ('ALL') -> abstain (0 coverage).
    lam_grid: exact Lambda thresholds (from train/val block scores); if None, analytic n_j = N*(1-q).
    Returns per-group rows + summary dict.
    """
    grid_q = _grid_quantiles(m, q_lo, q_hi)
    N_all = len(blocks_cal)
    if group_col == "global":
        g = pd.Series(["ALL"] * N_all, index=blocks_cal.index)
    else:
        g = blocks_cal[group_col]
    rows = []
    for gv in sorted(g.dropna().unique()):
        sub = blocks_cal[g == gv]
        N = len(sub)
        direct = N >= n_min_total
        N_used = N if direct else N_all
        testable = N_used >= n_min_total
        nj = None
        if testable:
            if lam_grid is not None and lam_grid_blocks is not None:
                # exact accepted blocks at each Lambda on the relevant block set (own group or whole unit)
                src = sub if direct else lam_grid_blocks
                ssrc = src["s_block"].to_numpy()
                nj = np.array([int((ssrc <= lam).sum()) for lam in lam_grid])
            else:
                # Lambda = train/val q-quantiles of s; accept iff s <= lambda -> accepted fraction ~ q
                nj = N_used * grid_q
        n_grid_ok = int((nj >= n_min).sum()) if nj is not None else 0
        max_q = float(grid_q[nj >= n_min].max()) if (nj is not None and n_grid_ok > 0) else np.nan
        min_q = float(grid_q[nj >= n_min].min()) if (nj is not None and n_grid_ok > 0) else np.nan
        nj50 = float(nj[np.argmin(np.abs(grid_q - 0.5))]) if nj is not None else np.nan
        nj90 = float(nj[np.argmin(np.abs(grid_q - 0.9))]) if nj is not None else np.nan
        rows.append(dict(
            group=str(gv), n_cal_blocks=int(N), direct=bool(direct), fallback_to=("" if direct else "ALL"),
            testable=bool(testable), n_used=int(N_used), n_grid_points_ok=n_grid_ok,
            min_q_testable=min_q, max_q_testable=max_q, n_j_at_q50=nj50, n_j_at_q90=nj90,
        ))
    df = pd.DataFrame(rows)
    summ = dict(
        n_groups=int(len(df)),
        n_direct=int(df["direct"].sum()),
        n_fallback_parent=int(((~df["direct"]) & df["testable"]).sum()),
        n_abstain=int((~df["testable"]).sum()),
        blocks_per_group_min=int(df["n_cal_blocks"].min()) if len(df) else 0,
        blocks_per_group_med=float(df["n_cal_blocks"].median()) if len(df) else 0.0,
        blocks_per_group_max=int(df["n_cal_blocks"].max()) if len(df) else 0,
        n_grid_points_ok_min=int(df["n_grid_points_ok"].min()) if len(df) else 0,
        max_q_testable_min=float(df["max_q_testable"].min()) if len(df) else np.nan,
        min_q_testable_min=float(df["min_q_testable"].min()) if len(df) else np.nan,
        n_j_at_q50_min=float(df["n_j_at_q50"].min()) if len(df) else np.nan,
        n_j_at_q90_min=float(df["n_j_at_q90"].min()) if len(df) else np.nan,
        all_groups_direct=bool(df["direct"].all()) if len(df) else False,
        all_groups_testable=bool(df["testable"].all()) if len(df) else False,
    )
    return df, summ


def _feas_table_unit(dataset, unit, blocks_tr, blocks_cal, H, block_len, cal_ratio, n_min_total,
                     n_min, m, q_lo, q_hi, exact):
    """Evaluate all groupings for one (unit, block_len, cal_ratio, n_min_total)."""
    lam = None
    if exact:
        grid_q = _grid_quantiles(m, q_lo, q_hi)
        lam = np.quantile(blocks_tr["s_block"].to_numpy(), grid_q)
    groupings = [("global", "global"), ("daytype", "day_type"), ("daytype_x_vol3", "daytype_vol3"),
                 ("season_x_daytype", "season_daytype")]
    if block_len == "12h":
        groupings = [("global", "global"), ("halfday", "halfday"), ("daytype", "day_type"),
                     ("halfday_x_daytype", "halfday_daytype")]
    bc = blocks_cal.copy()
    bc["daytype_vol3"] = bc["day_type"] + "_" + bc["vol3"]
    bc["season_daytype"] = bc["season"] + "_" + bc["day_type"]
    bc["halfday_daytype"] = bc["halfday"] + "_" + bc["day_type"]
    rows = []
    for gname, col in groupings:
        df, s = check_sample_size(bc, col, n_min_total, n_min, m, q_lo, q_hi,
                                  lam_grid=lam, lam_grid_blocks=blocks_cal if lam is not None else None)
        rows.append(dict(
            dataset=dataset, unit=unit, H=H, block_len=block_len, cal_ratio=cal_ratio,
            n_min_total=n_min_total, n_min=n_min, grouping=gname,
            n_cal_blocks_total=len(bc), n_j_mode="exact" if exact else "analytic",
            **s,
        ))
    return rows


def stage_feasibility():
    meta = json.loads((PROC / "m0_preprocess_meta.json").read_text(encoding="utf-8"))
    eps = CFG["eps_floor_kw"]
    m, q_lo, q_hi, n_min = CFG["m_grid"], CFG["q_lo"], CFG["q_hi"], CFG["n_min"]

    # ---------------- UCI235 (single household) ----------------
    log("Feasibility: UCI235 ...")
    h = pd.read_csv(PROC / "uci235_hourly.csv", parse_dates=["timestamp"])
    y = h["y"].to_numpy(dtype=np.float64)
    ts = pd.DatetimeIndex(h["timestamp"])
    n = len(y)
    rows = []
    detail = {}
    for cal_ratio in CFG["cal_ratios_feas"]:
        b = split_bounds(n, cal_ratio, CFG["test_ratio"])
        for block_len in CFG["block_lens"]:
            btr = _blocks_from_series(y, ts, b["train"][0], b["train"][1], block_len, eps)
            bcal = _blocks_from_series(y, ts, b["cal"][0], b["cal"][1], block_len, eps)
            btr, bcal, qedges = _add_vol_tercile(btr, bcal)
            for H in CFG["horizons"]:
                if H == 24 and block_len == "12h":
                    continue  # stride=24h gives 0.5 window/12h-block -> not a primary design
                for nmt in CFG["n_min_total_grid"]:
                    rows += _feas_table_unit("UCI235", "household", btr, bcal, H, block_len,
                                             cal_ratio, nmt, n_min, m, q_lo, q_hi, exact=True)
            detail[(cal_ratio, block_len)] = dict(n_train_blocks=len(btr), n_cal_blocks=len(bcal),
                                                  vol3_edges=[float(x) for x in qedges],
                                                  cal_start=str(ts[b["cal"][0]]), test_start=str(ts[b["test"][0]]))
    fdf = pd.DataFrame(rows)
    fdf.to_csv(TAB / "m0_calibration_feasibility_uci235.csv", index=False)
    log(f"  UCI235 feasibility rows={len(fdf)}")
    # print compact key view
    view = fdf[(fdf["grouping"].isin(["global", "daytype", "halfday_x_daytype", "halfday_daytype", "daytype_x_vol3"]))]
    for (bl, cr, nmt), sub in view.groupby(["block_len", "cal_ratio", "n_min_total"]):
        parts = []
        for _, r in sub.iterrows():
            parts.append(f"{r['grouping']}:N={int(r['blocks_per_group_med'])} direct={int(r['n_direct'])}/{int(r['n_groups'])} abst={int(r['n_abstain'])}")
        log(f"  UCI235 {bl} cal={cr:.2f} n_min_total={nmt}: " + " | ".join(parts))

    # ---------------- London (per household, 40 households) ----------------
    log("Feasibility: London LCL ...")
    lh = pd.read_parquet(PROC / "london_lcl_hourly_40hh.parquet")
    ts_l = pd.DatetimeIndex(lh.index)
    n_l = len(ts_l)
    rows_l = []
    agg_rows = []
    for cal_ratio in CFG["cal_ratios_feas"]:
        b = split_bounds(n_l, cal_ratio, CFG["test_ratio"])
        for block_len in CFG["block_lens"]:
            for H in CFG["horizons"]:
                if H == 24 and block_len == "12h":
                    continue
                for nmt in CFG["n_min_total_grid"]:
                    unit_tables = []
                    for lid in lh.columns:
                        yl = lh[lid].to_numpy(dtype=np.float64)
                        btr = _blocks_from_series(yl, ts_l, b["train"][0], b["train"][1], block_len, eps)
                        bcal = _blocks_from_series(yl, ts_l, b["cal"][0], b["cal"][1], block_len, eps)
                        btr, bcal, _ = _add_vol_tercile(btr, bcal)
                        unit_tables.append(_feas_table_unit("London_LCL", "household", btr, bcal, H,
                                                            block_len, cal_ratio, nmt, n_min, m, q_lo, q_hi,
                                                            exact=False))
                    ut = pd.DataFrame([r for t in unit_tables for r in t])
                    for gname, sub in ut.groupby("grouping"):
                        agg_rows.append(dict(
                            dataset="London_LCL", unit="household(40hh aggregate)", H=H, block_len=block_len,
                            cal_ratio=cal_ratio, n_min_total=nmt, n_min=n_min, grouping=gname,
                            n_households=int(sub["unit"].size),
                            n_groups_total=int(sub["n_groups"].sum()),
                            blocks_per_group_min=int(sub["blocks_per_group_min"].min()),
                            blocks_per_group_med=float(sub["blocks_per_group_med"].median()),
                            blocks_per_group_max=int(sub["blocks_per_group_max"].max()),
                            n_groups_direct=int(sub["n_direct"].sum()),
                            n_groups_fallback_parent=int(sub["n_fallback_parent"].sum()),
                            n_groups_abstain=int(sub["n_abstain"].sum()),
                            hh_all_groups_direct=int(sub["all_groups_direct"].sum()),
                            hh_all_groups_testable=int(sub["all_groups_testable"].sum()),
                            n_grid_points_ok_min=int(sub["n_grid_points_ok_min"].min()),
                            max_q_testable_min=float(sub["max_q_testable_min"].min()),
                            min_q_testable_min=float(sub["min_q_testable_min"].min()),
                            n_j_at_q50_min=float(sub["n_j_at_q50_min"].min()),
                            n_j_at_q90_min=float(sub["n_j_at_q90_min"].min()),
                            n_j_mode="analytic",
                        ))
    ldf = pd.DataFrame(agg_rows)
    ldf.to_csv(TAB / "m0_calibration_feasibility_london.csv", index=False)
    log(f"  London feasibility rows={len(ldf)}")
    view = ldf[(ldf["grouping"].isin(["global", "halfday", "daytype", "halfday_x_daytype", "daytype_x_vol3"]))]
    for (bl, cr, nmt), sub in view.groupby(["block_len", "cal_ratio", "n_min_total"]):
        parts = []
        for _, r in sub.iterrows():
            parts.append(f"{r['grouping']}:Nmed={r['blocks_per_group_med']:.0f} hh_direct={int(r['hh_all_groups_direct'])}/40 abst_groups={int(r['n_groups_abstain'])}")
        log(f"  London {bl} cal={cr:.2f} n_min_total={nmt}: " + " | ".join(parts))

    # recommended-config summary
    rec = []
    for ds, df in (("UCI235", fdf), ("London_LCL", ldf)):
        if ds == "UCI235":
            sel = df[(df["block_len"] == "12h") & (df["cal_ratio"] == 0.20) & (df["n_min_total"] == 100)]
            for _, r in sel.iterrows():
                rec.append(dict(dataset=ds, config="12h + cal20% + n_min_total=100", H=int(r["H"]),
                                grouping=r["grouping"], blocks_per_group_med=r["blocks_per_group_med"],
                                n_groups=int(r["n_groups"]), n_direct=int(r["n_direct"]),
                                n_abstain=int(r["n_abstain"]), n_grid_points_ok_min=int(r["n_grid_points_ok_min"]),
                                max_q_testable_min=r["max_q_testable_min"]))
        else:
            sel = df[(df["block_len"] == "12h") & (df["cal_ratio"] == 0.25) & (df["n_min_total"] == 80)]
            for _, r in sel.iterrows():
                rec.append(dict(dataset=ds, config="12h + cal25% + n_min_total=80", H=int(r["H"]),
                                grouping=r["grouping"], blocks_per_group_med=r["blocks_per_group_med"],
                                n_groups=int(r["n_groups_total"]), n_direct=int(r["n_groups_direct"]),
                                n_abstain=int(r["n_groups_abstain"]),
                                n_grid_points_ok_min=int(r["n_grid_points_ok_min"]),
                                max_q_testable_min=r["max_q_testable_min"]))
    pd.DataFrame(rec).to_csv(TAB / "m0_feasibility_recommended_config.csv", index=False)
    log("Feasibility stage done.")
    return fdf, ldf


# ============================================================================
# 4. Figures
# ============================================================================
def stage_figures():
    log("Figures: data overview + motivation (UCI235) ...")
    h = pd.read_csv(PROC / "uci235_hourly.csv", parse_dates=["timestamp"]).set_index("timestamp")
    y = h["y"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    ax = axes[0, 0]
    wk = y.resample("1D").mean()
    ax.plot(wk.index, wk.values, lw=0.5, color="#1f77b4")
    ax.set_title("UCI235 hourly load: daily mean over full span")
    ax.set_ylabel("kW (hourly mean)")
    ax = axes[0, 1]
    zoom = y.iloc[24 * 30:24 * 44]
    ax.plot(zoom.index, zoom.values, lw=0.8, color="#1f77b4")
    ax.set_title("Zoom: two weeks (Jan 2007)")
    ax.set_ylabel("kW")
    ax = axes[1, 0]
    prof = h.copy()
    prof["hour"] = prof.index.hour
    prof["daytype"] = np.where(prof.index.day_of_week >= 5, "weekend", "weekday")
    for dt, grp in prof.groupby("daytype"):
        p = grp.groupby("hour")["y"].mean()
        ax.plot(p.index, p.values, marker="o", ms=3, label=dt)
    ax.set_title("Mean daily profile by day type")
    ax.set_xlabel("hour of day"); ax.set_ylabel("kW"); ax.legend()
    ax = axes[1, 1]
    gap = h["gap"].to_numpy()
    if gap.any():
        gi = np.where(gap)[0]
        ax.hist(gi, bins=100, color="#d62728")
        ax.set_title(f"Remaining gaps after interpolation (n={int(gap.sum())} h)")
    else:
        ax.text(0.5, 0.5, "No remaining gaps after interpolation\n(short gaps linearly interpolated, <=3 h)",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Missing-data check (hourly)")
    ax.set_xlabel("hour index"); ax.set_ylabel("count")
    plt.tight_layout()
    plt.savefig(FIG / "fig_m0_uci235_data.png", dpi=150)
    plt.close(fig)

    # ---- motivation figure (ridge baseline; cal+test period, descriptive only) ----
    cache = np.load(PROC / "uci235_ridge_cache.npz")
    tau = CFG["tau"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    # (a) H=1: risk P(e > tau) by hour of day
    e1 = cache["H1_e_ct"]; o1 = cache["H1_origins_ct"]
    t1 = h.index[o1]
    df1 = pd.DataFrame({"err": e1, "hour": t1.hour.to_numpy(),
                        "dt": np.where(t1.day_of_week.to_numpy() >= 5, "weekend", "weekday")})
    g1h = df1.groupby("hour")["err"].agg(n="size", med="median",
                                         risk=lambda x: float((x > tau).mean())).reset_index()
    ax = axes[0, 0]
    colors = ["#d62728" if r > tau else "#1f77b4" for r in g1h["risk"]]
    ax.bar(g1h["hour"], g1h["risk"], color=colors)
    ax.axhline(tau, color="k", ls="--", lw=1, label=f"alpha = {tau:.2f}")
    ax.axhline(float((e1 > tau).mean()), color="gray", ls=":", lw=1,
               label=f"global risk = {float((e1 > tau).mean()):.3f}")
    ax.set_xlabel("hour of day"); ax.set_ylabel(f"P(e > {tau:.0%})")
    ax.set_title("H=1 (1h-ahead): selective risk by hour of day (ridge, cal+test)")
    ax.set_xticks(range(0, 24, 2)); ax.legend(fontsize=8)

    # (b) H=1: median window nMAE by hour, weekday vs weekend
    ax = axes[0, 1]
    g1d = df1.groupby(["hour", "dt"])["err"].median().unstack()
    for dt, col in (("weekday", "#1f77b4"), ("weekend", "#d62728")):
        if dt in g1d.columns:
            ax.plot(g1d.index, g1d[dt], marker="o", ms=3, color=col, label=dt)
    ax.set_xlabel("hour of day"); ax.set_ylabel("median window nMAE")
    ax.set_title("H=1: error concentration by hour and day type (cal+test)")
    ax.set_xticks(range(0, 24, 2)); ax.legend(fontsize=8)

    # (c) H=24: risk vs tau curves by day type x volatility tercile
    e24 = cache["H24_e_ct"]; o24 = cache["H24_origins_ct"]
    t24 = h.index[o24]
    vol = np.array([float(np.std(y.iloc[o - 23:o + 1]) / max(float(np.mean(y.iloc[o - 23:o + 1])), CFG["eps_floor_kw"]))
                    for o in o24])
    q = np.quantile(vol, [1 / 3, 2 / 3])
    v3 = np.where(vol <= q[0], "low", np.where(vol <= q[1], "mid", "high"))
    dt24 = np.where(t24.day_of_week.to_numpy() >= 5, "weekend", "weekday")
    df24 = pd.DataFrame({"err": e24, "vol3": v3, "dt": dt24})
    taus = np.arange(0.05, 0.81, 0.025)
    ax = axes[1, 0]
    for (dt, vv), grp in df24.groupby(["dt", "vol3"]):
        r = [(grp["err"] > t).mean() for t in taus]
        ax.plot(taus, r, lw=1.3, label=f"{dt}-{vv} (n={len(grp)})")
    ax.axvline(tau, color="k", ls="--", lw=1)
    ax.axhline(tau, color="k", ls=":", lw=1)
    ax.set_xlabel("error tolerance tau"); ax.set_ylabel("P(e > tau)")
    ax.set_title("H=24 (day-ahead): risk vs tau by regime (ridge, cal+test)")
    ax.legend(fontsize=7)

    # (d) H=24 error histogram
    ax = axes[1, 1]
    ax.hist(e24, bins=40, color="#ffbb78", edgecolor="#8c564b")
    ax.axvline(tau, color="k", ls="--", lw=1, label=f"tau = {tau:.0%}")
    ax.axvline(0.30, color="gray", ls=":", lw=1, label="tau = 30% (sensitivity)")
    ax.set_title("H=24: window nMAE distribution (ridge, cal+test)")
    ax.set_xlabel("window nMAE"); ax.set_ylabel("days"); ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "fig_m0_motivation_uci235.png", dpi=150)
    plt.close(fig)

    # regime tables for the report
    log(f"H=1 global risk@tau={tau}: {float((e1 > tau).mean()):.4f}, median nMAE={np.median(e1):.4f}, n={len(e1)}")
    log("H=1 risk by hour (top/bottom 5):")
    gs = g1h.sort_values("risk", ascending=False)
    log(gs.head(5).round(3).to_string(index=False)); log(gs.tail(5).round(3).to_string(index=False))
    g1h.to_csv(TAB / "m0_motivation_h1_by_hour.csv", index=False)
    g24 = df24.groupby(["dt", "vol3"])["err"].agg(
        n="size", med="median", mean="mean",
        risk10=lambda x: float((x > 0.10).mean()), risk20=lambda x: float((x > 0.20).mean()),
        risk30=lambda x: float((x > 0.30).mean()), risk40=lambda x: float((x > 0.40).mean())).reset_index()
    log(f"H=24 global risk@tau={tau}: {float((e24 > tau).mean()):.4f}, median nMAE={np.median(e24):.4f}, n={len(e24)}")
    log("H=24 risk by daytype x vol3:")
    log(g24.round(3).to_string(index=False))
    g24.to_csv(TAB / "m0_motivation_h24_regimes.csv", index=False)

    # ---- London selected households overview ----
    lp = PROC / "london_lcl_hourly_40hh.parquet"
    if lp.exists():
        lh = pd.read_parquet(lp)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        ax = axes[0]
        daily = lh.resample("1D").mean()
        ax.plot(daily.index, daily.median(axis=1), color="#1f77b4", label="median of 40 hh")
        ax.fill_between(daily.index, daily.quantile(0.1, axis=1), daily.quantile(0.9, axis=1),
                        alpha=0.25, color="#1f77b4", label="10-90% across hh")
        ax.set_title("London LCL: 40 selected households, hourly mean load (daily)")
        ax.set_ylabel("kWh/h"); ax.legend(fontsize=8)
        ax = axes[1]
        prof = lh.groupby(lh.index.hour).mean()
        for c in lh.columns[:8]:
            ax.plot(prof.index, prof[c], lw=0.8, alpha=0.7)
        ax.set_title("Mean daily profile (first 8 selected households)")
        ax.set_xlabel("hour"); ax.set_ylabel("kWh/h")
        plt.tight_layout()
        plt.savefig(FIG / "fig_m0_london_selected.png", dpi=150)
        plt.close(fig)
    log("Figures stage done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["uci235", "london", "feasibility", "figures", "all"])
    args = ap.parse_args()
    log("govern: " + json.dumps(govern()))
    if args.stage in ("uci235", "all"):
        stage_uci235()
    if args.stage in ("london", "all"):
        stage_london()
    if args.stage in ("feasibility", "all"):
        stage_feasibility()
    if args.stage in ("figures", "all"):
        stage_figures()


if __name__ == "__main__":
    main()
