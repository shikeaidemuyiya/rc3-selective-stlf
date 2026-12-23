"""M4: drift / guarantee-failure boundary, end-to-end fallback, statistical tests, final figures, freeze.

Stages (--stage): drift | fallback | stats | figures | freeze | all
- drift    : (a) test-time risk drift per chronological quarter (RC3 vs always-accept);
             (b) calibration-window sensitivity (calibrate on cal quarters vs full cal);
             (c) failure boundary: cross-household mismatched calibration (donor hh -> target hh) vs matched.
- fallback : end-to-end accept+fallback system-level error for UCI235 (H=1,24; err_pred, 3 backbones x 5 seeds)
             and London/UCI321 (H=1,24; q_width, 3 backbones); fallbacks: seasonal naive / persistence / q90.
- stats    : block-bootstrap CIs (block / 1d / 7d chunks; 1000 reps) for RC3 and always-accept risk,
             across-household bootstrap for exceedance rate; Wilcoxon signed-rank (paired units, Holm);
             Diebold-Mariano with Newey-West HAC for backbone pairs and model vs seasonal naive.
- figures  : fig_m4_nominal_vs_empirical / drift / failure_boundary / fallback / bootstrap.
- freeze   : sha256 manifest of M3+M4 tables, figures and scripts -> results/FREEZE_M4.json
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m1  # noqa: E402
import m2  # noqa: E402
import m3  # noqa: E402
import rc3  # noqa: E402
from m3 import CFG as M3CFG, FIG, M3_ROOT, ROOT, TAB, load_ds, log, prep_hh, run_scores  # noqa: E402

M4_ROOT = ROOT / "runs" / "m4"
M4_ROOT.mkdir(parents=True, exist_ok=True)
M1_ROOT = ROOT / "runs" / "m1"
SEED = 42
MAIN_TAU = {"london": {1: 0.40, 24: 0.40}, "uci321": {1: 0.10, 24: 0.10}}
UCI235_TAU = 0.40
DELTA = 0.10
ALPHAS = [0.10, 0.20]
M4_SETTINGS = [("london", 1, 0.40, [0.10, 0.20]), ("london", 24, 0.40, [0.20]),
               ("uci321", 24, 0.10, [0.10, 0.20]), ("uci321", 1, 0.10, [0.10]),
               ("uci235", 1, 0.40, [0.10, 0.15, 0.20])]


def atomic_write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


# ============================================================================
# Decision helpers (UCI235 frozen err_pred; M3 datasets q_width)
# ============================================================================
def uci235_scores(H, backbones, data):
    cache = M4_ROOT / "cache" / f"uci235_errpred_H{H}.npz"
    if cache.exists():
        z = np.load(cache)
        return {b: {k: z[f"{b}__{k}"] for k in ("train", "cal", "test")} for b in backbones}
    sc = m2.compute_errpred_scores(H, backbones, data)
    cache.parent.mkdir(parents=True, exist_ok=True)
    flat = {f"{b}__{k}": sc[b][k] for b in backbones for k in ("train", "cal", "test")}
    np.savez(cache, **flat)
    return sc


def uci235_blocks(H, backbone, seed, data, sc_b):
    bh = 12 if H == 1 else 24
    grp = "halfday_daytype" if H == 1 else "daytype"
    p = np.load(M1_ROOT / "point" / f"uci235__{backbone}__H{H}__seed{seed}" / "preds.npz")
    e_cal = np.abs(p["cal"].astype(float) - data["cal"]["Ykw"]).mean(1) / data["cal"]["denom"]
    e_te = np.abs(p["test"].astype(float) - data["test"]["Ykw"]).mean(1) / data["test"]["denom"]
    btr = rc3.make_blocks(data["train"]["ts_org"], sc_b["train"], None, bh)
    bcal = rc3.make_blocks(data["cal"]["ts_org"], sc_b["cal"], e_cal, bh)
    bte = rc3.make_blocks(data["test"]["ts_org"], sc_b["test"], e_te, bh)
    bcal["group"] = rc3.group_labels(bcal, grp)
    bte["group"] = rc3.group_labels(bte, grp)
    return dict(btr=btr, bcal=bcal, bte=bte, bh=bh, grp=grp)


def uci235_ltt(bl, tau, alpha, delta=DELTA, bcal=None):
    btr, bcal0, grp = bl["btr"], bl["bcal"], bl["grp"]
    if bcal is None:
        bcal = bcal0
    Lam = {"ALL": rc3.lambda_grid(btr["s_B"].to_numpy(), m=30)}
    gtr = rc3.group_labels(btr, grp)
    for g in rc3.group_names(grp):
        Lam[g] = rc3.lambda_grid(btr["s_B"].to_numpy()[gtr == g], m=30)
    final, _ = rc3.ltt_select(bcal, Lam, grp, alpha, delta, tau, n_min=30, n_min_total=100)
    acc = rc3.lambda_vector(bl["bte"]["group"].to_numpy(), final) >= bl["bte"]["s_B"].to_numpy()
    return final, acc


def m3_blocks(ds, hh, H, backbone, prep, sc):
    bh = M3CFG["block_hours"][H]
    grp = M3CFG["grouping"][H]
    btr = rc3.make_blocks(prep["train"]["ts_org"], sc["train"]["s"], None, bh)
    bcal = rc3.make_blocks(prep["cal"]["ts_org"], sc["cal"]["s"], sc["cal"]["e"], bh)
    bte = rc3.make_blocks(prep["test"]["ts_org"], sc["test"]["s"], sc["test"]["e"], bh)
    for d in (btr, bcal, bte):
        d["group"] = m3.household_groups(d, hh, H, grp)
    return dict(btr=btr, bcal=bcal, bte=bte, bh=bh, grp=grp)


def m3_ltt(bl, hh, H, tau, alpha, delta=DELTA, bcal=None, bte=None):
    grp = M3CFG["grouping"][H]
    pm = m3.household_parent_map(hh, H, grp)
    Lam = {}
    for g in pm:
        sub = bl["btr"]["s_B"].to_numpy()[bl["btr"]["group"].to_numpy() == g]
        Lam[g] = rc3.lambda_grid(sub, m=30) if len(sub) >= 10 else rc3.lambda_grid(bl["btr"]["s_B"].to_numpy(), m=30)
    bcal_ = bl["bcal"] if bcal is None else bcal
    bte_ = bl["bte"] if bte is None else bte
    final, _ = m3.ltt_select_parents(bcal_, Lam, pm, alpha, delta, tau, n_min=30, n_min_total=80)
    acc = rc3.lambda_vector(bte_["group"].to_numpy(), final) >= bte_["s_B"].to_numpy()
    return final, acc


def hh_level_lambda(btr, bcal, tau, alpha, delta=DELTA):
    """Household-level (no subgroups) LTT lambda from donor's cal blocks."""
    Lam = {"ALL": rc3.lambda_grid(btr["s_B"].to_numpy(), m=30)}
    final, _ = rc3.ltt_select(bcal.assign(group="ALL"), Lam, "global", alpha, delta, tau,
                              n_min=30, n_min_total=80)
    return final["ALL"]["lambda_hat"]


def quarters(n):
    return (np.arange(n) * 4 // max(n, 1)).astype(int)


# ============================================================================
# Stage: drift
# ============================================================================
def stage_drift(args):
    rows, qrows, mrows = [], [], []
    # ---------- UCI235 ----------
    backbones = ["dlinear", "tcn", "lstm"]
    seeds = [42, 43, 44, 45, 46]
    for H in [1, 24]:
        data = m1.prepare(H)
        sc = uci235_scores(H, backbones, data)
        for b in backbones:
            for seed in seeds:
                bl = uci235_blocks(H, b, seed, data, sc[b])
                for alpha in ALPHAS:
                    final, acc = uci235_ltt(bl, UCI235_TAU, alpha)
                    bte = bl["bte"]
                    q = quarters(len(bte))
                    for qi in range(4):
                        m = q == qi
                        a = acc[m]
                        rows.append(dict(dataset="uci235", horizon=H, backbone=b, unit=seed, tau=UCI235_TAU,
                                         alpha=alpha, method="rc3", quarter=qi + 1,
                                         acc=float(a.mean()), risk=float((bte["e_B"].to_numpy()[m][a] > UCI235_TAU).mean()) if a.any() else np.nan))
                        rows.append(dict(dataset="uci235", horizon=H, backbone=b, unit=seed, tau=UCI235_TAU,
                                         alpha=alpha, method="always_accept", quarter=qi + 1, acc=1.0,
                                         risk=float((bte["e_B"].to_numpy()[m] > UCI235_TAU).mean())))
                    # calibration-window sensitivity: calibrate on each cal quarter
                    bcal = bl["bcal"]; qc = quarters(len(bcal))
                    for qi in range(4):
                        sub = bcal[qc == qi].copy()
                        _, acc_q = uci235_ltt(bl, UCI235_TAU, alpha, bcal=sub)
                        mrows.append(dict(dataset="uci235", horizon=H, backbone=b, unit=seed, tau=UCI235_TAU, alpha=alpha,
                                          cal_window=f"q{qi + 1}", n_cal=int(len(sub)),
                                          acc=float(acc_q.mean()),
                                          risk=float((bte["e_B"].to_numpy()[acc_q] > UCI235_TAU).mean()) if acc_q.any() else np.nan,
                                          exceed=int(acc_q.any() and (bte["e_B"].to_numpy()[acc_q] > UCI235_TAU).mean() > alpha)))
                    _, acc_f = uci235_ltt(bl, UCI235_TAU, alpha)
                    mrows.append(dict(dataset="uci235", horizon=H, backbone=b, unit=seed, tau=UCI235_TAU, alpha=alpha,
                                      cal_window="full", n_cal=int(len(bcal)), acc=float(acc_f.mean()),
                                      risk=float((bte["e_B"].to_numpy()[acc_f] > UCI235_TAU).mean()) if acc_f.any() else np.nan,
                                      exceed=int(acc_f.any() and (bte["e_B"].to_numpy()[acc_f] > UCI235_TAU).mean() > alpha)))
        log(f"[drift] uci235 H={H} done")
    # ---------- multi-household (q_width) ----------
    for ds in ["london", "uci321"]:
        df = load_ds(ds)
        hhs = list(df.columns)
        if args.max_hh:
            hhs = hhs[:args.max_hh]
        for H in [1, 24]:
            tau = MAIN_TAU[ds][H]
            for b in backbones:
                preps, bls = {}, {}
                for hh in hhs:
                    prep = prep_hh(df[hh].to_numpy(dtype=float), df.index, H)
                    sc = run_scores(ds, hh, H, b, prep)
                    preps[hh] = prep
                    bls[hh] = m3_blocks(ds, hh, H, b, prep, sc)
                for alpha in ALPHAS:
                    for i, hh in enumerate(hhs):
                        bl = bls[hh]
                        final, acc = m3_ltt(bl, hh, H, tau, alpha)
                        bte = bl["bte"]
                        q = quarters(len(bte))
                        for qi in range(4):
                            m = q == qi
                            a = acc[m]
                            rows.append(dict(dataset=ds, horizon=H, backbone=b, unit=hh, tau=tau, alpha=alpha,
                                             method="rc3", quarter=qi + 1, acc=float(a.mean()),
                                             risk=float((bte["e_B"].to_numpy()[m][a] > tau).mean()) if a.any() else np.nan))
                            rows.append(dict(dataset=ds, horizon=H, backbone=b, unit=hh, tau=tau, alpha=alpha,
                                             method="always_accept", quarter=qi + 1, acc=1.0,
                                             risk=float((bte["e_B"].to_numpy()[m] > tau).mean())))
                        # cal-quarter sensitivity
                        bcal = bl["bcal"]; qc = quarters(len(bcal))
                        for qi in range(4):
                            sub = bcal[qc == qi].copy()
                            _, acc_q = m3_ltt(bl, hh, H, tau, alpha, bcal=sub)
                            mrows.append(dict(dataset=ds, horizon=H, backbone=b, unit=hh, tau=tau, alpha=alpha,
                                              cal_window=f"q{qi + 1}", n_cal=int(len(sub)), acc=float(acc_q.mean()),
                                              risk=float((bte["e_B"].to_numpy()[acc_q] > tau).mean()) if acc_q.any() else np.nan,
                                              exceed=int(acc_q.any() and (bte["e_B"].to_numpy()[acc_q] > tau).mean() > alpha)))
                        mrows.append(dict(dataset=ds, horizon=H, backbone=b, unit=hh, tau=tau, alpha=alpha,
                                          cal_window="full", n_cal=int(len(bcal)), acc=float(acc.mean()),
                                          risk=float((bte["e_B"].to_numpy()[acc] > tau).mean()) if acc.any() else np.nan,
                                          exceed=int(acc.any() and (bte["e_B"].to_numpy()[acc] > tau).mean() > alpha)))
                        # failure boundary: mismatched calibration (donor = next household, cyclic)
                        donor = hhs[(i + 1) % len(hhs)]
                        lam_d = hh_level_lambda(bls[donor]["btr"], bls[donor]["bcal"], tau, alpha)
                        acc_d = bte["s_B"].to_numpy() <= (lam_d if lam_d is not None else -np.inf)
                        mrows.append(dict(dataset=ds, horizon=H, backbone=b, unit=hh, tau=tau, alpha=alpha,
                                          cal_window="mismatched_hh", n_cal=int(len(bls[donor]["bcal"])),
                                          acc=float(acc_d.mean()),
                                          risk=float((bte["e_B"].to_numpy()[acc_d] > tau).mean()) if acc_d.any() else np.nan,
                                          exceed=int(acc_d.any() and (bte["e_B"].to_numpy()[acc_d] > tau).mean() > alpha)))
                log(f"[drift] {ds} H={H} backbone={b} done")
    d = pd.DataFrame(rows); d.to_csv(TAB / "m4_drift_quarters.csv", index=False)
    m = pd.DataFrame(mrows); m.to_csv(TAB / "m4_calibration_window.csv", index=False)
    # aggregate
    agg = (d.groupby(["dataset", "horizon", "tau", "alpha", "method", "quarter"], as_index=False)
             .agg(risk_mean=("risk", "mean"), acc_mean=("acc", "mean"), n=("risk", "count")))
    agg.to_csv(TAB / "m4_drift_quarters_agg.csv", index=False)
    magg = (m.groupby(["dataset", "horizon", "tau", "alpha", "cal_window"], as_index=False)
              .agg(risk_mean=("risk", "mean"), acc_mean=("acc", "mean"), exceed_rate=("exceed", "mean"),
                   n=("risk", "count"), n_cal=("n_cal", "mean")))
    magg.to_csv(TAB / "m4_calibration_window_agg.csv", index=False)
    log(f"[drift] rows={len(d)} cal_window={len(m)} -> m4_drift_quarters.csv / m4_calibration_window.csv")


# ============================================================================
# Stage: fallback (end-to-end system error)
# ============================================================================
def fb_errors(y, org, Y, denom, H, q90=None):
    """Window-level errors for fallback strategies: seasonal naive (lag 24), persistence, q90 upper bound."""
    idx_n = org[:, None] + np.arange(1, H + 1)[None, :] - 24
    idx_p = org[:, None] + np.arange(0, H)[None, :]
    out = {"naive": np.abs(y[idx_n] - Y).mean(1) / denom,
           "persist": np.abs(y[idx_p] - Y).mean(1) / denom}
    if q90 is not None:
        out["q90"] = np.abs(q90 - Y).mean(1) / denom
    return out


def stage_fallback(args):
    rows = []
    backbones = ["dlinear", "tcn", "lstm"]
    # ---------- UCI235 ----------
    for H in [1, 24]:
        data = m1.prepare(H)
        sc = uci235_scores(H, backbones, data)
        y = data["y"]; org = data["test"]["org"]; Y = data["test"]["Ykw"]; den = data["test"]["denom"]
        for b in backbones:
            for seed in [42, 43, 44, 45, 46]:
                bl = uci235_blocks(H, b, seed, data, sc[b])
                bte = bl["bte"]
                q90 = np.load(M1_ROOT / "quantile" / f"uci235__{b}__H{H}__seed{seed}" / "preds.npz")["test"][:, 2, :].astype(float)
                fbw = fb_errors(y, org, Y, den, H, q90)
                FB = {k: rc3.make_blocks(data["test"]["ts_org"], sc[b]["test"], v, bl["bh"])["e_B"].to_numpy() for k, v in fbw.items()}
                e_te = bte["e_B"].to_numpy()
                def add(method, alpha, acc):
                    r = dict(dataset="uci235", horizon=H, backbone=b, unit=seed, tau=UCI235_TAU, method=method, alpha=alpha,
                             acc=float(acc.mean()), risk=float((e_te[acc] > UCI235_TAU).mean()) if acc.any() else np.nan,
                             block_err_all=float(e_te.mean()),
                             block_err_accepted=float(e_te[acc].mean()) if acc.any() else np.nan)
                    for k in FB:
                        r[f"fb_{k}"] = float(FB[k].mean())
                        r[f"sys_{k}"] = float(np.where(acc, e_te, FB[k]).mean())
                    rows.append(r)
                add("always_accept", np.nan, np.ones(len(bte), dtype=bool))
                add("always_fallback", np.nan, np.zeros(len(bte), dtype=bool))
                add("oracle_safe", np.nan, e_te <= UCI235_TAU)
                for alpha in [0.10, 0.15, 0.20]:
                    _, acc = uci235_ltt(bl, UCI235_TAU, alpha)
                    add(f"rc3_a{alpha:.2f}", alpha, acc)
        log(f"[fallback] uci235 H={H} done")
    # ---------- multi-household ----------
    for ds in ["london", "uci321"]:
        df = load_ds(ds)
        hhs = list(df.columns)
        if args.max_hh:
            hhs = hhs[:args.max_hh]
        for H in [1, 24]:
            tau = MAIN_TAU[ds][H]
            for b in backbones:
                for hh in hhs:
                    y = df[hh].to_numpy(dtype=float)
                    prep = prep_hh(y, df.index, H)
                    sc = run_scores(ds, hh, H, b, prep)
                    bl = m3_blocks(ds, hh, H, b, prep, sc)
                    bte = bl["bte"]
                    q90 = np.load(M3_ROOT / ds / hh / f"{b}__H{H}__seed{SEED}" / "preds.npz")["test"][:, 2, :].astype(float)
                    fbw = fb_errors(y, prep["test"]["org"], prep["test"]["Ykw"], prep["test"]["denom"], H, q90)
                    FB = {k: rc3.make_blocks(prep["test"]["ts_org"], sc["test"]["s"], v, bl["bh"])["e_B"].to_numpy() for k, v in fbw.items()}
                    e_te = bte["e_B"].to_numpy()
                    def add2(method, alpha, acc):
                        r = dict(dataset=ds, horizon=H, backbone=b, unit=hh, tau=tau, method=method, alpha=alpha,
                                 acc=float(acc.mean()), risk=float((e_te[acc] > tau).mean()) if acc.any() else np.nan,
                                 block_err_all=float(e_te.mean()),
                                 block_err_accepted=float(e_te[acc].mean()) if acc.any() else np.nan)
                        for k in FB:
                            r[f"fb_{k}"] = float(FB[k].mean())
                            r[f"sys_{k}"] = float(np.where(acc, e_te, FB[k]).mean())
                        rows.append(r)
                    add2("always_accept", np.nan, np.ones(len(bte), dtype=bool))
                    add2("always_fallback", np.nan, np.zeros(len(bte), dtype=bool))
                    add2("oracle_safe", np.nan, e_te <= tau)
                    for alpha in ALPHAS:
                        _, acc = m3_ltt(bl, hh, H, tau, alpha)
                        add2(f"rc3_a{alpha:.2f}", alpha, acc)
                log(f"[fallback] {ds} H={H} backbone={b} done")
    d = pd.DataFrame(rows)
    d.to_csv(TAB / "m4_fallback_runs.csv", index=False)
    key = ["dataset", "horizon", "tau", "method", "alpha"]
    agg = (d.groupby(key, dropna=False, as_index=False)
             .agg(n=("acc", "count"), acc=("acc", "mean"), risk=("risk", "mean"),
                  block_err_all=("block_err_all", "mean"), block_err_accepted=("block_err_accepted", "mean"),
                  fb_naive=("fb_naive", "mean"), fb_persist=("fb_persist", "mean"), fb_q90=("fb_q90", "mean"),
                  sys_naive=("sys_naive", "mean"), sys_persist=("sys_persist", "mean"), sys_q90=("sys_q90", "mean")))
    for k in ["naive", "persist", "q90"]:
        agg[f"net_{k}"] = agg[f"sys_{k}"] - agg["block_err_all"]
    agg.to_csv(TAB / "m4_fallback_summary.csv", index=False)
    log(f"[fallback] runs={len(d)} -> m4_fallback_runs.csv / m4_fallback_summary.csv")


# ============================================================================
# Stage: stats
# ============================================================================
def boot_risk(e, accept, tau, rng, n_boot=1000, chunk=1):
    """Chunk block-bootstrap CI for P(e>tau | accept); vectorized over bootstrap draws."""
    e = np.asarray(e, float); accept = np.asarray(accept, bool)
    n = len(e)
    if accept.sum() == 0:
        return np.nan, np.nan, np.nan
    bad = (e > tau)
    n_ch = int(np.ceil(n / chunk))
    pad = n_ch * chunk - n
    bad_p = np.concatenate([bad, np.zeros(pad, dtype=bool)])
    acc_p = np.concatenate([accept, np.zeros(pad, dtype=bool)])
    pick = rng.integers(0, n_ch, size=(n_boot, n_ch))
    idx = (pick[:, :, None] * chunk + np.arange(chunk)[None, None, :]).reshape(n_boot, -1)
    b_m = bad_p[idx]; a_m = acc_p[idx]
    cnt = a_m.sum(1)
    vals = np.where(cnt > 0, (b_m & a_m).sum(1) / np.maximum(cnt, 1), np.nan)
    return float(np.nanmean(vals)), float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def stage_stats(args):
    rng = np.random.default_rng(SEED)
    # ---------- (a) bootstrap CIs ----------
    brows, hrows = [], []
    # UCI235
    backbones = ["dlinear", "tcn", "lstm"]
    for ds, H, tau, alphas in M4_SETTINGS:
        if ds == "uci235":
            data = m1.prepare(H); sc = uci235_scores(H, backbones, data)
            units = [(b, s) for b in backbones for s in [42, 43, 44, 45, 46]]
            for alpha in alphas:
                per_run = []
                for b, s in units:
                    bl = uci235_blocks(H, b, s, data, sc[b])
                    _, acc = uci235_ltt(bl, tau, alpha)
                    bte = bl["bte"]; e = bte["e_B"].to_numpy()
                    c1 = boot_risk(e, acc, tau, rng, chunk=1)
                    c_d = boot_risk(e, acc, tau, rng, chunk=2 if H == 1 else 1)
                    c_7 = boot_risk(e, acc, tau, rng, chunk=14 if H == 1 else 7)
                    ca = boot_risk(e, np.ones(len(e), bool), tau, rng, chunk=1)
                    brows.append(dict(dataset=ds, horizon=H, tau=tau, alpha=alpha, unit=f"{b}__{s}",
                                      risk=c1[0], ci_lo=c1[1], ci_hi=c1[2], ci_block=c1, ci_1d=c_d, ci_7d=c_7,
                                      always_risk=ca[0], always_ci=(ca[1], ca[2]), n_acc=int(acc.sum()), n=len(e)))
                    per_run.append(dict(unit=f"{b}__{s}", risk=c1[0], acc=float(acc.mean()),
                                        exceed=int(np.isfinite(c1[0]) and c1[0] > alpha)))
                pr = pd.DataFrame(per_run)
                # across-unit bootstrap for exceedance rate & mean risk
                vals = pr["exceed"].to_numpy(); rk = pr["risk"].dropna().to_numpy()
                bs_ex = [rng.choice(vals, len(vals), replace=True).mean() for _ in range(1000)]
                bs_rk = [rng.choice(rk, len(rk), replace=True).mean() for _ in range(1000)]
                hrows.append(dict(dataset=ds, horizon=H, tau=tau, alpha=alpha, n_units=len(pr),
                                  risk_mean=float(pr["risk"].mean()), risk_bs_lo=float(np.percentile(bs_rk, 2.5)),
                                  risk_bs_hi=float(np.percentile(bs_rk, 97.5)),
                                  exceed_rate=float(vals.mean()), exceed_bs_lo=float(np.percentile(bs_ex, 2.5)),
                                  exceed_bs_hi=float(np.percentile(bs_ex, 97.5)), acc_mean=float(pr["acc"].mean())))
        else:
            df = load_ds(ds)
            hhs = list(df.columns)
            if args.max_hh:
                hhs = hhs[:args.max_hh]
            for alpha in alphas:
                per_run = []
                for b in backbones:
                    for hh in hhs:
                        prep = prep_hh(df[hh].to_numpy(dtype=float), df.index, H)
                        sc = run_scores(ds, hh, H, b, prep)
                        bl = m3_blocks(ds, hh, H, b, prep, sc)
                        _, acc = m3_ltt(bl, hh, H, tau, alpha)
                        bte = bl["bte"]; e = bte["e_B"].to_numpy()
                        c1 = boot_risk(e, acc, tau, rng, chunk=1)
                        c_d = boot_risk(e, acc, tau, rng, chunk=2 if H == 1 else 1)
                        c_7 = boot_risk(e, acc, tau, rng, chunk=14 if H == 1 else 7)
                        ca = boot_risk(e, np.ones(len(e), bool), tau, rng, chunk=1)
                        brows.append(dict(dataset=ds, horizon=H, tau=tau, alpha=alpha, unit=f"{hh}__{b}",
                                          risk=c1[0], ci_lo=c1[1], ci_hi=c1[2], ci_block=c1, ci_1d=c_d, ci_7d=c_7,
                                          always_risk=ca[0], always_ci=(ca[1], ca[2]), n_acc=int(acc.sum()), n=len(e)))
                        per_run.append(dict(unit=f"{hh}__{b}", risk=c1[0], acc=float(acc.mean()),
                                            exceed=int(np.isfinite(c1[0]) and c1[0] > alpha)))
                pr = pd.DataFrame(per_run)
                vals = pr["exceed"].to_numpy(); rk = pr["risk"].dropna().to_numpy()
                bs_ex = [rng.choice(vals, len(vals), replace=True).mean() for _ in range(1000)]
                bs_rk = [rng.choice(rk, len(rk), replace=True).mean() for _ in range(1000)]
                hrows.append(dict(dataset=ds, horizon=H, tau=tau, alpha=alpha, n_units=len(pr),
                                  risk_mean=float(pr["risk"].mean()), risk_bs_lo=float(np.percentile(bs_rk, 2.5)),
                                  risk_bs_hi=float(np.percentile(bs_rk, 97.5)),
                                  exceed_rate=float(vals.mean()), exceed_bs_lo=float(np.percentile(bs_ex, 2.5)),
                                  exceed_bs_hi=float(np.percentile(bs_ex, 97.5)), acc_mean=float(pr["acc"].mean())))
        log(f"[stats] bootstrap {ds} H={H} done")
    bd = pd.DataFrame(brows); bd.to_csv(TAB / "m4_bootstrap_runs.csv", index=False)
    hd = pd.DataFrame(hrows); hd.to_csv(TAB / "m4_bootstrap_summary.csv", index=False)

    # ---------- (b) Wilcoxon signed-rank (from m3_runs_long.csv) ----------
    rl = pd.read_csv(TAB / "m3_runs_long.csv")
    wrows = []
    for ds, H, tau, alphas in M4_SETTINGS:
        if ds == "uci235":
            continue
        for alpha in alphas:
            s = rl[(rl.dataset == ds) & (rl.horizon == H) & (rl.tau == tau) & (rl.alpha == alpha) & (rl.delta == 0.10)]
            for metric in ["risk", "acc_rate"]:
                base = s[s.method == "rc3"].set_index(["household", "backbone"])[metric]
                for other in ["emp_household_risk", "global_ltt_pooled", "emp_pooled_risk", "cap_online", "always_accept"]:
                    o = s[s.method == other].set_index(["household", "backbone"])[metric]
                    j = pd.concat([base.rename("rc3"), o.rename("other")], axis=1).dropna()
                    if len(j) < 6:
                        wrows.append(dict(dataset=ds, horizon=H, tau=tau, alpha=alpha, metric=metric, other=other,
                                          n_pairs=len(j), median_diff=np.nan, p=np.nan))
                        continue
                    d = (j["rc3"] - j["other"]).to_numpy()
                    try:
                        p = float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
                    except ValueError:
                        p = np.nan
                    wrows.append(dict(dataset=ds, horizon=H, tau=tau, alpha=alpha, metric=metric, other=other,
                                      n_pairs=len(j), median_diff=float(np.median(d)), p=p))
    wd = pd.DataFrame(wrows)
    # Holm within each (dataset,horizon,tau,alpha,metric) family
    wd["p_holm"] = np.nan
    for _, idx in wd.groupby(["dataset", "horizon", "tau", "alpha", "metric"]).groups.items():
        sub = wd.loc[idx]
        pv = sub["p"].to_numpy(); order = np.argsort(pv); m = len(pv); adj = np.empty(m)
        run = 0.0
        for rank, i in enumerate(order):
            run = max(run, (m - rank) * pv[i])
            adj[i] = min(1.0, run)
        wd.loc[idx, "p_holm"] = adj
    wd.to_csv(TAB / "m4_wilcoxon.csv", index=False)
    log(f"[stats] wilcoxon rows={len(wd)}")

    # ---------- (c) Diebold-Mariano with Newey-West HAC ----------
    def dm_test(d, lag=None):
        d = np.asarray(d, float); T = len(d); dbar = d.mean()
        if lag is None:
            lag = int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0)))
        gamma0 = np.mean((d - dbar) ** 2)
        var = gamma0
        for l in range(1, lag + 1):
            gl = np.mean((d[l:] - dbar) * (d[:-l] - dbar))
            var += 2 * (1 - l / (lag + 1)) * gl
        if var <= 0:
            return np.nan, np.nan
        dm = dbar / np.sqrt(var / T)
        p = 2 * (1 - stats.norm.cdf(abs(dm)))
        return float(dm), float(p)

    dmrows = []
    # multi-household: backbone pairs and model vs seasonal naive
    for ds in ["london", "uci321"]:
        df = load_ds(ds)
        hhs = list(df.columns)
        if args.max_hh:
            hhs = hhs[:args.max_hh]
        for H in [1, 24]:
            for hh in hhs:
                y = df[hh].to_numpy(dtype=float)
                prep = prep_hh(y, df.index, H)
                org = prep["test"]["org"]; Y = prep["test"]["Ykw"]; den = prep["test"]["denom"]
                errs = {}
                for b in backbones:
                    p = np.load(M3_ROOT / ds / hh / f"{b}__H{H}__seed{SEED}" / "preds.npz")
                    q = p["test"].astype(float)
                    errs[b] = np.abs(q[:, 1] - Y).mean(1) / den
                naive = np.abs(y[org[:, None] + np.arange(1, H + 1)[None, :] - 24] - Y).mean(1) / den
                pairs = [("tcn", "dlinear"), ("lstm", "dlinear"), ("tcn", "lstm")]
                for a, bb in pairs:
                    dm, p = dm_test(errs[a] - errs[bb])
                    dmrows.append(dict(dataset=ds, horizon=H, backbone=hh, pair=f"{a}_vs_{bb}", kind="backbone",
                                       n=len(errs[a]), mean_diff=float((errs[a] - errs[bb]).mean()), dm=dm, p=p))
                for b in backbones:
                    dm, p = dm_test(errs[b] - naive)
                    dmrows.append(dict(dataset=ds, horizon=H, backbone=hh, pair=f"{b}_vs_naive", kind="vs_naive",
                                       n=len(errs[b]), mean_diff=float((errs[b] - naive).mean()), dm=dm, p=p))
            log(f"[stats] DM {ds} H={H} done")
    # UCI235: model vs seasonal naive per (H, backbone, seed)
    for H in [1, 24]:
        data = m1.prepare(H)
        y = data["y"]; org = data["test"]["org"]; Y = data["test"]["Ykw"]; den = data["test"]["denom"]
        naive = np.abs(y[org[:, None] + np.arange(1, H + 1)[None, :] - 24] - Y).mean(1) / den
        errs = {}
        for b in backbones:
            for s in [42, 43, 44, 45, 46]:
                p = np.load(M1_ROOT / "point" / f"uci235__{b}__H{H}__seed{s}" / "preds.npz")
                errs[(b, s)] = np.abs(p["test"].astype(float) - Y).mean(1) / den
                dm, pv = dm_test(errs[(b, s)] - naive)
                dmrows.append(dict(dataset="uci235", horizon=H, backbone=b, pair=f"{b}_vs_naive", kind="vs_naive",
                                   n=len(naive), mean_diff=float((errs[(b, s)] - naive).mean()), dm=dm, p=pv))
        for s in [42, 43, 44, 45, 46]:
            for a, bb in [("tcn", "dlinear"), ("lstm", "dlinear"), ("tcn", "lstm")]:
                dm, pv = dm_test(errs[(a, s)] - errs[(bb, s)])
                dmrows.append(dict(dataset="uci235", horizon=H, backbone=a, pair=f"{a}_vs_{bb}", kind="backbone",
                                   n=len(naive), mean_diff=float((errs[(a, s)] - errs[(bb, s)]).mean()), dm=dm, p=pv))
    dd = pd.DataFrame(dmrows)
    dd.to_csv(TAB / "m4_dm_runs.csv", index=False)
    dagg = (dd.groupby(["dataset", "horizon", "pair", "kind"], as_index=False)
              .agg(n_tests=("dm", "count"), dm_median=("dm", "median"), mean_diff_median=("mean_diff", "median"),
                   share_p05=("p", lambda x: float((x < 0.05).mean())),
                   share_a_better=("mean_diff", lambda x: float((x < 0).mean()))))
    dagg.to_csv(TAB / "m4_dm_summary.csv", index=False)
    log(f"[stats] DM rows={len(dd)} -> m4_dm_summary.csv")


# ============================================================================
# Stage: figures
# ============================================================================
def stage_figures(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.size"] = 9
    main_df = pd.read_csv(TAB / "m3_main_results.csv")

    # ---- Fig 1: nominal alpha vs empirical risk + exceedance ----
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    panels = [("london", 1, 0.40), ("london", 24, 0.40), ("uci321", 24, 0.10), ("uci321", 1, 0.10)]
    cols = {"rc3": "#4c78a8", "emp_household_risk": "#f58518", "global_ltt_pooled": "#54a24b",
            "emp_pooled_risk": "#b279a2", "cap_online": "#e45756"}
    for i, (ds, H, tau) in enumerate(panels):
        ax = axes[i // 2, i % 2]
        sub = main_df[(main_df.dataset == ds) & (main_df.horizon == H) & (main_df.tau == tau) & (main_df.delta == 0.10)]
        for m, c in cols.items():
            s = sub[sub.method == m].sort_values("alpha")
            if len(s) == 0:
                continue
            ax.plot(s.alpha, s.risk_mean, "o-", color=c, label=m, ms=4)
        ax.plot([0, 0.25], [0, 0.25], "k--", lw=1)
        ax.set_xlim(0, 0.25); ax.set_ylim(0, 0.25)
        ax.set_xlabel("nominal alpha"); ax.set_ylabel("empirical test risk (mean over hh)")
        ax.set_title(f"{ds} H={H} tau={int(tau*100)}%")
        ax.legend(fontsize=6, loc="upper left")
    plt.tight_layout(); plt.savefig(FIG / "fig_m4_nominal_vs_empirical.png", dpi=150); plt.close()

    # ---- Fig 2: drift across test quarters ----
    dq = pd.read_csv(TAB / "m4_drift_quarters_agg.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for i, (ds, H, tau) in enumerate([("uci235", 1, 0.40), ("london", 1, 0.40), ("uci321", 24, 0.10)]):
        ax = axes[i]
        s = dq[(dq.dataset == ds) & (dq.horizon == H) & (dq.tau == tau)]
        for (m, alpha), g in s.groupby(["method", "alpha"]):
            if m == "always_accept":
                continue
            g = g.sort_values("quarter")
            ax.plot(g.quarter, g.risk_mean, "o-", label=f"RC3 a={alpha}")
        al = s[s.method == "always_accept"].groupby("quarter")["risk_mean"].mean()
        ax.plot(al.index, al.values, "k--", label="always-accept")
        ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("test quarter")
        ax.set_ylabel("block risk")
        ax.set_title(f"{ds} H={H} tau={int(tau*100)}%")
        ax.legend(fontsize=6)
    plt.tight_layout(); plt.savefig(FIG / "fig_m4_drift.png", dpi=150); plt.close()

    # ---- Fig 3: failure boundary (calibration window / mismatched households) ----
    cw = pd.read_csv(TAB / "m4_calibration_window_agg.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, (ds, H, tau, alpha) in enumerate([("london", 1, 0.40, 0.10), ("uci321", 24, 0.10, 0.10)]):
        ax = axes[i]
        s = cw[(cw.dataset == ds) & (cw.horizon == H) & (cw.tau == tau) & (cw.alpha == alpha)]
        order = ["full", "q1", "q2", "q3", "q4", "mismatched_hh"]
        lab = ["full cal", "cal q1", "cal q2", "cal q3", "cal q4", "mismatched hh"]
        s = s.set_index("cal_window").reindex(order).reset_index()
        x = np.arange(len(order))
        ax.bar(x, s.exceed_rate, color=["#4c78a8", "#72b7b2", "#72b7b2", "#72b7b2", "#72b7b2", "#e45756"])
        ax.axhline(0.10, color="k", ls="--", lw=1)
        ax.set_xticks(x); ax.set_xticklabels(lab, rotation=25, ha="right", fontsize=7)
        ax.set_ylabel("exceedance rate (risk > alpha)")
        ax.set_title(f"{ds} H={H} tau={int(tau*100)}% alpha={alpha}")
    plt.tight_layout(); plt.savefig(FIG / "fig_m4_failure_boundary.png", dpi=150); plt.close()

    # ---- Fig 4: fallback system-level error ----
    fs = pd.read_csv(TAB / "m4_fallback_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for i, (ds, H) in enumerate([("uci235", 1), ("london", 1), ("uci321", 24)]):
        ax = axes[i]
        s = fs[(fs.dataset == ds) & (fs.horizon == H)]
        s = s[s.method.isin(["always_accept", "always_fallback", "oracle_safe", "rc3_a0.10", "rc3_a0.20"])]
        order = ["always_accept", "always_fallback", "oracle_safe", "rc3_a0.10", "rc3_a0.20"]
        s = s.set_index("method").reindex(order).reset_index()
        x = np.arange(len(order)); w = 0.26
        ax.bar(x - w, s["block_err_all"] if "block_err_all" in s else np.nan, w, color="k", label="model (all blocks)")
        ax.bar(x, s["sys_naive"], w, color="#f58518", label="sys: naive")
        ax.bar(x + w, s["sys_persist"], w, color="#4c78a8", label="sys: persist")
        ax.set_xticks(x); ax.set_xticklabels(order, rotation=20, ha="right", fontsize=7)
        ax.set_ylabel("block nMAE")
        ax.set_title(f"{ds} H={H} tau={int(MAIN_TAU.get(ds, {1: 0.4})[H]*100)}%")
        ax.legend(fontsize=6)
    plt.tight_layout(); plt.savefig(FIG / "fig_m4_fallback.png", dpi=150); plt.close()

    # ---- Fig 5: bootstrap CIs for RC3 risk ----
    bs = pd.read_csv(TAB / "m4_bootstrap_summary.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    labels, ys, lo, hi, cols_ = [], [], [], [], []
    k = 0
    for _, r in bs.iterrows():
        lab = f"{r.dataset} H={int(r.horizon)} a={r.alpha:.2f}"
        labels.append(lab); ys.append(r.risk_mean); lo.append(r.risk_bs_lo); hi.append(r.risk_bs_hi)
        cols_.append("#4c78a8" if r.dataset == "london" else ("#f58518" if r.dataset == "uci321" else "#54a24b"))
        k += 1
    y = np.arange(k)
    ys_a = np.asarray(ys, float); lo_a = np.minimum(np.asarray(lo, float), ys_a); hi_a = np.maximum(np.asarray(hi, float), ys_a)
    ax.errorbar(ys_a, y, xerr=[ys_a - lo_a, hi_a - ys_a], fmt="o", color="k", ms=4, capsize=3)
    for yy, xx, cc in zip(y, ys, cols_):
        ax.plot(xx, yy, "o", color=cc, ms=6)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("RC3 test risk (mean over units, 95% across-unit bootstrap CI)")
    ax.set_title("M4: bootstrap CIs (1000 reps, across households/units)")
    plt.tight_layout(); plt.savefig(FIG / "fig_m4_bootstrap.png", dpi=150); plt.close()
    log("[figures] saved fig_m4_*.png")


# ============================================================================
# Stage: freeze
# ============================================================================
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_freeze(args):
    files = []
    for pat in ["m4_*", "m3_*"]:
        for p in sorted((TAB).glob(pat + ".csv")):
            files.append(p)
    for pat in ["fig_m4_*.png", "fig_m3_*.png", "fig_m2_*.png"]:
        for p in sorted((FIG).glob(pat)):
            files.append(p)
    for p in sorted((ROOT / "scripts").glob("m[34]*.py")):
        files.append(p)
    for p in [ROOT / "scripts" / "rc3.py", ROOT / "scripts" / "m1.py", ROOT / "scripts" / "m2.py",
              ROOT / "scripts" / "data.py", ROOT / "scripts" / "models.py"]:
        files.append(p)
    man = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "n_files": len(files),
           "files": {str(p.relative_to(ROOT)): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in files}}
    atomic_write_json(ROOT / "results" / "FREEZE_M4.json", man)
    log(f"[freeze] {len(files)} files -> results/FREEZE_M4.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["drift", "fallback", "stats", "figures", "freeze", "all"])
    ap.add_argument("--max-hh", type=int, default=None)
    args = ap.parse_args()
    t0 = time.time()
    gov = m1.govern()
    log(f"govern={gov} stage={args.stage}")
    if args.stage in ("drift", "all"):
        stage_drift(args)
    if args.stage in ("fallback", "all"):
        stage_fallback(args)
    if args.stage in ("stats", "all"):
        stage_stats(args)
    if args.stage in ("figures", "all"):
        stage_figures(args)
    if args.stage in ("freeze", "all"):
        stage_freeze(args)
    log(f"stage {args.stage} done in {time.time() - t0:.1f}s")
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
