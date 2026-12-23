"""M3: multi-household extension (London LCL 40 hh, UCI321 30 hh) + decision-cost analysis.

Stages (--stage): train | eval | cost | all
  train : per-household quantile-head models (q10/q50/q90, pinball loss, 40 epochs, seed 42)
          run dir runs/m3/{dataset}/{hh}/{backbone}__H{h}__seed42/
  eval  : score = relative quantile width q_width (mean_h(q90-q10)/denom), point = q50;
          RC3 per household (household x halfday_daytype for H=1, household x daytype for H=24;
          in-household fallback only; n_min_total=80, n_min=30, m=30, Holm, delta=0.10/0.05)
          vs always-accept / oracle / global-LTT(pooled) / empirical household / empirical pooled / CAP-online;
          gate AUROC of q_width; ablations (household-only, block length, m).
  cost  : decision-cost analysis (c_FA vs c_AB) on UCI235 H=1 and London H=1 (TCN) + fallback system-level error.

M3 config: split 55/25/20 (London cal 25% per 15 §4.3), L=168, H in {1,24}, block 12h (H=1) / 24h (H=24),
tau grid {10,20,30,40}%, alpha grid {0.05,0.10,0.15,0.20}, delta 0.10 primary (0.05 sensitivity), seed 42.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import m1  # noqa: E402
import rc3  # noqa: E402
from models import build_model  # noqa: E402

ROOT = D.ROOT
TAB = D.TAB
FIG = D.FIG
M3_ROOT = ROOT / "runs" / "m3"
M1_ROOT = ROOT / "runs" / "m1"

CFG = dict(
    datasets={
        "london": D.PROC / "london_lcl_hourly_40hh.parquet",
        "uci321": D.PROC / "uci321_hourly_30hh.parquet",
    },
    cal_ratio=0.25, test_ratio=0.20, train_ratio=0.55,
    L=168, horizons=[1, 24], backbones=["dlinear", "tcn", "lstm"], seed=42,
    epochs=40, eps_floor=0.05, batch_gpu=512, batch_cpu=128, lr=1e-3,
    alphas=[0.05, 0.10, 0.15, 0.20], taus=[0.10, 0.20, 0.30, 0.40], deltas=[0.10, 0.05],
    m=30, lo=0.05, hi=0.95, n_min=30, n_min_total=80,
    block_hours={1: 12, 24: 24},
    cap_gamma=0.05,
    grouping={1: "halfday_daytype", 24: "daytype"},
)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def atomic_write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


# ============================================================================
# Data & window prep (per household)
# ============================================================================
def load_ds(name):
    df = pd.read_parquet(CFG["datasets"][name])
    df.index = pd.DatetimeIndex(df.index)
    return df


def prep_hh(y, ts, H):
    n = len(y)
    bounds = D.split_bounds(n, CFG["cal_ratio"], CFG["test_ratio"])
    tr_a, tr_b = bounds["train"]
    mu = float(np.nanmean(y[tr_a:tr_b]))
    sd = float(np.nanstd(y[tr_a:tr_b]))
    if not np.isfinite(sd) or sd <= 0:
        sd = 1.0
    out = dict(bounds=bounds, mu=mu, sd=sd, H=H, horizon=H)
    for split in ("train", "cal", "test"):
        a, b = bounds[split]
        stride = 1 if split == "train" else H
        Xkw, Ykw, org = D.build_windows(y, CFG["L"], H, a, b, stride)
        Xkw = Xkw.astype(np.float64); Ykw = Ykw.astype(np.float64); org = org.astype(np.int64)
        denom = np.maximum(Xkw[:, -24:].mean(axis=1), CFG["eps_floor"])
        out[split] = dict(X=((Xkw - mu) / sd).astype(np.float32), Y=((Ykw - mu) / sd).astype(np.float32),
                          Xkw=Xkw, Ykw=Ykw, org=org, ts_org=ts[org], denom=denom)
    return out


# ============================================================================
# Stage: train (quantile-head models per household / backbone / horizon)
# ============================================================================
def stage_train(args):
    datasets = args.datasets.split(",") if args.datasets else list(CFG["datasets"])
    horizons = [int(x) for x in args.horizons.split(",")] if args.horizons else CFG["horizons"]
    backbones = args.backbones.split(",") if args.backbones else CFG["backbones"]
    for ds in datasets:
        df = load_ds(ds)
        hhs = list(df.columns)
        if args.max_hh:
            hhs = hhs[:args.max_hh]
        log(f"[train] {ds}: {len(hhs)} households x {len(backbones)} backbones x {len(horizons)} horizons")
        for hi, hh in enumerate(hhs):
            y = df[hh].to_numpy(dtype=np.float64)
            ts = df.index
            for H in horizons:
                prep = prep_hh(y, ts, H)
                for b in backbones:
                    device = m1.resolve_device(b, args.device)
                    if device.type == "cpu":
                        torch.set_num_threads(args.threads)
                    run_dir = M3_ROOT / ds / hh / f"{b}__H{H}__seed{CFG['seed']}"
                    preds = m1.fit_model(run_dir, "quantile", b, H, CFG["seed"], args.epochs,
                                         prep["train"]["X"], prep["train"]["Y"],
                                         {"cal": prep["cal"]["X"], "test": prep["test"]["X"]},
                                         device, prep["mu"], prep["sd"],
                                         batch_size=CFG["batch_gpu"] if device.type == "cuda" else CFG["batch_cpu"],
                                         lr=CFG["lr"])
                    if preds is not None:
                        m = m1.write_quantile_metrics(run_dir, preds, prep)
                        log(f"  [{ds}] {hh} H={H} {b}: test PICP80={m['test']['picp80']:.3f} "
                            f"width_rel={m['test']['width_rel_mean']:.4f}")
            if (hi + 1) % 5 == 0:
                log(f"[train] {ds}: {hi + 1}/{len(hhs)} households done")


# ============================================================================
# Scores for a run: point = q50, score = relative quantile width
# ============================================================================
def run_scores(ds, hh, H, backbone, prep, device=None):
    """Load saved cal/test preds; predict train with the saved checkpoint (cached); return s/e per split."""
    run_dir = M3_ROOT / ds / hh / f"{backbone}__H{H}__seed{CFG['seed']}"
    p = np.load(run_dir / "preds.npz")
    out = {}
    for split in ("cal", "test"):
        q = p[split].astype(np.float64)          # [N,3,H]
        s = (q[:, 2] - q[:, 0]).mean(axis=1) / prep[split]["denom"]
        e = np.abs(q[:, 1] - prep[split]["Ykw"]).mean(axis=1) / prep[split]["denom"]
        out[split] = dict(s=s, e=e)
    # train scores: cached on disk; otherwise reload model and predict train windows
    cache = run_dir / "s_train.npy"
    if cache.exists():
        s_tr = np.load(cache)
    else:
        if device is None:
            device = torch.device("cuda") if (torch.cuda.is_available() and backbone != "dlinear") else torch.device("cpu")
        ckpt = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        model = build_model(backbone, CFG["L"], 3 * H).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        Xtr = prep["train"]["X"]
        outs = []
        with torch.no_grad():
            for i in range(0, len(Xtr), 4096):
                xb = torch.from_numpy(Xtr[i:i + 4096]).to(device)
                outs.append(model(xb).cpu().numpy())
        o = np.vstack(outs).astype(np.float64).reshape(len(Xtr), 3, H) * prep["sd"] + prep["mu"]
        s_tr = (o[:, 2] - o[:, 0]).mean(axis=1) / prep["train"]["denom"]
        np.save(cache, s_tr.astype(np.float32))
    out["train"] = dict(s=s_tr, e=None)
    return out


# ============================================================================
# Multi-household LTT with custom parent map (in-household fallback only)
# ============================================================================
def ltt_select_parents(blocks_cal, Lambda_by_group, parent_map, alpha, delta, tau,
                       n_min=30, n_min_total=80, procedure="holm", fallback=True):
    """Parent groups (labels ending in '|ALL', parent_map None) are tested on ALL cal blocks of the
    household; subgroup labels are tested on their own cal blocks (fallback to parent if n < n_min_total)."""
    def _sub(g):
        if parent_map.get(g, "x") is None and g.endswith("|ALL"):
            return blocks_cal
        return blocks_cal[blocks_cal["group"] == g]
    details = {}
    for g, Lambda in Lambda_by_group.items():
        sub = _sub(g)
        details[g] = rc3.ltt_group(sub["s_B"].to_numpy(), sub["e_B"].to_numpy(), Lambda, alpha, delta, tau,
                                   n_min=n_min, procedure=procedure)
    final = {}
    for g in Lambda_by_group:
        n_g = int(len(_sub(g)))
        is_parent = parent_map.get(g, "x") is None and g.endswith("|ALL")
        if n_g >= n_min_total or is_parent:
            d = details[g]
            final[g] = dict(lambda_hat=d["lambda_hat"], source="own" if not d["abstain"] else "abstain", n_cal=n_g)
        elif not fallback:
            final[g] = dict(lambda_hat=None, source="abstain", n_cal=n_g)
        else:
            p = parent_map.get(g)
            dpar = details.get(p) if p is not None else None
            if dpar is not None and dpar["n_cal"] >= n_min_total and not dpar["abstain"]:
                final[g] = dict(lambda_hat=dpar["lambda_hat"], source=f"fallback:{p}", n_cal=n_g)
            else:
                final[g] = dict(lambda_hat=None, source="abstain", n_cal=n_g)
    return final, details


def household_groups(block_df, hh, H, grouping):
    """Group labels within one household: '<hh>|ALL' + '<hh>|<subgroup>'."""
    if grouping == "household":
        return np.array([f"{hh}|ALL"] * len(block_df), dtype=object)
    sub = rc3.group_labels(block_df, grouping)
    return np.array([f"{hh}|{g}" for g in sub], dtype=object)


def household_parent_map(hh, H, grouping):
    pm = {f"{hh}|ALL": None}
    if grouping != "household":
        for g in rc3.group_names(grouping):
            pm[f"{hh}|{g}"] = f"{hh}|ALL"
    return pm


def eval_household(rows, hh, ds, H, backbone, sc, prep, alpha_grid, tau_grid, delta_grid):
    """Run RC3 + baselines for one household and append per-run rows (dicts) to rows."""
    bh = CFG["block_hours"][H]
    grp = CFG["grouping"][H]
    btr = rc3.make_blocks(prep["train"]["ts_org"], sc["train"]["s"], None, bh)
    bcal = rc3.make_blocks(prep["cal"]["ts_org"], sc["cal"]["s"], sc["cal"]["e"], bh)
    bte = rc3.make_blocks(prep["test"]["ts_org"], sc["test"]["s"], sc["test"]["e"], bh)
    # groups: primary (household x subgroup) and household-only
    for grp_name, grouping in (("hh_grouped", grp), ("hh_only", "household")):
        gtr = household_groups(btr, hh, H, grouping)
        gcal = household_groups(bcal, hh, H, grouping)
        gte = household_groups(bte, hh, H, grouping)
        pm = household_parent_map(hh, H, grouping)
        names = list(pm.keys())
        Lam = {}
        for g in names:
            vals = btr["s_B"].to_numpy()[gtr == g]
            Lam[g] = rc3.lambda_grid(vals, m=CFG["m"], lo=CFG["lo"], hi=CFG["hi"]) if len(vals) >= 10 else None
        lam_all = rc3.lambda_grid(btr["s_B"].to_numpy(), m=CFG["m"], lo=CFG["lo"], hi=CFG["hi"])
        for g in names:
            if Lam[g] is None:
                Lam[g] = lam_all
        bcal_g = bcal.assign(group=gcal)
        bte_g = bte.assign(group=gte)
        g_eval = household_groups(bte, hh, H, grp)  # worst-group always under primary grouping
        for tau in tau_grid:
            for alpha in alpha_grid:
                for delta in delta_grid:
                    final, details = ltt_select_parents(bcal_g, Lam, pm, alpha, delta, tau,
                                                        n_min=CFG["n_min"], n_min_total=CFG["n_min_total"])
                    acc = rc3.lambda_vector(bte_g["group"].to_numpy(), final) >= bte_g["s_B"].to_numpy()
                    ev = rc3.eval_decision(acc, bte_g["e_B"].to_numpy(), g_eval, tau)
                    acc_cal = rc3.lambda_vector(bcal_g["group"].to_numpy(), final) >= bcal_g["s_B"].to_numpy()
                    evc = rc3.eval_decision(acc_cal, bcal_g["e_B"].to_numpy(), bcal_g["group"].to_numpy(), tau)
                    rows.append(dict(dataset=ds, household=hh, horizon=H, backbone=backbone,
                                     method="rc3" if grp_name == "hh_grouped" else "rc3_hh_only",
                                     grouping=grouping, tau=tau, alpha=alpha, delta=delta,
                                     n_test=ev["n"], n_acc=ev["n_acc"], acc_rate=ev["acc_rate"], risk=ev["risk"],
                                     worst_group_risk=ev["worst_group_risk"], worst_group=ev["worst_group"],
                                     cal_acc=evc["acc_rate"], cal_risk=evc["risk"],
                                     abstain=int(ev["n_acc"] == 0),
                                     exceed=int(ev["risk"] is not None and ev["risk"] > alpha),
                                     exceed_worst=int(ev["worst_group_risk"] is not None and ev["worst_group_risk"] > alpha)))
                    if grp_name == "hh_grouped" and delta == 0.10:
                        # baselines: empirical household risk, CAP-online (per household, all cal blocks)
                        lam_hh = rc3.empirical_risk_threshold(
                            bcal_g["s_B"].to_numpy(), bcal_g["e_B"].to_numpy(),
                            Lam[f"{hh}|ALL"], alpha, tau, n_min=CFG["n_min"])
                        acc_er = bte_g["s_B"].to_numpy() <= (lam_hh if lam_hh is not None else -np.inf)
                        ev_er = rc3.eval_decision(acc_er, bte_g["e_B"].to_numpy(), g_eval, tau)
                        rows.append(dict(dataset=ds, household=hh, horizon=H, backbone=backbone,
                                         method="emp_household_risk", grouping="household",
                                         tau=tau, alpha=alpha, delta=0.10,
                                         n_test=ev_er["n"], n_acc=ev_er["n_acc"], acc_rate=ev_er["acc_rate"],
                                         risk=ev_er["risk"], worst_group_risk=ev_er["worst_group_risk"],
                                         worst_group=ev_er["worst_group"], cal_acc=None, cal_risk=None,
                                         abstain=int(ev_er["n_acc"] == 0),
                                         exceed=int(ev_er["risk"] is not None and ev_er["risk"] > alpha),
                                         exceed_worst=int(ev_er["worst_group_risk"] is not None and ev_er["worst_group_risk"] > alpha)))
                        lam0 = lam_hh if lam_hh is not None else float(np.median(bcal_g["s_B"].to_numpy()))
                        acc_cap = rc3.cap_online_decide(bte_g["s_B"].to_numpy(), bte_g["e_B"].to_numpy(), lam0,
                                                        alpha, tau, gamma=CFG["cap_gamma"])
                        ev_cap = rc3.eval_decision(acc_cap, bte_g["e_B"].to_numpy(), g_eval, tau)
                        rows.append(dict(dataset=ds, household=hh, horizon=H, backbone=backbone,
                                         method="cap_online", grouping="household",
                                         tau=tau, alpha=alpha, delta=0.10,
                                         n_test=ev_cap["n"], n_acc=ev_cap["n_acc"], acc_rate=ev_cap["acc_rate"],
                                         risk=ev_cap["risk"], worst_group_risk=ev_cap["worst_group_risk"],
                                         worst_group=ev_cap["worst_group"], cal_acc=None, cal_risk=None,
                                         abstain=int(ev_cap["n_acc"] == 0),
                                         exceed=int(ev_cap["risk"] is not None and ev_cap["risk"] > alpha),
                                         exceed_worst=int(ev_cap["worst_group_risk"] is not None and ev_cap["worst_group_risk"] > alpha)))
    # always-accept & oracle (household-level, primary grouping for worst-group)
    g_eval = household_groups(bte, hh, H, grp)
    for tau in tau_grid:
        ev = rc3.eval_decision(np.ones(len(bte), dtype=bool), bte["e_B"].to_numpy(), g_eval, tau)
        rows.append(dict(dataset=ds, household=hh, horizon=H, backbone=backbone, method="always_accept",
                         grouping="household", tau=tau, alpha=np.nan, delta=0.10,
                         n_test=ev["n"], n_acc=ev["n_acc"], acc_rate=1.0, risk=ev["risk"],
                         worst_group_risk=ev["worst_group_risk"], worst_group=ev["worst_group"],
                         cal_acc=1.0, cal_risk=None, abstain=0, exceed=np.nan, exceed_worst=np.nan))
        ev_o = rc3.eval_decision(bte["e_B"].to_numpy() <= tau, bte["e_B"].to_numpy(), g_eval, tau)
        rows.append(dict(dataset=ds, household=hh, horizon=H, backbone=backbone, method="oracle",
                         grouping="household", tau=tau, alpha=np.nan, delta=0.10,
                         n_test=ev_o["n"], n_acc=ev_o["n_acc"], acc_rate=ev_o["acc_rate"], risk=ev_o["risk"],
                         worst_group_risk=ev_o["worst_group_risk"], worst_group=ev_o["worst_group"],
                         cal_acc=None, cal_risk=None, abstain=0, exceed=0, exceed_worst=0))


# ============================================================================
# Stage: eval
# ============================================================================
def stage_eval(args):
    from sklearn.metrics import roc_auc_score, average_precision_score
    datasets = args.datasets.split(",") if args.datasets else list(CFG["datasets"])
    horizons = [int(x) for x in args.horizons.split(",")] if args.horizons else CFG["horizons"]
    backbones = args.backbones.split(",") if args.backbones else CFG["backbones"]
    rows, auroc_rows, lam_rows = [], [], []
    for ds in datasets:
        df = load_ds(ds)
        hhs = list(df.columns)
        if args.max_hh:
            hhs = hhs[:args.max_hh]
        log(f"[eval] {ds}: {len(hhs)} households")
        for H in horizons:
            bh = CFG["block_hours"][H]
            grp = CFG["grouping"][H]
            # per-household blocks for pooled baselines
            for b in backbones:
                preps, scs = {}, {}
                for hh in hhs:
                    y = df[hh].to_numpy(dtype=np.float64)
                    prep = prep_hh(y, df.index, H)
                    preps[hh] = prep
                    scs[hh] = run_scores(ds, hh, H, b, prep, device="cpu")
                    # gate AUROC of q_width (window & block level)
                    for tau in CFG["taus"]:
                        y_w = (scs[hh]["test"]["e"] > tau).astype(int)
                        if 0 < y_w.sum() < len(y_w):
                            auroc_rows.append(dict(dataset=ds, horizon=H, backbone=b, household=hh, tau=tau,
                                                   level="window",
                                                   auroc=float(roc_auc_score(y_w, scs[hh]["test"]["s"])),
                                                   aupr=float(average_precision_score(y_w, scs[hh]["test"]["s"]))))
                        bt = rc3.make_blocks(prep["test"]["ts_org"], scs[hh]["test"]["s"], scs[hh]["test"]["e"], bh)
                        y_b = (bt["e_B"].to_numpy() > tau).astype(int)
                        if 0 < y_b.sum() < len(y_b):
                            auroc_rows.append(dict(dataset=ds, horizon=H, backbone=b, household=hh, tau=tau,
                                                   level="block",
                                                   auroc=float(roc_auc_score(y_b, bt["s_B"].to_numpy())),
                                                   aupr=float(average_precision_score(y_b, bt["s_B"].to_numpy()))))
                # RC3 + per-household baselines
                for hh in hhs:
                    eval_household(rows, hh, ds, H, b, scs[hh], preps[hh], CFG["alphas"], CFG["taus"], CFG["deltas"])
                # pooled baselines: pool cal/test blocks across households; Lambda from pooled train blocks
                cal_pool, test_pool, train_pool = [], [], []
                for hh in hhs:
                    prep = preps[hh]; sc = scs[hh]
                    cal_pool.append(rc3.make_blocks(prep["cal"]["ts_org"], sc["cal"]["s"], sc["cal"]["e"], bh).assign(household=hh))
                    test_pool.append(rc3.make_blocks(prep["test"]["ts_org"], sc["test"]["s"], sc["test"]["e"], bh).assign(household=hh))
                    train_pool.append(rc3.make_blocks(prep["train"]["ts_org"], sc["train"]["s"], None, bh).assign(household=hh))
                cal_pool = pd.concat(cal_pool, ignore_index=True)
                test_pool = pd.concat(test_pool, ignore_index=True)
                train_pool = pd.concat(train_pool, ignore_index=True)
                Lam_pool = {"ALL": rc3.lambda_grid(train_pool["s_B"].to_numpy(), m=CFG["m"], lo=CFG["lo"], hi=CFG["hi"])}
                cal_pool["group"] = "ALL"; test_pool["group"] = "ALL"
                for tau in CFG["taus"]:
                    # household-level worst group for evaluation
                    g_eval_map = {hh: household_groups(test_pool[test_pool["household"] == hh], hh, H, grp)
                                  for hh in hhs}
                    for alpha in CFG["alphas"]:
                        final, _ = rc3.ltt_select(cal_pool, Lam_pool, "global", alpha, 0.10, tau,
                                                  n_min=CFG["n_min"], n_min_total=CFG["n_min_total"])
                        acc = rc3.lambda_vector(test_pool["group"].to_numpy(), final) >= test_pool["s_B"].to_numpy()
                        for hh in hhs:
                            m = test_pool["household"].to_numpy() == hh
                            ev = rc3.eval_decision(acc[m], test_pool.loc[m, "e_B"].to_numpy(), g_eval_map[hh], tau)
                            rows.append(dict(dataset=ds, household=hh, horizon=H, backbone=b, method="global_ltt_pooled",
                                             grouping="pooled", tau=tau, alpha=alpha, delta=0.10,
                                             n_test=ev["n"], n_acc=ev["n_acc"], acc_rate=ev["acc_rate"], risk=ev["risk"],
                                             worst_group_risk=ev["worst_group_risk"], worst_group=ev["worst_group"],
                                             cal_acc=None, cal_risk=None, abstain=int(ev["n_acc"] == 0),
                                             exceed=int(ev["risk"] is not None and ev["risk"] > alpha),
                                             exceed_worst=int(ev["worst_group_risk"] is not None and ev["worst_group_risk"] > alpha)))
                        lam_pool = rc3.empirical_risk_threshold(cal_pool["s_B"].to_numpy(), cal_pool["e_B"].to_numpy(),
                                                                Lam_pool["ALL"], alpha, tau, n_min=CFG["n_min"])
                        acc_e = test_pool["s_B"].to_numpy() <= (lam_pool if lam_pool is not None else -np.inf)
                        for hh in hhs:
                            m = test_pool["household"].to_numpy() == hh
                            ev = rc3.eval_decision(acc_e[m], test_pool.loc[m, "e_B"].to_numpy(), g_eval_map[hh], tau)
                            rows.append(dict(dataset=ds, household=hh, horizon=H, backbone=b, method="emp_pooled_risk",
                                             grouping="pooled", tau=tau, alpha=alpha, delta=0.10,
                                             n_test=ev["n"], n_acc=ev["n_acc"], acc_rate=ev["acc_rate"], risk=ev["risk"],
                                             worst_group_risk=ev["worst_group_risk"], worst_group=ev["worst_group"],
                                             cal_acc=None, cal_risk=None, abstain=int(ev["n_acc"] == 0),
                                             exceed=int(ev["risk"] is not None and ev["risk"] > alpha),
                                             exceed_worst=int(ev["worst_group_risk"] is not None and ev["worst_group_risk"] > alpha)))
                log(f"[eval] {ds} H={H} backbone={b}: done ({len(hhs)} hh)")
                # save intermediate to avoid loss on long runs
                pd.DataFrame(rows).to_csv(TAB / "m3_runs_long.csv", index=False)
                pd.DataFrame(auroc_rows).to_csv(TAB / "m3_gate_auroc_by_hh.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(TAB / "m3_runs_long.csv", index=False)
    pd.DataFrame(auroc_rows).to_csv(TAB / "m3_gate_auroc_by_hh.csv", index=False)

    # ---- aggregate across households ----
    key = ["dataset", "horizon", "backbone", "method", "grouping", "tau", "alpha", "delta"]
    agg = (df.groupby(key, dropna=False, as_index=False)
             .agg(n_hh=("risk", "count"),
                  acc_mean=("acc_rate", "mean"), acc_median=("acc_rate", "median"),
                  risk_mean=("risk", "mean"), risk_median=("risk", "median"),
                  risk_worst_hh=("risk", "max"),
                  worst_group_mean=("worst_group_risk", "mean"), worst_group_max=("worst_group_risk", "max"),
                  exceed_rate=("exceed", "mean"), exceed_worst_rate=("exceed_worst", "mean"),
                  abstain_rate=("abstain", "mean"), n_acc_mean=("n_acc", "mean")))
    agg.to_csv(TAB / "m3_main_results.csv", index=False)
    # gate AUROC summary
    if len(auroc_rows):
        ad = pd.DataFrame(auroc_rows)
        ag = (ad.groupby(["dataset", "horizon", "backbone", "tau", "level"], as_index=False)
                .agg(auroc_mean=("auroc", "mean"), auroc_median=("auroc", "median"),
                     auroc_min=("auroc", "min"), aupr_mean=("aupr", "mean"), n_hh=("auroc", "count")))
        ag.to_csv(TAB / "m3_gate_auroc_summary.csv", index=False)
        piv = ag.pivot_table(index=["dataset", "horizon", "tau"], columns="level", values="auroc_mean")
        piv.to_csv(TAB / "m3_gate_auroc_pivot.csv")
        print("\n=== q_width gate AUROC (mean over 3 backbones x households) ===")
        print(piv.round(3).to_string())
    log(f"[eval] rows={len(df)} -> m3_main_results.csv")


# ============================================================================
# Stage: cost (decision cost + fallback system-level)
# ============================================================================
def cost_curves_uci235():
    """Decision-cost analysis on UCI235 H=1 tau=40% using M1 preds + err_pred score (same as M2)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    H, bh, tau, grp = 1, 12, 0.40, "halfday_daytype"
    data = m1.prepare(H)
    eps = m1.M1CFG["eps_floor_kw"]
    F = {k: m1.window_features(data[k]["Xkw"], data[k]["ts_org"], H, eps) for k in ("train", "cal", "test")}
    rows = []
    for b in ["dlinear", "tcn", "lstm"]:
        oof = np.load(M1_ROOT / "oof" / f"uci235__{b}__H{H}__oof.npz")["e_oof"].astype(float)
        gbr = HistGradientBoostingRegressor(loss="squared_error", max_iter=300, learning_rate=0.05,
                                            max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0, random_state=42)
        gbr.fit(F["train"], np.log(oof + 1e-3))
        s = {k: gbr.predict(F[k]) for k in ("train", "cal", "test")}
        btr = rc3.make_blocks(data["train"]["ts_org"], s["train"], None, bh)
        for seed in [42, 43, 44, 45, 46]:
            p = np.load(M1_ROOT / "point" / f"uci235__{b}__H{H}__seed{seed}" / "preds.npz")
            e_cal = np.abs(p["cal"].astype(float) - data["cal"]["Ykw"]).mean(1) / data["cal"]["denom"]
            e_te = np.abs(p["test"].astype(float) - data["test"]["Ykw"]).mean(1) / data["test"]["denom"]
            bcal = rc3.make_blocks(data["cal"]["ts_org"], s["cal"], e_cal, bh)
            bte = rc3.make_blocks(data["test"]["ts_org"], s["test"], e_te, bh)
            for df_ in (bcal, bte):
                df_["group"] = rc3.group_labels(df_, grp)
            # fallback variants on test windows: seasonal naive (24h lag), persistence, q90 upper bound
            y = data["y"]
            org = data["test"]["org"]; Yte = data["test"]["Ykw"]; den_te = data["test"]["denom"]
            q9 = np.load(M1_ROOT / "quantile" / f"uci235__{b}__H{H}__seed{seed}" / "preds.npz")["test"][:, 2, :].astype(float)
            fb_win = {
                "naive": np.abs(y[org[:, None] + np.arange(1, H + 1)[None, :] - 24] - Yte).mean(1) / den_te,
                "persist": np.abs(y[org[:, None] + np.arange(0, H)[None, :]] - Yte).mean(1) / den_te,
                "q90": np.abs(q9 - Yte).mean(1) / den_te,
            }
            FB = {k: rc3.make_blocks(data["test"]["ts_org"], s["test"], v, bh)["e_B"].to_numpy() for k, v in fb_win.items()}
            e_te = bte["e_B"].to_numpy()
            def add_row(method, alpha, acc, extra=None):
                row = dict(dataset="uci235", horizon=H, backbone=b, seed=seed, tau=tau, method=method, alpha=alpha,
                           acc=float(acc.mean()), risk=float((e_te[acc] > tau).mean()) if acc.any() else np.nan,
                           n_acc=int(acc.sum()), block_err_model=float(e_te.mean()),
                           block_err_fb_naive=float(FB["naive"].mean()), block_err_fb_persist=float(FB["persist"].mean()),
                           block_err_fb_q90=float(FB["q90"].mean()),
                           block_err_sys_naive=float(np.where(acc, e_te, FB["naive"]).mean()),
                           block_err_sys_persist=float(np.where(acc, e_te, FB["persist"]).mean()),
                           block_err_sys_q90=float(np.where(acc, e_te, FB["q90"]).mean()))
                row["block_err_fallback"] = row["block_err_fb_naive"]
                row["block_err_system"] = row["block_err_sys_naive"]
                if extra:
                    row.update(extra)
                rows.append(row)
            lam_grid = np.quantile(bcal["s_B"].to_numpy(), np.linspace(0.02, 0.98, 49))
            curves = []
            for lam in lam_grid:
                for split, blk in (("cal", bcal), ("test", bte)):
                    acc = blk["s_B"].to_numpy() <= lam
                    n = int(acc.sum())
                    r = float((blk["e_B"].to_numpy()[acc] > tau).mean()) if n else np.nan
                    curves.append(dict(split=split, lam=float(lam), acc=float(n / len(blk)), risk=r, n_acc=n))
            cdf = pd.DataFrame(curves)
            Lam_g = {"ALL": rc3.lambda_grid(btr["s_B"].to_numpy(), m=CFG["m"])}
            gtr = rc3.group_labels(btr, grp)
            for g in rc3.group_names(grp):
                Lam_g[g] = rc3.lambda_grid(btr["s_B"].to_numpy()[gtr == g], m=CFG["m"])
            for alpha in (0.10, 0.15, 0.20):
                final, _ = rc3.ltt_select(bcal, Lam_g, grp, alpha, 0.10, tau, n_min=30, n_min_total=100)
                acc = rc3.lambda_vector(bte["group"].to_numpy(), final) >= bte["s_B"].to_numpy()
                add_row(f"rc3_grouped_a{alpha:.2f}", alpha, acc)
            for alpha in (0.10, 0.15, 0.20):
                lam_e = rc3.empirical_risk_threshold(bcal["s_B"].to_numpy(), bcal["e_B"].to_numpy(), Lam_g["ALL"], alpha, tau, n_min=30)
                add_row(f"emp_global_a{alpha:.2f}", alpha, bte["s_B"].to_numpy() <= (lam_e if lam_e is not None else -np.inf))
            add_row("always_accept", np.nan, np.ones(len(bte), dtype=bool))
            add_row("always_fallback", np.nan, np.zeros(len(bte), dtype=bool))
            add_row("oracle_safe_fallback", np.nan, e_te <= tau)
            for rho in (1.0, 2.0, 5.0, 10.0, 20.0, 50.0):
                c_test = cdf[cdf["split"] == "test"].copy()
                c_cal = cdf[cdf["split"] == "cal"].copy()
                c_test["cost"] = rho * c_test["acc"] * c_test["risk"].fillna(0) + (1 - c_test["acc"])
                c_cal["cost"] = rho * c_cal["acc"] * c_cal["risk"].fillna(0) + (1 - c_cal["acc"])
                best_test = c_test.loc[c_test["cost"].idxmin()]
                best_cal = c_cal.loc[c_cal["cost"].idxmin()]
                rows.append(dict(dataset="uci235", horizon=H, backbone=b, seed=seed, tau=tau,
                                 method=f"cost_opt_test_rho{rho:g}", alpha=1.0 / (1.0 + rho),
                                 acc=float(best_test["acc"]), risk=float(best_test["risk"]) if pd.notna(best_test["risk"]) else np.nan,
                                 block_err_model=np.nan, block_err_fb_naive=np.nan, block_err_fb_persist=np.nan,
                                 block_err_fb_q90=np.nan, block_err_sys_naive=np.nan, block_err_sys_persist=np.nan,
                                 block_err_sys_q90=np.nan, block_err_fallback=np.nan, block_err_system=np.nan,
                                 n_acc=int(best_test["n_acc"]), cost=float(best_test["cost"])))
                rows.append(dict(dataset="uci235", horizon=H, backbone=b, seed=seed, tau=tau,
                                 method=f"cost_opt_cal_rho{rho:g}", alpha=1.0 / (1.0 + rho),
                                 acc=float(best_cal["acc"]), risk=np.nan,
                                 block_err_model=np.nan, block_err_fb_naive=np.nan, block_err_fb_persist=np.nan,
                                 block_err_fb_q90=np.nan, block_err_sys_naive=np.nan, block_err_sys_persist=np.nan,
                                 block_err_sys_q90=np.nan, block_err_fallback=np.nan, block_err_system=np.nan,
                                 n_acc=int(best_cal["n_acc"]), cost=float(best_cal["cost"])))
    return pd.DataFrame(rows)


def cost_london(hhs=None, backbone="tcn"):
    """Decision-cost + fallback system-level on London H=1 tau=40% (per household, TCN)."""
    ds = "london"; H = 1; bh = 12; tau = 0.40; grp = "halfday_daytype"
    df = load_ds(ds)
    hh_list = list(df.columns) if hhs is None else hhs
    rows = []
    for hh in hh_list:
        y = df[hh].to_numpy(dtype=np.float64)
        prep = prep_hh(y, df.index, H)
        sc = run_scores(ds, hh, H, backbone, prep, device="cpu")
        btr = rc3.make_blocks(prep["train"]["ts_org"], sc["train"]["s"], None, bh)
        bcal = rc3.make_blocks(prep["cal"]["ts_org"], sc["cal"]["s"], sc["cal"]["e"], bh)
        bte = rc3.make_blocks(prep["test"]["ts_org"], sc["test"]["s"], sc["test"]["e"], bh)
        gcal = household_groups(bcal, hh, H, grp); gte = household_groups(bte, hh, H, grp)
        bcal["group"] = gcal; bte["group"] = gte
        pm = household_parent_map(hh, H, grp)
        Lam = {}
        for g in pm:
            sub = btr["s_B"].to_numpy()[household_groups(btr, hh, H, grp) == g]
            Lam[g] = rc3.lambda_grid(sub, m=CFG["m"]) if len(sub) >= 10 else rc3.lambda_grid(btr["s_B"].to_numpy(), m=CFG["m"])
        # fallback variants on test windows: seasonal naive (24h lag), persistence (last value), q90 upper bound
        org = prep["test"]["org"]; Y = prep["test"]["Ykw"]; den = prep["test"]["denom"]
        q9 = np.load(M3_ROOT / ds / hh / f"{backbone}__H{H}__seed{CFG['seed']}" / "preds.npz")["test"][:, 2, :].astype(float)
        fb_win = {
            "naive": np.abs(y[org[:, None] + np.arange(1, H + 1)[None, :] - 24] - Y).mean(1) / den,
            "persist": np.abs(y[org[:, None] + np.arange(0, H)[None, :]] - Y).mean(1) / den,
            "q90": np.abs(q9 - Y).mean(1) / den,
        }
        FB = {k: rc3.make_blocks(prep["test"]["ts_org"], sc["test"]["s"], v, bh)["e_B"].to_numpy() for k, v in fb_win.items()}
        e_te = bte["e_B"].to_numpy()
        def add_row(method, alpha, acc, extra=None):
            row = dict(dataset=ds, horizon=H, backbone=backbone, household=hh, tau=tau, method=method, alpha=alpha,
                       acc=float(acc.mean()), risk=float((e_te[acc] > tau).mean()) if acc.any() else np.nan,
                       n_acc=int(acc.sum()), block_err_model=float(e_te.mean()),
                       block_err_fb_naive=float(FB["naive"].mean()), block_err_fb_persist=float(FB["persist"].mean()),
                       block_err_fb_q90=float(FB["q90"].mean()),
                       block_err_sys_naive=float(np.where(acc, e_te, FB["naive"]).mean()),
                       block_err_sys_persist=float(np.where(acc, e_te, FB["persist"]).mean()),
                       block_err_sys_q90=float(np.where(acc, e_te, FB["q90"]).mean()))
            row["block_err_fallback"] = row["block_err_fb_naive"]
            row["block_err_system"] = row["block_err_sys_naive"]
            if extra:
                row.update(extra)
            rows.append(row)
        # cost curve
        lam_grid = np.quantile(bcal["s_B"].to_numpy(), np.linspace(0.02, 0.98, 49))
        cdf = []
        for lam in lam_grid:
            for split, blk in (("cal", bcal), ("test", bte)):
                acc = blk["s_B"].to_numpy() <= lam
                n = int(acc.sum())
                r = float((blk["e_B"].to_numpy()[acc] > tau).mean()) if n else np.nan
                cdf.append(dict(split=split, lam=float(lam), acc=float(n / len(blk)), risk=r, n_acc=n))
        cdf = pd.DataFrame(cdf)
        for alpha in (0.10, 0.15, 0.20):
            final, _ = ltt_select_parents(bcal, Lam, pm, alpha, 0.10, tau, n_min=CFG["n_min"], n_min_total=CFG["n_min_total"])
            acc = rc3.lambda_vector(bte["group"].to_numpy(), final) >= bte["s_B"].to_numpy()
            add_row(f"rc3_grouped_a{alpha:.2f}", alpha, acc)
        lam_e = rc3.empirical_risk_threshold(bcal["s_B"].to_numpy(), bcal["e_B"].to_numpy(),
                                             Lam[f"{hh}|ALL"], 0.10, tau, n_min=30)
        add_row("emp_household_a0.10", 0.10, bte["s_B"].to_numpy() <= (lam_e if lam_e is not None else -np.inf))
        add_row("always_accept", np.nan, np.ones(len(bte), dtype=bool))
        add_row("always_fallback", np.nan, np.zeros(len(bte), dtype=bool))
        add_row("oracle_safe_fallback", np.nan, e_te <= tau)
        for rho in (1.0, 2.0, 5.0, 10.0, 20.0, 50.0):
            c_test = cdf[cdf["split"] == "test"].copy()
            c_test["cost"] = rho * c_test["acc"] * c_test["risk"].fillna(0) + (1 - c_test["acc"])
            best_test = c_test.loc[c_test["cost"].idxmin()]
            rows.append(dict(dataset=ds, horizon=H, backbone=backbone, household=hh, tau=tau,
                             method=f"cost_opt_test_rho{rho:g}", alpha=1.0 / (1.0 + rho),
                             acc=float(best_test["acc"]),
                             risk=float(best_test["risk"]) if pd.notna(best_test["risk"]) else np.nan,
                             block_err_model=np.nan, block_err_fb_naive=np.nan, block_err_fb_persist=np.nan,
                             block_err_fb_q90=np.nan, block_err_sys_naive=np.nan, block_err_sys_persist=np.nan,
                             block_err_sys_q90=np.nan, block_err_fallback=np.nan, block_err_system=np.nan,
                             n_acc=int(best_test["n_acc"]), cost=float(best_test["cost"])))
    return pd.DataFrame(rows)


def stage_cost(args):
    rows = []
    log("[cost] UCI235 H=1 tau=40% ...")
    u = cost_curves_uci235()
    u.to_csv(TAB / "m3_cost_uci235_runs.csv", index=False)
    rows.append(u)
    log(f"[cost] UCI235 done ({len(u)} rows)")
    if args.datasets is None or "london" in args.datasets.split(","):
        log("[cost] London H=1 tau=40% TCN ...")
        l = cost_london(hhs=None if not args.max_hh else list(load_ds("london").columns[:args.max_hh]))
        l.to_csv(TAB / "m3_cost_london_runs.csv", index=False)
        rows.append(l)
        log(f"[cost] London done ({len(l)} rows)")
    allc = pd.concat(rows, ignore_index=True)
    # summary
    s = (allc.groupby(["dataset", "horizon", "backbone", "tau", "method", "alpha"], dropna=False, as_index=False)
             .agg(n=("acc", "count"), acc=("acc", "mean"), risk=("risk", "mean"),
                  block_err_model=("block_err_model", "mean"),
                  block_err_fb_naive=("block_err_fb_naive", "mean"), block_err_fb_persist=("block_err_fb_persist", "mean"),
                  block_err_fb_q90=("block_err_fb_q90", "mean"),
                  block_err_sys_naive=("block_err_sys_naive", "mean"), block_err_sys_persist=("block_err_sys_persist", "mean"),
                  block_err_sys_q90=("block_err_sys_q90", "mean"),
                  block_err_fallback=("block_err_fallback", "mean"),
                  block_err_system=("block_err_system", "mean"),
                  cost=("cost", "mean")))
    s.to_csv(TAB / "m3_cost_summary.csv", index=False)
    # cost per rho for every method: cost = rho*acc*risk + (1-acc); cost_opt rows keep their optimized cost
    out = []
    for rho in (1.0, 2.0, 5.0, 10.0, 20.0, 50.0):
        t = s.copy()
        t["rho"] = rho
        t["cost_rho"] = np.where(t["method"].str.startswith("cost_opt"), t["cost"],
                                 rho * t["acc"] * t["risk"].fillna(0) + (1 - t["acc"]))
        out.append(t)
    pd.concat(out, ignore_index=True).to_csv(TAB / "m3_cost_by_rho.csv", index=False)
    log(f"[cost] summary rows={len(s)} -> m3_cost_summary.csv; cost_by_rho -> m3_cost_by_rho.csv")


# ============================================================================
# Stage: ablation (H=1: block length, m, score variant, grouping)
# ============================================================================
def stage_ablation(args):
    from sklearn.metrics import roc_auc_score
    datasets = args.datasets.split(",") if args.datasets else list(CFG["datasets"])
    backbones = args.backbones.split(",") if args.backbones else CFG["backbones"]
    H = 1; grp = CFG["grouping"][H]
    variants = [
        ("main", dict(bh=12, m=30, score="q_width", grouping=grp)),
        ("block24", dict(bh=24, m=30, score="q_width", grouping=grp)),
        ("m10", dict(bh=12, m=10, score="q_width", grouping=grp)),
        ("score_vol", dict(bh=12, m=30, score="vol", grouping=grp)),
        ("hh_only", dict(bh=12, m=30, score="q_width", grouping="household")),
        ("nofb", dict(bh=12, m=30, score="q_width", grouping=grp, fallback=False)),
    ]
    rows, auroc_rows = [], []
    for ds in datasets:
        df = load_ds(ds)
        hhs = list(df.columns)
        if args.max_hh:
            hhs = hhs[:args.max_hh]
        for b in backbones:
            for hh in hhs:
                y = df[hh].to_numpy(dtype=np.float64)
                prep = prep_hh(y, df.index, H)
                sc = run_scores(ds, hh, H, b, prep, device="cpu")
                vol = {sp: prep[sp]["Xkw"][:, -24:].std(axis=1) / prep[sp]["denom"] for sp in ("train", "cal", "test")}
                for tau in CFG["taus"]:
                    for level, (sv, ev) in (("window", (sc["test"]["s"], sc["test"]["e"])),
                                            ("block", (rc3.make_blocks(prep["test"]["ts_org"], sc["test"]["s"], sc["test"]["e"], 12)["s_B"].to_numpy(),
                                                       rc3.make_blocks(prep["test"]["ts_org"], sc["test"]["s"], sc["test"]["e"], 12)["e_B"].to_numpy()))):
                        yv = (ev > tau).astype(int)
                        if 0 < yv.sum() < len(yv):
                            auroc_rows.append(dict(dataset=ds, backbone=b, household=hh, tau=tau, level=level,
                                                   score="q_width", auroc=float(roc_auc_score(yv, sv))))
                        sv2 = vol["test"] if level == "window" else rc3.make_blocks(prep["test"]["ts_org"], vol["test"], sc["test"]["e"], 12)["s_B"].to_numpy()
                        if 0 < yv.sum() < len(yv):
                            auroc_rows.append(dict(dataset=ds, backbone=b, household=hh, tau=tau, level=level,
                                                   score="vol", auroc=float(roc_auc_score(yv, sv2))))
                for vname, v in variants:
                    bh = v["bh"]
                    s_src = sc if v["score"] == "q_width" else {sp: dict(s=vol[sp], e=sc[sp]["e"]) for sp in ("train", "cal", "test")}
                    btr = rc3.make_blocks(prep["train"]["ts_org"], s_src["train"]["s"], None, bh)
                    bcal = rc3.make_blocks(prep["cal"]["ts_org"], s_src["cal"]["s"], s_src["cal"]["e"], bh)
                    bte = rc3.make_blocks(prep["test"]["ts_org"], s_src["test"]["s"], s_src["test"]["e"], bh)
                    gtr = household_groups(btr, hh, H, v["grouping"])
                    gcal = household_groups(bcal, hh, H, v["grouping"])
                    gte = household_groups(bte, hh, H, v["grouping"])
                    g_eval = household_groups(bte, hh, H, grp)
                    pm = household_parent_map(hh, H, v["grouping"])
                    Lam = {}
                    for g in pm:
                        sub = btr["s_B"].to_numpy()[gtr == g]
                        Lam[g] = rc3.lambda_grid(sub, m=v["m"]) if len(sub) >= 10 else rc3.lambda_grid(btr["s_B"].to_numpy(), m=v["m"])
                    bcal["group"] = gcal; bte["group"] = gte
                    for tau in (0.20, 0.40):
                        for alpha in CFG["alphas"]:
                            final, _ = ltt_select_parents(bcal, Lam, pm, alpha, 0.10, tau,
                                                          n_min=CFG["n_min"], n_min_total=CFG["n_min_total"],
                                                          fallback=v.get("fallback", True))
                            acc = rc3.lambda_vector(bte["group"].to_numpy(), final) >= bte["s_B"].to_numpy()
                            ev = rc3.eval_decision(acc, bte["e_B"].to_numpy(), g_eval, tau)
                            rows.append(dict(dataset=ds, horizon=H, backbone=b, household=hh, variant=vname,
                                             tau=tau, alpha=alpha, delta=0.10,
                                             acc_rate=ev["acc_rate"], risk=ev["risk"],
                                             worst_group_risk=ev["worst_group_risk"], abstain=int(ev["n_acc"] == 0),
                                             exceed=int(ev["risk"] is not None and ev["risk"] > alpha),
                                             exceed_worst=int(ev["worst_group_risk"] is not None and ev["worst_group_risk"] > alpha)))
            log(f"[ablation] {ds} backbone={b} done")
            pd.DataFrame(rows).to_csv(TAB / "m3_ablation_runs.csv", index=False)
    d = pd.DataFrame(rows)
    d.to_csv(TAB / "m3_ablation_runs.csv", index=False)
    agg = (d.groupby(["dataset", "horizon", "variant", "tau", "alpha", "delta"], as_index=False)
             .agg(n_hh=("risk", "count"), acc_mean=("acc_rate", "mean"),
                  risk_mean=("risk", "mean"), risk_worst_hh=("risk", "max"),
                  worst_group_max=("worst_group_risk", "max"),
                  exceed_rate=("exceed", "mean"), exceed_worst_rate=("exceed_worst", "mean"),
                  abstain_rate=("abstain", "mean")))
    agg.to_csv(TAB / "m3_ablation.csv", index=False)
    ad = pd.DataFrame(auroc_rows)
    ad.to_csv(TAB / "m3_ablation_auroc_runs.csv", index=False)
    (ad.groupby(["dataset", "tau", "level", "score"], as_index=False)
       .agg(auroc_mean=("auroc", "mean"), auroc_median=("auroc", "median"))
       .to_csv(TAB / "m3_ablation_auroc.csv", index=False))
    log(f"[ablation] rows={len(d)} -> m3_ablation.csv")


# ============================================================================
# Stage: figures
# ============================================================================
def stage_figures(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.size"] = 9
    main_df = pd.read_csv(TAB / "m3_main_results.csv")
    # ---- Fig 1: main bars (risk vs acceptance per method) for H=1 & H=24, tau=40%, alpha=0.10 ----
    methods = ["rc3", "emp_household_risk", "global_ltt_pooled", "emp_pooled_risk", "cap_online", "always_accept", "oracle"]
    labels = ["RC3", "Emp-hh", "Global-LTT", "Emp-pool", "CAP-online", "Always", "Oracle"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for i, ds in enumerate(["london", "uci321"]):
        for j, H in enumerate([1, 24]):
            ax = axes[i, j]
            tau_main = 0.40 if ds == "london" else 0.10
            sub = main_df[(main_df.dataset == ds) & (main_df.horizon == H) & (main_df.tau == tau_main)]
            xs, accs, risks, exc = [], [], [], []
            for m in methods:
                if m in ("always_accept", "oracle"):
                    s = sub[sub.method == m]
                    a = s.acc_mean.mean(); r = s.risk_mean.mean(); e = np.nan
                else:
                    s = sub[(sub.method == m) & (sub.alpha == 0.10) & (sub.delta == 0.10)]
                    if len(s) == 0:
                        continue
                    a = s.acc_mean.mean(); r = s.risk_mean.mean(); e = s.exceed_rate.mean()
                xs.append(m); accs.append(a); risks.append(r); exc.append(e)
            x = np.arange(len(xs))
            ax.bar(x - 0.2, accs, 0.4, label="accept rate", color="#4c78a8")
            ax.bar(x + 0.2, risks, 0.4, label="test risk", color="#e45756")
            ax.axhline(0.10, color="k", ls="--", lw=1, label="alpha=0.10")
            ax.set_xticks(x); ax.set_xticklabels([labels[methods.index(v)] for v in xs], rotation=30, ha="right")
            ax.set_ylim(0, 1.05); ax.set_title(f"{ds} H={H} tau={int(tau_main*100)}% alpha=0.10")
            ax.legend(fontsize=7, loc="upper right")
    plt.tight_layout(); plt.savefig(FIG / "fig_m3_main_bars.png", dpi=150); plt.close()
    # ---- Fig 2: risk-coverage scatter (alpha sweep) ----
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    cols = {"rc3": "#4c78a8", "emp_household_risk": "#f58518", "global_ltt_pooled": "#54a24b",
            "emp_pooled_risk": "#b279a2", "cap_online": "#e45756"}
    for i, ds in enumerate(["london", "uci321"]):
        for j, H in enumerate([1, 24]):
            ax = axes[i, j]
            tau_main = 0.40 if ds == "london" else 0.10
            sub = main_df[(main_df.dataset == ds) & (main_df.horizon == H) & (main_df.tau == tau_main)]
            for m, c in cols.items():
                s = sub[(sub.method == m) & (sub.delta == 0.10)].sort_values("alpha")
                if len(s) == 0:
                    continue
                ax.plot(s.acc_mean, s.risk_mean, "o-", color=c, label=m, ms=4)
            al = sub[sub.method == "always_accept"]
            ax.plot([al.acc_mean.mean()], [al.risk_mean.mean()], "ks", ms=8, label="always-accept")
            orc = sub[sub.method == "oracle"]
            ax.plot([orc.acc_mean.mean()], [orc.risk_mean.mean()], "k^", ms=8, label="oracle")
            ax.axhline(0.10, color="k", ls=":", lw=1)
            ax.set_xlabel("accept rate (mean over hh)"); ax.set_ylabel("test risk (mean over hh)")
            ax.set_title(f"{ds} H={H} tau={int(tau_main*100)}%"); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(FIG / "fig_m3_risk_coverage.png", dpi=150); plt.close()
    # ---- Fig 3: per-household risk distribution (H=1, tau=40%, alpha=0.10) ----
    rl = pd.read_csv(TAB / "m3_runs_long.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, ds in enumerate(["london", "uci321"]):
        ax = axes[i]
        tau_main = 0.40 if ds == "london" else 0.10
        sub = rl[(rl.dataset == ds) & (rl.horizon == 1) & (rl.tau == tau_main) & (rl.alpha == 0.10) & (rl.delta == 0.10)]
        data, names = [], []
        for m, lab in [("rc3", "RC3"), ("emp_household_risk", "Emp-hh"), ("global_ltt_pooled", "Global-LTT"),
                       ("cap_online", "CAP"), ("always_accept", "Always")]:
            s = sub[sub.method == m]["risk"].dropna()
            if len(s):
                data.append(s.to_numpy()); names.append(lab)
        if data:
            ax.boxplot(data, tick_labels=names, showfliers=True)
            ax.axhline(0.10, color="k", ls="--", lw=1)
            ax.set_title(f"{ds} H=1 tau={int(tau_main*100)}% alpha=0.10: per-household test risk")
            ax.set_ylabel("risk")
    plt.tight_layout(); plt.savefig(FIG / "fig_m3_household_risk.png", dpi=150); plt.close()
    # ---- Fig 4: decision cost vs rho ----
    if (TAB / "m3_cost_summary.csv").exists():
        cs = pd.read_csv(TAB / "m3_cost_summary.csv")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for i, ds in enumerate(["uci235", "london"]):
            ax = axes[i]
            sub = cs[(cs.dataset == ds) & (cs.tau == 0.40)]
            rhos = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
            def cost_of(mask, rho):
                s = sub[mask]
                if len(s) == 0:
                    return np.nan
                if "cost" in s and s["cost"].notna().any():
                    return s["cost"].mean()
                return (rho * s.acc * s.risk.fillna(0) + (1 - s.acc)).mean()
            for lab, mask, c in [("always-accept", sub.method == "always_accept", "k"),
                                 ("RC3 a=0.10", sub.method == "rc3_grouped_a0.10", "#4c78a8"),
                                 ("RC3 a=0.15", sub.method == "rc3_grouped_a0.15", "#72b7b2"),
                                 ("RC3 a=0.20", sub.method == "rc3_grouped_a0.20", "#54a24b"),
                                 ("Emp a=0.10", sub.method == "emp_global_a0.10", "#f58518"),
                                 ("oracle-opt(test)", None, "#e45756")]:
                ys = []
                for rho in rhos:
                    if mask is None:
                        ys.append(cost_of(sub.method == f"cost_opt_test_rho{rho:g}", rho))
                    else:
                        ys.append(cost_of(mask, rho))
                ax.plot(rhos, ys, "o-", color=c, label=lab)
            ax.set_xscale("log"); ax.set_xlabel("cost ratio c_FA / c_AB"); ax.set_ylabel("mean cost per block")
            ax.set_title(f"{ds} H=1 tau=40%"); ax.legend(fontsize=7)
        plt.tight_layout(); plt.savefig(FIG / "fig_m3_cost.png", dpi=150); plt.close()
    # ---- Fig 5: horizon comparison (H=1 vs H=24, RC3 alpha sweep) ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, ds in enumerate(["london", "uci321"]):
        ax = axes[i]
        for H, c in [(1, "#4c78a8"), (24, "#e45756")]:
            tau_main = 0.40 if ds == "london" else 0.10
            s = main_df[(main_df.dataset == ds) & (main_df.horizon == H) & (main_df.tau == tau_main)
                        & (main_df.method == "rc3") & (main_df.delta == 0.10)].sort_values("alpha")
            ax.plot(s.alpha, s.acc_mean, "o-", color=c, label=f"H={H} accept")
            ax.plot(s.alpha, s.risk_mean, "s--", color=c, alpha=0.6, label=f"H={H} risk")
            ax.plot(s.alpha, s.abstain_rate, "^:", color=c, alpha=0.4, label=f"H={H} abstain")
        ax.set_xlabel("alpha"); ax.set_title(f"{ds} tau={int(tau_main*100)}%: horizon comparison"); ax.legend(fontsize=6)
    plt.tight_layout(); plt.savefig(FIG / "fig_m3_horizon.png", dpi=150); plt.close()
    log("[figures] saved fig_m3_*.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["train", "eval", "ablation", "cost", "figures", "all"])
    ap.add_argument("--datasets", default=None, help="e.g. london,uci321 (default: all)")
    ap.add_argument("--horizons", default=None, help="e.g. 1,24")
    ap.add_argument("--backbones", default=None)
    ap.add_argument("--max-hh", type=int, default=None, help="limit households (smoke)")
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    gov = m1.govern()
    log(f"govern={gov} stage={args.stage} cuda={torch.cuda.is_available()}")
    if args.stage in ("train", "all"):
        stage_train(args)
    if args.stage in ("eval", "all"):
        stage_eval(args)
    if args.stage in ("ablation", "all"):
        stage_ablation(args)
    if args.stage in ("cost", "all"):
        stage_cost(args)
    if args.stage in ("figures", "all"):
        stage_figures(args)
    log(f"stage {args.stage} done in {time.time() - t0:.1f}s")
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
