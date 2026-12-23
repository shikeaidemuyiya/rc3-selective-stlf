"""M2: RC3 (grouped LTT + block-level decision + fallback) on UCI235 vs Global-LTT, coverage-matched
empirical thresholds, empirical risk thresholds, and CAP-style online adaptive threshold.

Inputs : runs/m1/point/*/preds.npz, runs/m1/oof/*_oof.npz (frozen M1 models; no retraining)
Outputs: runs/m2/calib/H{h}/{backbone}__seed{s}/calibration.json
         results/tables/m2_*.csv ; results/figures/fig_m2_*.png

Frozen design (AJSE_2027/15_M1_..._v1.md §4): 60/20/20 split, score err_pred (GBDT on OOF residuals),
block = 12h (H=1) / 24h (H=24), s_B = max s_t, e_B = mean e_t, Lambda = within-group train s_B quantiles
q05..q95 (m=30), n_min=30, n_min_total=100, delta=0.10 primary (0.05 sensitivity), Holm primary
(fixed-sequence sensitivity), alpha in {0.05,0.10,0.15,0.20}, tau in {10,20,30,40}%.

Usage: python m2.py [--horizons 1,24] [--backbones dlinear,tcn,lstm] [--seeds 42,43,44,45,46] [--tag m2]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import m1  # noqa: E402
import rc3  # noqa: E402

ROOT = D.ROOT
TAB = D.TAB
FIG = D.FIG
M1_ROOT = ROOT / "runs" / "m1"

CFG = dict(
    alphas=[0.05, 0.10, 0.15, 0.20],
    taus=[0.10, 0.20, 0.30, 0.40],
    deltas=[0.10, 0.05],
    m=30, lo=0.05, hi=0.95,
    n_min=30, n_min_total=100,
    grouping={1: "halfday_daytype", 24: "daytype"},
    block_hours={1: 12, 24: 24},
    cap_gamma=0.05,
    sweep_taus=[0.30, 0.40],
    sweep_rates=np.round(np.arange(0.05, 0.951, 0.05), 2),
)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def atomic_write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def block_of_window(ts_org, block_ids, block_hours):
    keys = rc3.block_index(ts_org, block_hours)
    return np.searchsorted(block_ids, keys)


def compute_errpred_scores(H, backbones, data):
    """Refit the frozen err_pred GBDT (same features/target/params as M1) -> train/cal/test window scores."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    eps = m1.M1CFG["eps_floor_kw"]
    F = {k: m1.window_features(data[k]["Xkw"], data[k]["ts_org"], H, eps) for k in ("train", "cal", "test")}
    out = {}
    for b in backbones:
        oof = np.load(M1_ROOT / "oof" / f"uci235__{b}__H{H}__oof.npz")
        e_oof = oof["e_oof"].astype(float)
        assert len(e_oof) == len(F["train"]), "OOF windows must align with train windows"
        gbr = HistGradientBoostingRegressor(loss="squared_error", max_iter=300, learning_rate=0.05,
                                            max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0,
                                            random_state=42)
        gbr.fit(F["train"], np.log(e_oof + 1e-3))
        out[b] = dict(train=gbr.predict(F["train"]), cal=gbr.predict(F["cal"]), test=gbr.predict(F["test"]))
    return out


def build_lambdas(btr_by_group, groupings):
    """Lambda grids per grouping from TRAIN blocks only: dict grouping -> {group: Lambda}, includes 'ALL'."""
    out = {}
    for grp in groupings:
        lam_all = rc3.lambda_grid(btr_by_group["s_B"].to_numpy(), m=CFG["m"], lo=CFG["lo"], hi=CFG["hi"])
        lam = {"ALL": lam_all}
        if grp != "global":
            g = rc3.group_labels(btr_by_group, grp)
            for name in rc3.group_names(grp):
                vals = btr_by_group["s_B"].to_numpy()[g == name]
                # empty/degenerate group (e.g. halfday on daily blocks) -> reuse the global grid
                lam[name] = rc3.lambda_grid(vals, m=CFG["m"], lo=CFG["lo"], hi=CFG["hi"]) if len(vals) >= 10 else lam_all
        out[grp] = lam
    return out


def eval_method(name, grouping, procedure, final, bcal, bte, cal_win, te_win, tau, alpha, g_te_eval):
    """Evaluate a decision rule (final lambdas) on cal and test blocks (+ descriptive window metrics).

    Decision uses the calibration grouping labels (bcal/bte['group']); worst-group/per-group test risk is
    always reported under the PRIMARY grouping labels g_te_eval so that global methods are comparable.
    """
    s_cal = bcal["s_B"].to_numpy(); e_cal = bcal["e_B"].to_numpy(); g_cal = bcal["group"].to_numpy()
    s_te = bte["s_B"].to_numpy(); e_te = bte["e_B"].to_numpy(); g_te = bte["group"].to_numpy()
    acc_cal = rc3.lambda_vector(g_cal, final) >= s_cal
    acc_te = rc3.lambda_vector(g_te, final) >= s_te
    ev_cal = rc3.eval_decision(acc_cal, e_cal, g_cal, tau)
    ev_te = rc3.eval_decision(acc_te, e_te, g_te_eval, tau)
    wm = rc3.window_metrics(acc_te, te_win["block_of_window"], te_win["e"], tau)
    row = dict(method=name, grouping=grouping, procedure=procedure,
               n_cal=ev_cal["n"], n_test=ev_te["n"], n_acc_test=ev_te["n_acc"],
               acc_rate_cal=ev_cal["acc_rate"], risk_cal=ev_cal["risk"],
               acc_rate_test=ev_te["acc_rate"], risk_test=ev_te["risk"],
               worst_group_risk_test=ev_te["worst_group_risk"], worst_group=ev_te["worst_group"],
               n_win_test=wm["n_win"], n_win_acc=wm["n_win_acc"],
               acc_rate_win=wm["acc_rate_win"], risk_win=wm["risk_win"],
               abstain=int(ev_te["n_acc"] == 0),
               exceed_overall=int(ev_te["risk"] is not None and ev_te["risk"] > alpha),
               exceed_worst=int(ev_te["worst_group_risk"] is not None and ev_te["worst_group_risk"] > alpha),
               lambda_hat={g: final[g]["lambda_hat"] for g in final},
               source={g: final[g]["source"] for g in final},
               per_group_test=ev_te["per_group"])
    return row, acc_te


def run_unit(H, backbone, seed, data, scores_b, e_cal, e_te):
    """Run all methods for one (H, backbone, seed) unit; returns rows + calibration record."""
    bh = CFG["block_hours"][H]
    grp_main = CFG["grouping"][H]
    ts = {k: data[k]["ts_org"] for k in ("train", "cal", "test")}
    s_tr, s_cal, s_te = scores_b["train"], scores_b["cal"], scores_b["test"]

    btr = rc3.make_blocks(ts["train"], s_tr, None, bh)
    bcal = rc3.make_blocks(ts["cal"], s_cal, e_cal, bh)
    bte = rc3.make_blocks(ts["test"], s_te, e_te, bh)
    g_te_prim = rc3.group_labels(bte, grp_main)   # primary grouping labels for worst-group evaluation
    lambdas = build_lambdas(btr, list(rc3.GROUPINGS))
    cal_win = dict(block_of_window=block_of_window(ts["cal"], bcal["block_id"].to_numpy(), bh), e=e_cal)
    te_win = dict(block_of_window=block_of_window(ts["test"], bte["block_id"].to_numpy(), bh), e=e_te)

    rows = []
    record = dict(horizon=H, backbone=backbone, seed=seed, block_hours=bh, grouping_main=grp_main,
                  n_blocks=dict(train=int(len(btr)), cal=int(len(bcal)), test=int(len(bte))),
                  lambdas={g: {k: [float(x) for x in v] for k, v in lam.items()} for g, lam in lambdas.items()},
                  results={})

    for grp in (grp_main, "global"):
        bcal["group"] = rc3.group_labels(bcal, grp)
        bte["group"] = rc3.group_labels(bte, grp)
        for tau in CFG["taus"]:
            for alpha in CFG["alphas"]:
                key = f"{grp}|tau{tau}|alpha{alpha}"

                # ---- RC3 (Holm, delta 0.10 and 0.05) ----
                for delta in CFG["deltas"]:
                    final, details = rc3.ltt_select(bcal, lambdas[grp], grp, alpha, delta, tau,
                                                    n_min=CFG["n_min"], n_min_total=CFG["n_min_total"],
                                                    procedure="holm")
                    row, acc_te = eval_method("rc3" if grp == grp_main else "global_ltt", grp, "holm",
                                              final, bcal, bte, cal_win, te_win, tau, alpha, g_te_prim)
                    row.update(horizon=H, backbone=backbone, seed=seed, tau=tau, alpha=alpha, delta=delta)
                    rows.append(row)
                    record["results"][f"{key}|delta{delta}|holm"] = dict(
                        method="rc3" if grp == grp_main else "global_ltt", delta=delta, procedure="holm",
                        final=final, lambda_hat=row["lambda_hat"], source=row["source"],
                        cal_acc=row["acc_rate_cal"], cal_risk=row["risk_cal"],
                        test_acc=row["acc_rate_test"], test_risk=row["risk_test"],
                        worst_group_risk=row["worst_group_risk_test"], n_acc=row["n_acc_test"],
                        safe_idx={g: details[g]["safe_idx"] for g in details},
                        n_cal_groups={g: details[g]["n_cal"] for g in details})
                    if delta == 0.10:
                        acc_cal_vec = rc3.lambda_vector(bcal["group"].to_numpy(), final) >= bcal["s_B"].to_numpy()
                        rc3_cal_acc_by_group = {g: float(acc_cal_vec[bcal["group"].to_numpy() == g].mean())
                                                for g in rc3.group_names(grp)}
                        rc3_cal_acc_by_group["ALL"] = row["acc_rate_cal"]

                # ---- fixed-sequence sensitivity (delta=0.10) ----
                final_fx, details_fx = rc3.ltt_select(bcal, lambdas[grp], grp, alpha, 0.10, tau,
                                                      n_min=CFG["n_min"], n_min_total=CFG["n_min_total"],
                                                      procedure="fixed")
                row, _ = eval_method("rc3_fixed" if grp == grp_main else "global_ltt_fixed", grp, "fixed",
                                     final_fx, bcal, bte, cal_win, te_win, tau, alpha, g_te_prim)
                row.update(horizon=H, backbone=backbone, seed=seed, tau=tau, alpha=alpha, delta=0.10)
                rows.append(row)
                record["results"][f"{key}|delta0.1|fixed"] = dict(
                    method="rc3_fixed" if grp == grp_main else "global_ltt_fixed", delta=0.10, procedure="fixed",
                    lambda_hat=row["lambda_hat"], source=row["source"], cal_acc=row["acc_rate_cal"],
                    cal_risk=row["risk_cal"], test_acc=row["acc_rate_test"], test_risk=row["risk_test"],
                    worst_group_risk=row["worst_group_risk_test"], n_acc=row["n_acc_test"])

                # ---- empirical baselines: coverage-matched to RC3 cal acceptance ----
                final_cov = rc3.empirical_coverage_select(bcal, grp, rc3_cal_acc_by_group,
                                                          n_min_total=CFG["n_min_total"])
                nm = "emp_group_match" if grp == grp_main else "emp_global_match"
                row, _ = eval_method(nm, grp, "empirical", final_cov, bcal, bte, cal_win, te_win, tau, alpha, g_te_prim)
                row.update(horizon=H, backbone=backbone, seed=seed, tau=tau, alpha=alpha, delta=0.10)
                rows.append(row)
                record["results"][f"{key}|emp_match"] = dict(
                    method=nm, lambda_hat=row["lambda_hat"], source=row["source"],
                    cal_acc=row["acc_rate_cal"], cal_risk=row["risk_cal"],
                    test_acc=row["acc_rate_test"], test_risk=row["risk_test"],
                    worst_group_risk=row["worst_group_risk_test"], n_acc=row["n_acc_test"])

                # ---- empirical risk thresholds (no guarantee) ----
                final_er = rc3.empirical_risk_select(bcal, lambdas[grp], grp, alpha, tau,
                                                     n_min=CFG["n_min"], n_min_total=CFG["n_min_total"])
                nm = "emp_group_risk" if grp == grp_main else "emp_global_risk"
                row, _ = eval_method(nm, grp, "empirical", final_er, bcal, bte, cal_win, te_win, tau, alpha, g_te_prim)
                row.update(horizon=H, backbone=backbone, seed=seed, tau=tau, alpha=alpha, delta=0.10)
                rows.append(row)
                record["results"][f"{key}|emp_risk"] = dict(
                    method=nm, lambda_hat=row["lambda_hat"], source=row["source"],
                    cal_acc=row["acc_rate_cal"], cal_risk=row["risk_cal"],
                    test_acc=row["acc_rate_test"], test_risk=row["risk_test"],
                    worst_group_risk=row["worst_group_risk_test"], n_acc=row["n_acc_test"])

                # ---- CAP-style online adaptive threshold (global, ACI update on selected blocks) ----
                if grp != "global":
                    continue
                lam0 = final_er.get("ALL", {}).get("lambda_hat")
                if lam0 is None:
                    lam0 = float(np.median(bcal.loc[bcal["group"] == "ALL", "s_B"].to_numpy()))
                acc_cap = rc3.cap_online_decide(bte["s_B"].to_numpy(), bte["e_B"].to_numpy(), lam0,
                                                alpha, tau, gamma=CFG["cap_gamma"])
                ev_cap = rc3.eval_decision(acc_cap, bte["e_B"].to_numpy(), g_te_prim, tau)
                wm_cap = rc3.window_metrics(acc_cap, te_win["block_of_window"], te_win["e"], tau)
                rows.append(dict(horizon=H, backbone=backbone, seed=seed, tau=tau, alpha=alpha, delta=0.10,
                                 method="cap_online", grouping="global", procedure="aci",
                                 n_cal=len(bcal), n_test=ev_cap["n"], n_acc_test=ev_cap["n_acc"],
                                 acc_rate_cal=None, risk_cal=None,
                                 acc_rate_test=ev_cap["acc_rate"], risk_test=ev_cap["risk"],
                                 worst_group_risk_test=ev_cap["worst_group_risk"], worst_group=ev_cap["worst_group"],
                                 n_win_test=wm_cap["n_win"], n_win_acc=wm_cap["n_win_acc"],
                                 acc_rate_win=wm_cap["acc_rate_win"], risk_win=wm_cap["risk_win"],
                                 abstain=int(ev_cap["n_acc"] == 0),
                                 exceed_overall=int(ev_cap["risk"] is not None and ev_cap["risk"] > alpha),
                                 exceed_worst=int(ev_cap["worst_group_risk"] is not None and ev_cap["worst_group_risk"] > alpha),
                                 lambda_hat={"ALL": float(lam0)}, source={"ALL": "aci_init"},
                                 per_group_test=ev_cap["per_group"]))
                record["results"][f"{key}|cap"] = dict(method="cap_online", lambda0=float(lam0),
                                                       test_acc=ev_cap["acc_rate"], test_risk=ev_cap["risk"],
                                                       worst_group_risk=ev_cap["worst_group_risk"])

    # ---- grouping ablation (Holm, delta=0.10) ----
    abl_groupings = ["halfday", "daytype", "halfday_daytype"] if H == 1 else ["daytype"]
    for grp in abl_groupings:
        if grp == grp_main:
            continue  # already covered by rc3 rows
        bcal["group"] = rc3.group_labels(bcal, grp)
        bte["group"] = rc3.group_labels(bte, grp)
        for tau in CFG["taus"]:
            for alpha in CFG["alphas"]:
                final, _ = rc3.ltt_select(bcal, lambdas[grp], grp, alpha, 0.10, tau,
                                          n_min=CFG["n_min"], n_min_total=CFG["n_min_total"], procedure="holm")
                row, _ = eval_method(f"rc3_grp_{grp}", grp, "holm", final, bcal, bte, cal_win, te_win, tau, alpha, g_te_prim)
                row.update(horizon=H, backbone=backbone, seed=seed, tau=tau, alpha=alpha, delta=0.10)
                rows.append(row)
    return rows, record


def risk_coverage_sweep(H, backbone, seed, data, scores_b, e_cal, e_te):
    """Test risk-coverage sweep for empirical thresholds (global & Mondrian) + RC3 operating points."""
    bh = CFG["block_hours"][H]
    grp = CFG["grouping"][H]
    ts = {k: data[k]["ts_org"] for k in ("train", "cal", "test")}
    s_tr, s_cal, s_te = scores_b["train"], scores_b["cal"], scores_b["test"]
    btr = rc3.make_blocks(ts["train"], s_tr, None, bh)
    bcal = rc3.make_blocks(ts["cal"], s_cal, e_cal, bh)
    bte = rc3.make_blocks(ts["test"], s_te, e_te, bh)
    bcal["group"] = rc3.group_labels(bcal, grp)
    bte["group"] = rc3.group_labels(bte, grp)
    lambdas = build_lambdas(btr, [grp, "global"])
    rows = []
    for tau in CFG["sweep_taus"]:
        # empirical global sweep
        for r in CFG["sweep_rates"]:
            lam = rc3.empirical_coverage_threshold(bcal["s_B"].to_numpy(), r)
            acc = bte["s_B"].to_numpy() <= lam
            ev = rc3.eval_decision(acc, bte["e_B"].to_numpy(), bte["group"].to_numpy(), tau)
            rows.append(dict(horizon=H, backbone=backbone, seed=seed, tau=tau, curve="emp_global", rate=float(r),
                             acc_rate=ev["acc_rate"], risk=ev["risk"], worst_group_risk=ev["worst_group_risk"]))
        # empirical grouped (Mondrian) sweep: per-group cal quantile at rate r; fallback for small groups
        for r in CFG["sweep_rates"]:
            targets = {g: float(r) for g in rc3.group_names(grp)}
            targets["ALL"] = float(r)
            final = rc3.empirical_coverage_select(bcal, grp, targets, n_min_total=CFG["n_min_total"])
            acc = rc3.lambda_vector(bte["group"].to_numpy(), final) >= bte["s_B"].to_numpy()
            ev = rc3.eval_decision(acc, bte["e_B"].to_numpy(), bte["group"].to_numpy(), tau)
            rows.append(dict(horizon=H, backbone=backbone, seed=seed, tau=tau, curve="emp_group", rate=float(r),
                             acc_rate=ev["acc_rate"], risk=ev["risk"], worst_group_risk=ev["worst_group_risk"]))
        # RC3 / global LTT operating points (holm, delta=0.10)
        for alpha in CFG["alphas"]:
            for method, g2 in (("rc3", grp), ("global_ltt", "global")):
                bcal2 = bcal.copy()
                bcal2["group"] = rc3.group_labels(bcal2, g2)
                gte2 = rc3.group_labels(bte, g2)
                final, _ = rc3.ltt_select(bcal2, lambdas[g2], g2, alpha, 0.10, tau,
                                          n_min=CFG["n_min"], n_min_total=CFG["n_min_total"], procedure="holm")
                acc = rc3.lambda_vector(gte2, final) >= bte["s_B"].to_numpy()
                ev = rc3.eval_decision(acc, bte["e_B"].to_numpy(), bte["group"].to_numpy(), tau)
                rows.append(dict(horizon=H, backbone=backbone, seed=seed, tau=tau, curve=method, rate=float(alpha),
                                 acc_rate=ev["acc_rate"], risk=ev["risk"], worst_group_risk=ev["worst_group_risk"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="1,24")
    ap.add_argument("--backbones", default="dlinear,tcn,lstm")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--tag", default="m2")
    args = ap.parse_args()
    horizons = [int(x) for x in args.horizons.split(",")]
    backbones = args.backbones.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]

    t0 = time.time()
    all_rows, sweep_rows, calib_records = [], [], []
    for H in horizons:
        data = m1.prepare(H)
        scores = compute_errpred_scores(H, backbones, data)
        log(f"[m2] H={H}: err_pred scores recomputed for {backbones}")
        for b in backbones:
            for seed in seeds:
                p = np.load(M1_ROOT / "point" / f"uci235__{b}__H{H}__seed{seed}" / "preds.npz")
                e_cal = np.abs(p["cal"].astype(np.float64) - data["cal"]["Ykw"]).mean(axis=1) / data["cal"]["denom"]
                e_te = np.abs(p["test"].astype(np.float64) - data["test"]["Ykw"]).mean(axis=1) / data["test"]["denom"]
                rows, rec = run_unit(H, b, seed, data, scores[b], e_cal, e_te)
                all_rows.extend(rows)
                calib_records.append(rec)
                cdir = ROOT / "runs" / args.tag / "calib" / f"H{H}" / f"{b}__seed{seed}"
                cdir.mkdir(parents=True, exist_ok=True)
                atomic_write_json(cdir / "calibration.json", rec)
                sweep_rows.extend(risk_coverage_sweep(H, b, seed, data, scores[b], e_cal, e_te))
            log(f"[m2] H={H} backbone={b}: done ({len(seeds)} seeds)")

    df = pd.DataFrame(all_rows)
    # group-level (primary grouping) test metrics for all methods
    gl_rows = []
    for _, r in df.iterrows():
        pg = r.get("per_group_test")
        if not isinstance(pg, dict):
            continue
        for g, v in pg.items():
            gl_rows.append(dict(horizon=r["horizon"], backbone=r["backbone"], seed=r["seed"], tau=r["tau"],
                                alpha=r["alpha"], delta=r["delta"], method=r["method"], group=g,
                                n=v["n"], n_acc=v["n_acc"], acc_rate=v["acc_rate"], risk=v["risk"]))
    pd.DataFrame(gl_rows).to_csv(TAB / "m2_group_level.csv", index=False)
    # drop dict columns before csv; keep json only in calibration records
    df_csv = df.drop(columns=["lambda_hat", "source", "per_group_test"], errors="ignore")
    df_csv.to_csv(TAB / "m2_runs_long.csv", index=False)

    metrics = ["acc_rate_cal", "risk_cal", "acc_rate_test", "risk_test", "worst_group_risk_test",
               "acc_rate_win", "risk_win", "n_acc_test", "abstain", "exceed_overall", "exceed_worst"]
    agg = (df.groupby(["horizon", "tau", "alpha", "delta", "method", "grouping", "procedure"], as_index=False)
             .agg(n_runs=("acc_rate_test", "count"),
                  **{f"{m}_mean": (m, "mean") for m in metrics},
                  **{f"{m}_std": (m, "std") for m in ["acc_rate_test", "risk_test", "worst_group_risk_test", "acc_rate_cal"]}))
    agg.to_csv(TAB / "m2_main_results.csv", index=False)

    # core matched table (delta=0.10, primary methods)
    core_methods = ["rc3", "emp_group_match", "emp_global_match", "global_ltt", "emp_group_risk",
                    "emp_global_risk", "cap_online", "rc3_fixed"]
    core = agg[(agg["delta"] == 0.10) & (agg["method"].isin(core_methods))].copy()
    core.to_csv(TAB / "m2_core_matched.csv", index=False)

    # grouping ablation
    abl_methods = ["rc3", "rc3_grp_halfday", "rc3_grp_daytype", "rc3_grp_halfday_daytype", "global_ltt"]
    abl = agg[(agg["delta"] == 0.10) & (agg["method"].isin(abl_methods))].copy()
    abl.to_csv(TAB / "m2_grouping_ablation.csv", index=False)

    # nominal alpha vs empirical risk
    nv = agg[(agg["delta"] == 0.10) & (agg["method"].isin(core_methods)) &
             (agg["tau"].isin(CFG["sweep_taus"]))].copy()
    nv.to_csv(TAB / "m2_nominal_vs_empirical.csv", index=False)

    sw = pd.DataFrame(sweep_rows)
    sw_agg = (sw.groupby(["horizon", "tau", "curve", "rate"], as_index=False)
                .agg(acc_rate=("acc_rate", "mean"), risk=("risk", "mean"),
                     worst_group_risk=("worst_group_risk", "mean"),
                     risk_sd=("risk", "std"), acc_sd=("acc_rate", "std"), n_runs=("risk", "count")))
    sw_agg.to_csv(TAB / "m2_risk_coverage.csv", index=False)

    # ---- core coverage-matched comparison (08 §11): empirical curves interpolated at RC3's test acceptance ----
    cm_rows = []
    rc3r = df[(df["method"] == "rc3") & (df["delta"] == 0.10) & (df["tau"].isin(CFG["sweep_taus"]))]
    for _, r in rc3r.iterrows():
        if r["n_acc_test"] == 0 or r["acc_rate_test"] is None or np.isnan(r["acc_rate_test"]):
            continue
        for curve in ("emp_global", "emp_group"):
            c = sw[(sw["horizon"] == r["horizon"]) & (sw["backbone"] == r["backbone"]) &
                   (sw["seed"] == r["seed"]) & (np.isclose(sw["tau"], r["tau"])) & (sw["curve"] == curve)]
            c = c.sort_values("acc_rate")
            x = c["acc_rate"].to_numpy(dtype=float)
            if len(x) < 2 or r["acc_rate_test"] < x.min() or r["acc_rate_test"] > x.max():
                continue
            y_risk = float(np.interp(r["acc_rate_test"], x, c["risk"].to_numpy(dtype=float)))
            y_worst = float(np.interp(r["acc_rate_test"], x, c["worst_group_risk"].to_numpy(dtype=float)))
            cm_rows.append(dict(horizon=r["horizon"], backbone=r["backbone"], seed=r["seed"], tau=r["tau"],
                                alpha=r["alpha"], curve=curve, acc=float(r["acc_rate_test"]),
                                risk_rc3=float(r["risk_test"]), risk_emp=y_risk,
                                worst_rc3=float(r["worst_group_risk_test"]), worst_emp=y_worst))
    cm = pd.DataFrame(cm_rows)
    cm.to_csv(TAB / "m2_core_coverage_matched_runs.csv", index=False)
    if len(cm):
        cm_agg = (cm.groupby(["horizon", "tau", "alpha", "curve"], as_index=False)
                    .agg(n_runs=("acc", "count"), acc=("acc", "mean"),
                         risk_rc3=("risk_rc3", "mean"), risk_emp=("risk_emp", "mean"),
                         worst_rc3=("worst_rc3", "mean"), worst_emp=("worst_emp", "mean"),
                         risk_rc3_sd=("risk_rc3", "std"), risk_emp_sd=("risk_emp", "std"),
                         worst_rc3_sd=("worst_rc3", "std"), worst_emp_sd=("worst_emp", "std")))
        cm_agg["worst_gap"] = cm_agg["worst_emp"] - cm_agg["worst_rc3"]
        cm_agg["risk_gap"] = cm_agg["risk_emp"] - cm_agg["risk_rc3"]
        cm_agg.to_csv(TAB / "m2_core_coverage_matched.csv", index=False)

    # RC3 calibration detail table
    cal_rows = []
    for rec in calib_records:
        H, b, seed = rec["horizon"], rec["backbone"], rec["seed"]
        for key, r in rec["results"].items():
            parts = key.split("|")
            grp = parts[0]
            tau = float(parts[1].replace("tau", ""))
            alpha = float(parts[2].replace("alpha", ""))
            dparts = [p for p in parts if p.startswith("delta")]
            delta = float(dparts[0].replace("delta", "")) if dparts else 0.10
            cal_rows.append(dict(horizon=H, backbone=b, seed=seed, grouping=grp, tau=tau, alpha=alpha,
                                 delta=delta, variant=parts[-1], method=r.get("method"),
                                 test_acc=r.get("test_acc"), test_risk=r.get("test_risk"),
                                 worst_group_risk=r.get("worst_group_risk"), n_acc=r.get("n_acc"),
                                 lambda_hat=json.dumps(r.get("lambda_hat")), source=json.dumps(r.get("source"))))
    pd.DataFrame(cal_rows).to_csv(TAB / "m2_calibration_detail.csv", index=False)

    make_figures(df, sw_agg, agg)
    log(f"[m2] done in {time.time() - t0:.1f}s; rows={len(df)}; tables -> {TAB}")


def make_figures(df, sw_agg, agg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"emp_global": "#8172B3", "emp_group": "#DD8452", "rc3": "#C44E52", "global_ltt": "#4C72B0"}
    # ---- Fig 1: risk-coverage curves (test, tau=0.40, alpha=0.10) ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, H in zip(axes, [1, 24]):
        tau = 0.40
        sub = sw_agg[(sw_agg["horizon"] == H) & (np.isclose(sw_agg["tau"], tau))]
        for curve in ("emp_global", "emp_group"):
            s = sub[sub["curve"] == curve].sort_values("acc_rate")
            ax.plot(s["acc_rate"], s["risk"], "-o", ms=3, lw=1.6, color=colors[curve], label=curve)
        # RC3 / global LTT operating points at alpha=0.10/0.15/0.20 (mean over 15 runs)
        for method, mk in (("rc3", "s"), ("global_ltt", "^")):
            s = sub[sub["curve"] == method].sort_values("rate")
            s = s[s["risk"].notna()]
            if len(s):
                ax.plot(s["acc_rate"], s["risk"], "-" + mk, ms=8, lw=1.2, color=colors[method],
                        markeredgecolor="k", label=f"{method} (alpha=0.10/0.15/0.20)")
                for _, r in s.iterrows():
                    ax.annotate(f"a={r['rate']:.2f}", (r["acc_rate"], r["risk"]),
                                textcoords="offset points", xytext=(3, 5), fontsize=7, color=colors[method])
        ax.axhline(0.10, color="k", ls="--", lw=1, label="alpha=0.10")
        ax.set_xlabel("test block acceptance rate")
        ax.set_ylabel("test block selective risk")
        ax.set_title(f"H={H}, tau=40% (test, mean over 3 backbones x 5 seeds)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
        ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("M2 risk-coverage: empirical thresholds vs RC3 / Global-LTT (UCI235)")
    fig.tight_layout(); fig.savefig(FIG / "fig_m2_risk_coverage.png", dpi=150); plt.close(fig)

    # ---- Fig 2: core comparison at tau=0.40: overall & worst-group test risk vs nominal alpha ----
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.4))
    show = [("rc3", "RC3 (grouped LTT)"), ("global_ltt", "Global-LTT"),
            ("emp_group_risk", "Empirical grouped"), ("emp_global_risk", "Empirical global"),
            ("cap_online", "CAP-style online")]
    for j, H in enumerate([1, 24]):
        sub = agg[(agg["horizon"] == H) & (np.isclose(agg["tau"], 0.40)) & (agg["delta"] == 0.10)]
        alphas = CFG["alphas"]
        x = np.arange(len(alphas)); w = 0.16
        for i, (metric, ylab) in enumerate([("risk_test_mean", "overall test risk"),
                                            ("worst_group_risk_test_mean", "worst-group test risk")]):
            ax = axes[i, j]
            for k, (mname, lab) in enumerate(show):
                vals = []
                for a in alphas:
                    r = sub[(sub["method"] == mname) & (np.isclose(sub["alpha"], a))]
                    v = float(r[metric].iloc[0]) if len(r) else np.nan
                    vals.append(0.0 if np.isnan(v) else v)
                ax.bar(x + (k - 2) * w, vals, width=w, label=lab)
            ax.plot(x, alphas, "k--", lw=1.2, label="target alpha")
            ax.set_xticks(x); ax.set_xticklabels([f"{a:.2f}" for a in alphas])
            ax.set_xlabel("nominal alpha"); ax.set_ylabel(ylab)
            ax.set_title(f"H={H}, tau=40%")
            ax.set_ylim(0, 0.56); ax.grid(axis="y", alpha=0.3)
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    fig.suptitle("M2 core comparison: test selective risk vs nominal alpha (UCI235, mean over 15 runs; "
                 "zero-height bar = abstain/NaN)")
    fig.tight_layout(); fig.savefig(FIG / "fig_m2_core_matched.png", dpi=150); plt.close(fig)

    # ---- Fig 3: nominal alpha vs empirical test risk (calibration check), tau=0.40 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    styles = [("rc3", "risk_test_mean", "#C44E52", "o", "RC3 overall"),
              ("rc3", "worst_group_risk_test_mean", "#C44E52", "s", "RC3 worst group"),
              ("emp_group_risk", "risk_test_mean", "#DD8452", "o", "Emp. grouped overall"),
              ("emp_group_risk", "worst_group_risk_test_mean", "#DD8452", "s", "Emp. grouped worst"),
              ("emp_global_risk", "worst_group_risk_test_mean", "#8172B3", "s", "Emp. global worst"),
              ("cap_online", "worst_group_risk_test_mean", "#55A868", "s", "CAP-online worst")]
    for ax, H in zip(axes, [1, 24]):
        sub = agg[(agg["horizon"] == H) & (np.isclose(agg["tau"], 0.40)) & (agg["delta"] == 0.10)]
        for m, col, c, mk, lab in styles:
            xs, ys = [], []
            for a in CFG["alphas"]:
                r = sub[(sub["method"] == m) & (np.isclose(sub["alpha"], a))]
                if len(r) and not np.isnan(float(r[col].iloc[0])):
                    xs.append(a); ys.append(float(r[col].iloc[0]))
            if xs:
                ax.plot(xs, ys, "-" + mk, color=c, ms=6, lw=1.4, label=lab)
        ax.plot([0, 0.22], [0, 0.22], "k:", lw=1.2, label="ideal (risk = alpha)")
        ax.set_xlabel("nominal alpha"); ax.set_ylabel("empirical test risk")
        ax.set_title(f"H={H}, tau=40%"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
        ax.set_xlim(0, 0.22); ax.set_ylim(0, 0.6)
    fig.suptitle("M2 nominal alpha vs empirical test risk (UCI235, mean over 15 runs)")
    fig.tight_layout(); fig.savefig(FIG / "fig_m2_nominal_vs_empirical.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
