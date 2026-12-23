"""CQR-style width-quantile gate baseline (eval-only, seed 42; reuses frozen M3 predictions).

Definition (review item: "CQR-as-gate"):
  * cqr_gate          : per household, accept test blocks with s_B <= (1-alpha)-quantile of that
                        household's calibration block widths (i.e. accept the narrowest 1-alpha
                        fraction of calibration blocks). No grouping, no risk calibration, no LTT.
  * cqr_gate_grouped  : same rule per household x regime group (Mondrian), with the household
                        threshold as fallback for small groups (n < n_min_total).
Both use the same q_width score and block aggregation as RC3, so the only difference is the
calibration target: interval width quantile instead of accepted-set risk (LTT).

Outputs: results/tables/m5_cqgate_results.csv (+ per-household rows in m5_cqgate_rows.csv)
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m1  # noqa: E402
import m3  # noqa: E402
import rc3  # noqa: E402

TAB = m3.TAB


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(datasets, horizons, backbones, max_hh=None):
    rows = []
    for ds in datasets:
        df = m3.load_ds(ds)
        hhs = list(df.columns)
        if max_hh:
            hhs = hhs[:max_hh]
        for H in horizons:
            bh = m3.CFG["block_hours"][H]
            grp = m3.CFG["grouping"][H]
            for b in backbones:
                preps, scs = {}, {}
                for hh in hhs:
                    y = df[hh].to_numpy(dtype=np.float64)
                    prep = m3.prep_hh(y, df.index, H)
                    preps[hh] = prep
                    scs[hh] = m3.run_scores(ds, hh, H, b, prep, device="cpu")
                for hh in hhs:
                    prep, sc = preps[hh], scs[hh]
                    bcal = rc3.make_blocks(prep["cal"]["ts_org"], sc["cal"]["s"], sc["cal"]["e"], bh)
                    bte = rc3.make_blocks(prep["test"]["ts_org"], sc["test"]["s"], sc["test"]["e"], bh)
                    gcal = m3.household_groups(bcal, hh, H, grp)
                    gte = m3.household_groups(bte, hh, H, grp)
                    bcal_g = bcal.assign(group=gcal)
                    bte_g = bte.assign(group=gte)
                    g_eval = m3.household_groups(bte, hh, H, grp)
                    for tau in m3.CFG["taus"]:
                        for alpha in m3.CFG["alphas"]:
                            # (1) household-level width-quantile gate
                            lam = float(np.quantile(bcal["s_B"].to_numpy(), 1.0 - alpha))
                            acc = bte["s_B"].to_numpy() <= lam
                            ev = rc3.eval_decision(acc, bte["e_B"].to_numpy(), g_eval, tau)
                            rows.append(dict(dataset=ds, household=hh, horizon=H, backbone=b, method="cqr_gate",
                                             grouping="household", tau=tau, alpha=alpha, delta=0.10,
                                             n_test=ev["n"], n_acc=ev["n_acc"], acc_rate=ev["acc_rate"],
                                             risk=ev["risk"], worst_group_risk=ev["worst_group_risk"],
                                             worst_group=ev["worst_group"],
                                             abstain=int(ev["n_acc"] == 0),
                                             exceed=int(ev["risk"] is not None and ev["risk"] > alpha),
                                             exceed_worst=int(ev["worst_group_risk"] is not None and ev["worst_group_risk"] > alpha)))
                            # (2) Mondrian width-quantile gate (household x regime, parent fallback)
                            lam_all = lam
                            lam_g = {}
                            for g in sorted(set(gcal.tolist())):
                                s_g = bcal_g.loc[bcal_g["group"] == g, "s_B"].to_numpy()
                                if g == f"{hh}|ALL" or len(s_g) >= m3.CFG["n_min_total"]:
                                    lam_g[g] = float(np.quantile(s_g, 1.0 - alpha)) if len(s_g) else lam_all
                                else:
                                    lam_g[g] = lam_all
                            lam_vec = np.array([lam_g.get(g, lam_all) for g in gte], dtype=float)
                            acc2 = bte_g["s_B"].to_numpy() <= lam_vec
                            ev2 = rc3.eval_decision(acc2, bte_g["e_B"].to_numpy(), g_eval, tau)
                            rows.append(dict(dataset=ds, household=hh, horizon=H, backbone=b, method="cqr_gate_grouped",
                                             grouping=grp, tau=tau, alpha=alpha, delta=0.10,
                                             n_test=ev2["n"], n_acc=ev2["n_acc"], acc_rate=ev2["acc_rate"],
                                             risk=ev2["risk"], worst_group_risk=ev2["worst_group_risk"],
                                             worst_group=ev2["worst_group"],
                                             abstain=int(ev2["n_acc"] == 0),
                                             exceed=int(ev2["risk"] is not None and ev2["risk"] > alpha),
                                             exceed_worst=int(ev2["worst_group_risk"] is not None and ev2["worst_group_risk"] > alpha)))
                log(f"[cqgate] {ds} H={H} backbone={b}: done ({len(hhs)} hh)")
    per_hh = pd.DataFrame(rows)
    per_hh.to_csv(TAB / "m5_cqgate_rows.csv", index=False)
    agg = (per_hh.groupby(["dataset", "horizon", "tau", "alpha", "method"], as_index=False)
           .agg(acc_mean=("acc_rate", "mean"), risk_mean=("risk", "mean"),
                exceed_rate=("exceed", "mean"), exceed_worst_rate=("exceed_worst", "mean"),
                abstain_rate=("abstain", "mean")))
    agg.to_csv(TAB / "m5_cqgate_results.csv", index=False)
    pd.set_option("display.width", 220)
    print(agg.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="london,uci321")
    ap.add_argument("--horizons", default="1,24")
    ap.add_argument("--backbones", default="dlinear,tcn,lstm")
    ap.add_argument("--max-hh", type=int, default=None)
    args = ap.parse_args()
    t0 = time.time()
    gov = m1.govern()
    log(f"govern={gov}")
    run(args.datasets.split(","), [int(x) for x in args.horizons.split(",")], args.backbones.split(","), args.max_hh)
    log(f"cqgate done in {time.time() - t0:.1f}s")
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
