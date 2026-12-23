"""M5 optional robustness add-ons (post-M4, no edits to frozen M3/M4 outputs).

Stages (--stage):
  seeds    re-train + re-evaluate the multi-household grid for extra seeds (default 43,44)
           -> runs/m3/{ds}/{hh}/{backbone}__H{H}__seed{seed}/ ; tables in results/tables/m5_s{seed}/
  stride24 H=24 re-evaluated with forecasts issued every 12 h (overlapping 24 h forecasts,
           one decision block per issued forecast -> ~2x calibration/test blocks per household)
           -> results/tables/m5_s24_seed{seed}/ ; uses saved checkpoints of the given seeds
  summary  aggregate seeds (42 frozen + extra) and stride-12 H=24 -> m5_*.csv + fig_m5_*.png

Notes:
  * seed 42 numbers come from the frozen results/tables/m3_main_results.csv (untouched).
  * stride-12 uses block length 12 h for the decision unit (one block per issued forecast);
    train blocks are 12 h buckets of hourly origins (as in the standard setting, scaled to 12 h).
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
import m3  # noqa: E402
import rc3  # noqa: E402
from models import build_model  # noqa: E402

ROOT = D.ROOT
TAB = D.TAB
FIG = D.FIG


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Stage: extra seeds (train + eval, outputs redirected to m5_s{seed}/)
# ---------------------------------------------------------------------------
def stage_seeds(args):
    seeds = [int(s) for s in args.seeds.split(",")]
    for seed in seeds:
        out = TAB / f"m5_s{seed}"
        out.mkdir(parents=True, exist_ok=True)
        m3.CFG["seed"] = seed
        m3.TAB = out
        log(f"[seeds] seed={seed} -> {out}")
        if args.do_train:
            m3.stage_train(args)
        if args.do_eval:
            m3.stage_eval(args)
        log(f"[seeds] seed={seed} done")


# ---------------------------------------------------------------------------
# Stage: H=24 with forecasts issued every 12 h
# ---------------------------------------------------------------------------
def prep_hh_stride(y, ts, H, stride_cal=12):
    """Same as m3.prep_hh but cal/test windows are cut every `stride_cal` hours."""
    n = len(y)
    bounds = D.split_bounds(n, m3.CFG["cal_ratio"], m3.CFG["test_ratio"])
    tr_a, tr_b = bounds["train"]
    mu = float(np.nanmean(y[tr_a:tr_b]))
    sd = float(np.nanstd(y[tr_a:tr_b]))
    if not np.isfinite(sd) or sd <= 0:
        sd = 1.0
    out = dict(bounds=bounds, mu=mu, sd=sd, H=H, horizon=H)
    for split in ("train", "cal", "test"):
        a, b = bounds[split]
        stride = 1 if split == "train" else stride_cal
        Xkw, Ykw, org = D.build_windows(y, m3.CFG["L"], H, a, b, stride)
        Xkw = Xkw.astype(np.float64); Ykw = Ykw.astype(np.float64); org = org.astype(np.int64)
        denom = np.maximum(Xkw[:, -24:].mean(axis=1), m3.CFG["eps_floor"])
        out[split] = dict(X=((Xkw - mu) / sd).astype(np.float32), Y=((Ykw - mu) / sd).astype(np.float32),
                          Xkw=Xkw, Ykw=Ykw, org=org, ts_org=ts[org], denom=denom)
    return out


def run_scores_stride(ds, hh, H, backbone, prep, device=None):
    """Load the saved checkpoint and predict the cal/test windows of `prep`; train s from cache."""
    run_dir = m3.M3_ROOT / ds / hh / f"{backbone}__H{H}__seed{m3.CFG['seed']}"
    if device is None:
        device = torch.device("cuda") if (torch.cuda.is_available() and backbone != "dlinear") else torch.device("cpu")
    ckpt = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
    model = build_model(backbone, m3.CFG["L"], 3 * H).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    out = {}
    with torch.no_grad():
        for split in ("cal", "test"):
            X = prep[split]["X"]
            outs = []
            for i in range(0, len(X), 2048):
                xb = torch.from_numpy(X[i:i + 2048]).to(device)
                outs.append(model(xb).cpu().numpy())
            o = np.vstack(outs).astype(np.float64).reshape(len(X), 3, H) * prep["sd"] + prep["mu"]
            s = (o[:, 2] - o[:, 0]).mean(axis=1) / prep[split]["denom"]
            e = np.abs(o[:, 1] - prep[split]["Ykw"]).mean(axis=1) / prep[split]["denom"]
            out[split] = dict(s=s, e=e)
    cache = run_dir / "s_train.npy"
    s_tr = np.load(cache)
    out["train"] = dict(s=s_tr, e=None)
    return out


def stage_stride24(args):
    seeds = [int(s) for s in args.seeds.split(",")]
    for seed in seeds:
        out = TAB / f"m5_s24_seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        m3.CFG["seed"] = seed
        m3.CFG["block_hours"] = {1: 12, 24: 12}
        m3.TAB = out
        m3.prep_hh = lambda y, ts, H: prep_hh_stride(y, ts, H, 12)
        m3.run_scores = run_scores_stride
        args.horizons = "24"
        log(f"[stride24] seed={seed} -> {out}")
        m3.stage_eval(args)
        log(f"[stride24] seed={seed} done")


def stage_cal40(args):
    """Longer calibration window: train 55% / cal 40% / test 5% (models trained on the same 55%)."""
    seeds = [int(s) for s in args.seeds.split(",")]
    for seed in seeds:
        out = TAB / f"m5_cal40_seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        m3.CFG["seed"] = seed
        m3.CFG["cal_ratio"], m3.CFG["test_ratio"] = 0.40, 0.05
        m3.CFG["block_hours"] = {1: 12, 24: 24}
        m3.TAB = out
        m3.prep_hh = lambda y, ts, H: prep_hh_stride(y, ts, H, H)
        m3.run_scores = run_scores_stride
        args.horizons = None
        log(f"[cal40] seed={seed} -> {out}")
        m3.stage_eval(args)
        m3.CFG["cal_ratio"], m3.CFG["test_ratio"] = 0.25, 0.20
        log(f"[cal40] seed={seed} done")


# ---------------------------------------------------------------------------
# Stage: summary tables + figure
# ---------------------------------------------------------------------------
SETTINGS = [
    ("london", 1, 0.40, 0.10), ("london", 1, 0.40, 0.20),
    ("london", 24, 0.40, 0.10), ("london", 24, 0.40, 0.20),
    ("uci321", 1, 0.10, 0.10), ("uci321", 1, 0.10, 0.20),
    ("uci321", 24, 0.10, 0.10), ("uci321", 24, 0.10, 0.20),
]
METHODS = ["rc3", "emp_household_risk", "emp_pooled_risk", "global_ltt_pooled", "cap_online", "always_accept"]


def _load_seed_tables(seeds):
    dfs = {}
    for s in seeds:
        f = (TAB / "m3_main_results.csv") if s == 42 else (TAB / f"m5_s{s}" / "m3_main_results.csv")
        if f.exists():
            dfs[s] = pd.read_csv(f)
        else:
            log(f"[summary] missing {f}")
    return dfs


def stage_summary(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seeds = [int(s) for s in args.seeds.split(",")]
    dfs = _load_seed_tables(seeds)
    rows = []
    for s, df in dfs.items():
        for ds, H, tau, alpha in SETTINGS:
            for meth in METHODS:
                q = df[(df.dataset == ds) & (df.horizon == H) & (df.tau == tau) & (df.method == meth)
                       & (df.delta == 0.10)]
                if meth == "always_accept":
                    q = q[q.alpha.isna()]
                else:
                    q = q[np.isclose(q.alpha, alpha)]
                if len(q) == 0:
                    continue
                r = q[["acc_mean", "risk_mean", "exceed_rate", "exceed_worst_rate", "abstain_rate"]].mean()
                rows.append(dict(seed=s, dataset=ds, horizon=H, tau=tau, alpha=alpha, method=meth,
                                 acc=float(r.acc_mean), risk=float(r.risk_mean),
                                 exceed=float(r.exceed_rate), exceed_worst=float(r.exceed_worst_rate),
                                 abstain=float(r.abstain_rate)))
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(TAB / "m5_multiseed_per_seed.csv", index=False)
    agg = (per_seed.groupby(["dataset", "horizon", "tau", "alpha", "method"], as_index=False)
           .agg(n_seeds=("seed", "nunique"), acc_mean=("acc", "mean"), acc_sd=("acc", "std"),
                risk_mean=("risk", "mean"), risk_sd=("risk", "std"),
                exceed_mean=("exceed", "mean"), exceed_sd=("exceed", "std"),
                exceed_worst_mean=("exceed_worst", "mean"), abstain_mean=("abstain", "mean")))
    agg.to_csv(TAB / "m5_multiseed_summary.csv", index=False)
    print("\n=== multi-seed summary (mean over seeds) ===")
    show = agg[agg.method.isin(["rc3", "emp_household_risk", "emp_pooled_risk", "global_ltt_pooled",
                                "cap_online", "always_accept"])]
    print(show.round(3).to_string(index=False))

    # ---- figure: acceptance & exceedance across seeds (3 settings) ----
    panels = [("london", 1, 0.40, 0.10, "London H=1 tau=40% alpha=0.10"),
              ("uci321", 24, 0.10, 0.10, "UCI321 H=24 tau=10% alpha=0.10"),
              ("london", 24, 0.40, 0.20, "London H=24 tau=40% alpha=0.20")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (ds, H, tau, alpha, title) in zip(axes, panels):
        sub = per_seed[(per_seed.dataset == ds) & (per_seed.horizon == H) & (per_seed.tau == tau)
                       & np.isclose(per_seed.alpha, alpha)]
        methods = ["rc3", "emp_household_risk", "emp_pooled_risk", "global_ltt_pooled", "cap_online"]
        for i, meth in enumerate(methods):
            q = sub[sub.method == meth]
            if len(q) == 0:
                continue
            ax.bar(i - 0.18, q.exceed.mean(), 0.36, color="#e45756", alpha=0.85,
                   label="exceedance" if i == 0 else None)
            ax.bar(i + 0.18, q.acc.mean(), 0.36, color="#4c78a8", alpha=0.85,
                   label="acceptance" if i == 0 else None)
            ax.plot([i - 0.18] * len(q), q.exceed, "k.", ms=5)
            ax.plot([i + 0.18] * len(q), q.acc, "k.", ms=5)
        ax.axhline(0.10, color="k", ls="--", lw=0.8)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(["RC3", "Emp-hh", "Emp-pool", "Global-LTT", "CAP"], fontsize=8)
        ax.set_ylim(0, 1); ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
    plt.tight_layout()
    plt.savefig(FIG / "fig_m5_multiseed.png", dpi=150)
    plt.close()

    # ---- stride-12 H=24 summary ----
    srows = []
    for s in seeds:
        f24 = TAB / f"m5_s24_seed{s}" / "m3_main_results.csv"
        fstd = (TAB / "m3_main_results.csv") if s == 42 else (TAB / f"m5_s{s}" / "m3_main_results.csv")
        if not (f24.exists() and fstd.exists()):
            continue
        d24 = pd.read_csv(f24); dstd = pd.read_csv(fstd)
        for ds in ("london", "uci321"):
            for tau in (0.10, 0.40):
                for alpha in (0.05, 0.10, 0.15, 0.20):
                    for meth in ("rc3", "emp_household_risk", "emp_pooled_risk", "global_ltt_pooled",
                                 "cap_online", "always_accept"):
                        for tag, d in (("std24", dstd), ("stride12", d24)):
                            q = d[(d.dataset == ds) & (d.horizon == 24) & (d.tau == tau) & (d.method == meth)
                                  & (d.delta == 0.10)]
                            q = q[q.alpha.isna()] if meth == "always_accept" else q[np.isclose(q.alpha, alpha)]
                            if len(q) == 0:
                                continue
                            r = q[["acc_mean", "risk_mean", "exceed_rate", "exceed_worst_rate", "abstain_rate"]].mean()
                            srows.append(dict(seed=s, setting=tag, dataset=ds, tau=tau, alpha=alpha, method=meth,
                                              acc=float(r.acc_mean), risk=float(r.risk_mean),
                                              exceed=float(r.exceed_rate), exceed_worst=float(r.exceed_worst_rate),
                                              abstain=float(r.abstain_rate)))
    sd = pd.DataFrame(srows)
    if len(sd):
        sd.to_csv(TAB / "m5_h24_stride12_per_seed.csv", index=False)
        sa = (sd.groupby(["dataset", "tau", "alpha", "method", "setting"], as_index=False)
              .agg(n_seeds=("seed", "nunique"), acc_mean=("acc", "mean"), risk_mean=("risk", "mean"),
                   exceed_mean=("exceed", "mean"), abstain_mean=("abstain", "mean")))
        sa.to_csv(TAB / "m5_h24_stride12_summary.csv", index=False)
        print("\n=== H=24 standard vs stride-12 (mean over seeds) ===")
        print(sa[sa.method.isin(["rc3", "emp_pooled_risk", "cap_online"])].round(3).to_string(index=False))
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, (ds, tau) in zip(axes, [("london", 0.40), ("uci321", 0.10)]):
            for tag, c, m in (("std24", "#4c78a8", "o-"), ("stride12", "#e45756", "s-")):
                q = sa[(sa.dataset == ds) & (sa.tau == tau) & (sa.method == "rc3") & (sa.setting == tag)
                       & (sa.alpha <= 0.20)].sort_values("alpha")
                ax.plot(q.alpha, q.exceed_mean, m, color=c, label=f"{tag} exceedance")
                ax.plot(q.alpha, q.acc_mean, m + "", color=c, alpha=0.5, label=f"{tag} acceptance")
            ax.axhline(0.10, color="k", ls="--", lw=0.8)
            ax.set_title(f"{ds} H=24 tau={int(tau * 100)}%: RC3", fontsize=9)
            ax.set_xlabel("alpha"); ax.legend(fontsize=7)
        plt.tight_layout(); plt.savefig(FIG / "fig_m5_h24_stride12.png", dpi=150); plt.close()
    # ---- cal40 summary (train 55 / cal 40 / test 5) vs standard (25 / 20) ----
    crows = []
    for s in seeds:
        fc = TAB / f"m5_cal40_seed{s}" / "m3_main_results.csv"
        fstd = (TAB / "m3_main_results.csv") if s == 42 else (TAB / f"m5_s{s}" / "m3_main_results.csv")
        if not (fc.exists() and fstd.exists()):
            continue
        dc = pd.read_csv(fc); dstd = pd.read_csv(fstd)
        for ds in ("london", "uci321"):
            for H in (1, 24):
                for tau in (0.10, 0.40):
                    for alpha in (0.05, 0.10, 0.15, 0.20):
                        for meth in ("rc3", "emp_household_risk", "emp_pooled_risk", "global_ltt_pooled",
                                     "cap_online", "always_accept"):
                            for tag, d in (("std", dstd), ("cal40", dc)):
                                q = d[(d.dataset == ds) & (d.horizon == H) & (d.tau == tau) & (d.method == meth)
                                      & (d.delta == 0.10)]
                                q = q[q.alpha.isna()] if meth == "always_accept" else q[np.isclose(q.alpha, alpha)]
                                if len(q) == 0:
                                    continue
                                r = q[["acc_mean", "risk_mean", "exceed_rate", "exceed_worst_rate", "abstain_rate"]].mean()
                                crows.append(dict(seed=s, setting=tag, dataset=ds, horizon=H, tau=tau, alpha=alpha,
                                                  method=meth, acc=float(r.acc_mean), risk=float(r.risk_mean),
                                                  exceed=float(r.exceed_rate),
                                                  exceed_worst=float(r.exceed_worst_rate),
                                                  abstain=float(r.abstain_rate)))
    cd = pd.DataFrame(crows)
    if len(cd):
        cd.to_csv(TAB / "m5_cal40_per_seed.csv", index=False)
        ca = (cd.groupby(["dataset", "horizon", "tau", "alpha", "method", "setting"], as_index=False)
              .agg(n_seeds=("seed", "nunique"), acc_mean=("acc", "mean"), risk_mean=("risk", "mean"),
                   exceed_mean=("exceed", "mean"), abstain_mean=("abstain", "mean")))
        ca.to_csv(TAB / "m5_cal40_summary.csv", index=False)
        print("\n=== cal40 vs standard (mean over seeds) ===")
        print(ca[ca.method.isin(["rc3", "emp_pooled_risk", "cap_online"])].round(3).to_string(index=False))
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, (ds, H, tau) in zip(axes, [("london", 24, 0.40), ("uci321", 24, 0.10)]):
            for tag, c, m in (("std", "#4c78a8", "o-"), ("cal40", "#54a24b", "s-")):
                q = ca[(ca.dataset == ds) & (ca.horizon == H) & (ca.tau == tau) & (ca.method == "rc3")
                       & (ca.setting == tag)].sort_values("alpha")
                ax.plot(q.alpha, q.exceed_mean, m, color=c, label=f"{tag} exceedance")
                ax.plot(q.alpha, q.acc_mean, m + "", color=c, alpha=0.5, label=f"{tag} acceptance")
                ax.plot(q.alpha, q.abstain_mean, ":", color=c, alpha=0.7, label=f"{tag} abstain")
            ax.axhline(0.10, color="k", ls="--", lw=0.8)
            ax.set_title(f"{ds} H={H} tau={int(tau * 100)}%: RC3", fontsize=9)
            ax.set_xlabel("alpha"); ax.legend(fontsize=7)
        plt.tight_layout(); plt.savefig(FIG / "fig_m5_cal40.png", dpi=150); plt.close()
    log("[summary] done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="summary", choices=["seeds", "stride24", "cal40", "summary"])
    ap.add_argument("--seeds", default="43,44")
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--horizons", default=None)
    ap.add_argument("--backbones", default=None)
    ap.add_argument("--max-hh", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=m3.CFG["epochs"])
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--do-train", action="store_true", default=True)
    ap.add_argument("--do-eval", action="store_true", default=True)
    args = ap.parse_args()
    t0 = time.time()
    gov = m1.govern()
    log(f"govern={gov} stage={args.stage} cuda={torch.cuda.is_available()}")
    if args.stage == "seeds":
        stage_seeds(args)
    elif args.stage == "stride24":
        stage_stride24(args)
    elif args.stage == "cal40":
        stage_cal40(args)
    elif args.stage == "summary":
        stage_summary(args)
    log(f"stage {args.stage} done in {time.time() - t0:.1f}s")
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
