"""M1: UCI235 x 3 backbones x 5 seeds; four difficulty scores; gate AUROC/AUPR.

Frozen split for M1/M2 (UCI235, time-ordered): train 60% / cal 20% / test 20%.
(cal=20% per M0-3 feasibility recommendation: 12h blocks + cal 20% + n_min_total=100.)

Stages (--stage):
  point     point forecasters: 3 backbones x 5 seeds x H in {1,24}
  quantile  quantile-head variants (q10/q50/q90, pinball loss), same grid
  oof       5-fold contiguous time-block OOF residuals (seed 42) for the error predictor
  scores    difficulty scores (a) q_width (b) ens_var (c) err_pred (d) disagreement (+ vol ref)
            and gate AUROC/AUPR on cal/test at window & block level; tables + figures
  all       point -> quantile -> oof -> scores

Run dirs : runs/<tag>/{point,quantile,oof}/<run_id>/
Tables   : results/tables/m1_*.csv
Figures  : results/figures/fig_m1_*.png

Run ids:
  point/quantile : uci235__{backbone}__H{horizon}__seed{seed}
  oof            : uci235__{backbone}__H{horizon}__seed{42}__fold{k}

Resume: a run dir with status.json status=completed is skipped; otherwise training resumes from last.pt.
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
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
from models import build_model, count_params  # noqa: E402
from sysutil import govern  # noqa: E402

ROOT = D.ROOT
TAB = D.TAB
FIG = D.FIG
LOG = D.LOG

# ----------------------------------------------------------------------------
# Frozen M1 configuration
# ----------------------------------------------------------------------------
M1CFG = dict(
    dataset="uci235",
    backbones=["dlinear", "tcn", "lstm"],
    seeds=[42, 43, 44, 45, 46],
    horizons=[1, 24],
    L=168,
    train_ratio=0.60, cal_ratio=0.20, test_ratio=0.20,
    batch_size=128, lr=1e-3,
    epochs_point=40, epochs_quantile=40, epochs_oof=40,
    eps_floor_kw=0.05,
    tau_grid=[0.10, 0.20, 0.30, 0.40],
    quantiles=[0.10, 0.50, 0.90],
    oof_folds=5, oof_seed=42,
    block_hours={1: 12, 24: 24},   # decision/guarantee block length per horizon
)

SCORE_NAMES = ["q_width", "ens_var", "err_pred", "disagree", "vol"]

FEATURE_NAMES = [
    "log_denom", "mean24", "mean168", "std24", "std168", "cv24", "cv168",
    "range24_rel", "mad24_rel", "ratio_24_168", "ratio_24_prev24",
    "trend_24_prev24", "trend_last6_24", "last", "diff_lag24_rel", "diff_week_rel",
    "snmae24_rel", "snmae_week_rel", "hour", "dow", "is_weekend", "doy_sin", "doy_cos",
    "target_hour",
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def atomic_write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def m1_root(tag):
    return ROOT / "runs" / tag


# ============================================================================
# Data
# ============================================================================
def prepare(horizon):
    """Load UCI235 hourly, build frozen 60/20/20 split windows (normalized + kW)."""
    h = pd.read_csv(D.PROC / "uci235_hourly.csv", parse_dates=["timestamp"])
    y = h["y"].to_numpy(dtype=np.float64)
    ts = pd.DatetimeIndex(h["timestamp"])
    n = len(y)
    bounds = D.split_bounds(n, M1CFG["cal_ratio"], M1CFG["test_ratio"])
    tr_a, tr_b = bounds["train"]
    mu = float(np.nanmean(y[tr_a:tr_b]))
    sd = float(np.nanstd(y[tr_a:tr_b]))
    out = dict(y=y, ts=ts, bounds=bounds, mu=mu, sd=sd, horizon=horizon, L=M1CFG["L"])
    for split in ("train", "cal", "test"):
        a, b = bounds[split]
        stride = 1 if split == "train" else horizon
        Xkw, Ykw, org = D.build_windows(y, M1CFG["L"], horizon, a, b, stride)
        Xkw = Xkw.astype(np.float64)
        Ykw = Ykw.astype(np.float64)
        org = org.astype(np.int64)
        denom = np.maximum(Xkw[:, -24:].mean(axis=1), M1CFG["eps_floor_kw"])
        out[split] = dict(
            X=((Xkw - mu) / sd).astype(np.float32),
            Y=((Ykw - mu) / sd).astype(np.float32),
            Xkw=Xkw, Ykw=Ykw, org=org, ts_org=ts[org], denom=denom,
        )
    return out


# ============================================================================
# Training / prediction
# ============================================================================
def resolve_device(backbone, arg):
    if arg == "auto":
        # DLinear is faster on CPU (0.14 s/epoch vs 0.34 s on GPU); TCN/LSTM ~25x faster on GPU
        if torch.cuda.is_available() and backbone != "dlinear":
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(arg)


def pinball_loss(out, y, H, qs):
    o = out.view(out.shape[0], len(qs), H)
    tot = 0.0
    for i, q in enumerate(qs):
        e = y - o[:, i, :]
        tot = tot + torch.maximum(q * e, (q - 1.0) * e).mean()
    return tot / len(qs)


def fit_model(run_dir, kind, backbone, H, seed, epochs, Xtr, Ytr, evals, device, mu, sd,
              batch_size=None, lr=None):
    """Train (or resume) one model and save kW predictions for evals into run_dir/preds.npz.

    kind: 'point' -> output [N,H]; 'quantile' -> output [N,3,H] (q10,q50,q90).
    Returns dict name -> kW preds, or None when the run was already completed (skipped).
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    ckpt_path = run_dir / "last.pt"
    preds_path = run_dir / "preds.npz"
    if status_path.exists():
        try:
            st = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            st = {}
        if st.get("status") == "completed" and preds_path.exists():
            print(f"[skip] {run_dir.name} ({kind}) already completed", flush=True)
            return None

    lr = M1CFG["lr"] if lr is None else lr
    batch_size = M1CFG["batch_size"] if batch_size is None else batch_size
    qs = M1CFG["quantiles"]
    out_dim = H if kind == "point" else 3 * H
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = build_model(backbone, M1CFG["L"], out_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_params = count_params(model)

    start_epoch = 0
    history = []
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["opt_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        history = list(ckpt["history"])
        print(f"[resume] {run_dir.name} from epoch {start_epoch} (history len={len(history)})", flush=True)

    ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr))
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g, drop_last=False)
    t_start = time.time()
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            if kind == "point":
                loss = nn.functional.l1_loss(out, yb)
            else:
                loss = pinball_loss(out, yb, H, qs)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(xb)
            n += len(xb)
        rec = dict(epoch=epoch, train_loss=tot / max(n, 1), sec=round(time.time() - t0, 2))
        history.append(rec)
        tmp = Path(str(ckpt_path) + ".tmp")
        torch.save(dict(epoch=epoch, model_state=model.state_dict(), opt_state=opt.state_dict(),
                        history=history), tmp)
        os.replace(tmp, ckpt_path)
        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"  [{run_dir.name}] epoch {epoch}: train_loss={rec['train_loss']:.5f} "
                  f"({rec['sec']}s)", flush=True)

    model.eval()
    preds = {}
    with torch.no_grad():
        for name, Xe in evals.items():
            outs = []
            for i in range(0, len(Xe), 2048):
                xb = torch.from_numpy(Xe[i:i + 2048]).to(device)
                outs.append(model(xb).cpu().numpy())
            o = np.vstack(outs).astype(np.float64)
            if kind == "point":
                preds[name] = (o * sd + mu).astype(np.float32)
            else:
                preds[name] = (o.reshape(len(o), len(qs), H) * sd + mu).astype(np.float32)
    tmp_npz = Path(str(preds_path).replace(".npz", ".tmp.npz"))
    np.savez_compressed(tmp_npz, **preds)
    os.replace(tmp_npz, preds_path)

    elapsed = time.time() - t_start
    status = dict(run_id=run_dir.name, status="completed", kind=kind, backbone=backbone, horizon=H, seed=seed,
                  epochs=epochs, n_params=n_params, device=str(device),
                  final_train_loss=history[-1]["train_loss"],
                  elapsed_sec=round(elapsed, 1),
                  finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    atomic_write_json(status_path, status)
    atomic_write_json(run_dir / "history.json", history)
    return preds


def split_metrics(Ykw, Yhat, denom):
    e = np.abs(Yhat - Ykw).mean(axis=1) / denom
    out = dict(n=int(len(e)), nmae_mean=float(e.mean()), nmae_median=float(np.median(e)),
               mae_abs=float(np.abs(Yhat - Ykw).mean()))
    for tau in M1CFG["tau_grid"]:
        out[f"risk_tau{int(round(tau * 100))}"] = float((e > tau).mean())
    return out


def write_point_metrics(run_dir, preds, data):
    m = dict(run_id=Path(run_dir).name, kind="point", backbone=None, horizon=data["horizon"],
             mu=data["mu"], sd=data["sd"], bounds=data["bounds"],
             n_windows={k: int(len(data[k]["org"])) for k in ("train", "cal", "test")})
    for split in ("cal", "test"):
        s = data[split]
        m[split] = split_metrics(s["Ykw"], preds[split].astype(np.float64), s["denom"])
    st = json.loads((Path(run_dir) / "status.json").read_text(encoding="utf-8"))
    m["backbone"] = st["backbone"]
    m["seed"] = st["seed"]
    atomic_write_json(Path(run_dir) / "metrics.json", m)
    return m


def write_quantile_metrics(run_dir, preds, data):
    m = dict(run_id=Path(run_dir).name, kind="quantile", horizon=data["horizon"],
             mu=data["mu"], sd=data["sd"], bounds=data["bounds"])
    for split in ("cal", "test"):
        s = data[split]
        q = preds[split].astype(np.float64)   # [N,3,H]
        q10, q50, q90 = q[:, 0], q[:, 1], q[:, 2]
        Y = s["Ykw"]
        m[split] = dict(
            n=int(len(Y)),
            picp80=float(((Y >= q10) & (Y <= q90)).mean()),
            width_rel_mean=float(((q90 - q10).mean(axis=1) / s["denom"]).mean()),
            width_kw_mean=float((q90 - q10).mean()),
            pinball=float(np.mean([
                np.maximum(0.1 * (Y - q10), 0.9 * (q10 - Y)).mean(),
                np.maximum(0.5 * (Y - q50), 0.5 * (q50 - Y)).mean(),
                np.maximum(0.9 * (Y - q90), 0.1 * (q90 - Y)).mean(),
            ])),
        )
    st = json.loads((Path(run_dir) / "status.json").read_text(encoding="utf-8"))
    m["backbone"] = st["backbone"]
    m["seed"] = st["seed"]
    atomic_write_json(Path(run_dir) / "metrics.json", m)
    return m


# ============================================================================
# Stages: point / quantile / oof
# ============================================================================
def stage_point(args):
    root = m1_root(args.tag) / "point"
    for H in M1CFG["horizons"]:
        data = prepare(H)
        log(f"[point] H={H}: windows train={len(data['train']['org'])} "
            f"cal={len(data['cal']['org'])} test={len(data['test']['org'])}")
        for backbone in M1CFG["backbones"]:
            device = resolve_device(backbone, args.device)
            if device.type == "cpu":
                torch.set_num_threads(args.threads)
            for seed in M1CFG["seeds"]:
                run_dir = root / f"uci235__{backbone}__H{H}__seed{seed}"
                preds = fit_model(run_dir, "point", backbone, H, seed, args.epochs_point,
                                  data["train"]["X"], data["train"]["Y"],
                                  {"cal": data["cal"]["X"], "test": data["test"]["X"]},
                                  device, data["mu"], data["sd"])
                if preds is not None:
                    m = write_point_metrics(run_dir, preds, data)
                    log(f"[point] {backbone} H={H} seed={seed}: test nMAE={m['test']['nmae_mean']:.4f} "
                        f"risk@10%={m['test']['risk_tau10']:.3f} risk@30%={m['test']['risk_tau30']:.3f} "
                        f"risk@40%={m['test']['risk_tau40']:.3f}")


def stage_quantile(args):
    root = m1_root(args.tag) / "quantile"
    for H in M1CFG["horizons"]:
        data = prepare(H)
        for backbone in M1CFG["backbones"]:
            device = resolve_device(backbone, args.device)
            if device.type == "cpu":
                torch.set_num_threads(args.threads)
            for seed in M1CFG["seeds"]:
                run_dir = root / f"uci235__{backbone}__H{H}__seed{seed}"
                preds = fit_model(run_dir, "quantile", backbone, H, seed, args.epochs_quantile,
                                  data["train"]["X"], data["train"]["Y"],
                                  {"cal": data["cal"]["X"], "test": data["test"]["X"]},
                                  device, data["mu"], data["sd"])
                if preds is not None:
                    m = write_quantile_metrics(run_dir, preds, data)
                    log(f"[quantile] {backbone} H={H} seed={seed}: test PICP80={m['test']['picp80']:.3f} "
                        f"width_rel={m['test']['width_rel_mean']:.4f}")


def stage_oof(args):
    root = m1_root(args.tag) / "oof"
    K = M1CFG["oof_folds"]
    seed = M1CFG["oof_seed"]
    for H in M1CFG["horizons"]:
        data = prepare(H)
        tr = data["train"]
        N = len(tr["org"])
        folds = np.minimum((np.arange(N) * K) // N, K - 1)
        for backbone in M1CFG["backbones"]:
            device = resolve_device(backbone, args.device)
            if device.type == "cpu":
                torch.set_num_threads(args.threads)
            oof = np.zeros((N, H), dtype=np.float32)
            for k in range(K):
                run_dir = root / f"uci235__{backbone}__H{H}__seed{seed}__fold{k}"
                trm = folds != k
                evm = folds == k
                preds = fit_model(run_dir, "point", backbone, H, seed, args.epochs_oof,
                                  tr["X"][trm], tr["Y"][trm], {"fold": tr["X"][evm]},
                                  device, data["mu"], data["sd"])
                if preds is None:
                    preds = dict(np.load(run_dir / "preds.npz"))
                oof[evm] = preds["fold"]
            e, _ = D.window_nmae(tr["Xkw"], tr["Ykw"], oof.astype(np.float64), M1CFG["eps_floor_kw"])
            out_path = root / f"uci235__{backbone}__H{H}__oof.npz"
            tmp = Path(str(out_path).replace(".npz", ".tmp.npz"))
            np.savez_compressed(tmp, origins=tr["org"], e_oof=e.astype(np.float32), pred_oof=oof)
            os.replace(tmp, out_path)
            log(f"[oof] {backbone} H={H}: N={N} e_oof mean={e.mean():.4f} median={np.median(e):.4f} "
                f"risk@10%={(e > 0.10).mean():.3f} risk@30%={(e > 0.30).mean():.3f} "
                f"risk@40%={(e > 0.40).mean():.3f}")


# ============================================================================
# Scores
# ============================================================================
def block_index(ts_org, block_hours):
    # pandas 3 stores datetimes with microsecond resolution by default -> force ns before dividing
    ns = ts_org.as_unit("ns").asi8
    size = int(block_hours) * 3600 * 10 ** 9
    return (ns // size).astype(np.int64)


def block_aggregate(s, e, keys, agg="max"):
    """Aggregate window score/error to blocks: s_B = max s_t; e_B = max (agg='max') or mean (agg='mean')."""
    uniq, inv = np.unique(keys, return_inverse=True)
    sb = np.full(len(uniq), -np.inf)
    np.maximum.at(sb, inv, s)
    if agg == "max":
        eb = np.full(len(uniq), -np.inf)
        np.maximum.at(eb, inv, e)
    else:
        esum = np.zeros(len(uniq))
        np.add.at(esum, inv, e)
        cnt = np.bincount(inv, minlength=len(uniq))
        eb = esum / np.maximum(cnt, 1)
    return sb, eb


def window_features(Xkw, ts_org, H, eps):
    """Ex-ante features from the 168h context X (kW) and origin timestamp."""
    last = Xkw[:, -24:]
    prev = Xkw[:, -48:-24]
    first_day = Xkw[:, 0:24]
    mean24 = last.mean(axis=1)
    mean_prev = prev.mean(axis=1)
    mean168 = Xkw.mean(axis=1)
    std24 = last.std(axis=1)
    std168 = Xkw.std(axis=1)
    denom = np.maximum(mean24, eps)
    rng24 = last.max(axis=1) - last.min(axis=1)
    mad24 = np.abs(np.diff(last, axis=1)).mean(axis=1)
    hour = ts_org.hour.to_numpy().astype(np.float64)
    dow = ts_org.day_of_week.to_numpy().astype(np.float64)
    doy = ts_org.day_of_year.to_numpy().astype(np.float64)
    f = {
        "log_denom": np.log(denom),
        "mean24": mean24,
        "mean168": mean168,
        "std24": std24,
        "std168": std168,
        "cv24": std24 / denom,
        "cv168": std168 / denom,
        "range24_rel": rng24 / denom,
        "mad24_rel": mad24 / denom,
        "ratio_24_168": mean24 / np.maximum(mean168, eps),
        "ratio_24_prev24": mean24 / np.maximum(mean_prev, eps),
        "trend_24_prev24": (mean24 - mean_prev) / denom,
        "trend_last6_24": (Xkw[:, -6:].mean(axis=1) - mean24) / denom,
        "last": Xkw[:, -1],
        "diff_lag24_rel": np.abs(Xkw[:, -1] - Xkw[:, -25]) / denom,
        "diff_week_rel": np.abs(Xkw[:, -1] - Xkw[:, 0]) / denom,
        "snmae24_rel": np.abs(last - prev).mean(axis=1) / denom,
        "snmae_week_rel": np.abs(last - first_day).mean(axis=1) / denom,
        "hour": hour,
        "dow": dow,
        "is_weekend": (dow >= 5).astype(np.float64),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "target_hour": (hour + 1) % 24 if H == 1 else hour,
    }
    return np.column_stack([f[k] for k in FEATURE_NAMES]).astype(np.float32)


def gate_metrics(score, err, tau):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y = (err > tau).astype(int)
    n = len(y)
    prev = float(y.mean())
    if y.sum() == 0 or y.sum() == n:
        return np.nan, np.nan, prev, n
    return float(roc_auc_score(y, score)), float(average_precision_score(y, score)), prev, n


def stage_scores(args):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from scipy.stats import spearmanr
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tag_root = m1_root(args.tag)
    eps = M1CFG["eps_floor_kw"]
    taus = M1CFG["tau_grid"]
    backbones = M1CFG["backbones"]
    seeds = M1CFG["seeds"]

    rows = []        # per-seed gate AUROC/AUPR
    blk_rows = []    # per-seed block-level error distributions (max vs mean)
    spear_rows = []  # per-seed spearman
    point_rows = []  # point model test metrics
    main_tau = {}    # horizon -> tau used for ROC figure
    roc_data = {}    # (H, score) -> (fpr, tpr)

    for H in M1CFG["horizons"]:
        data = prepare(H)
        tr, cal, te = data["train"], data["cal"], data["test"]
        bh = M1CFG["block_hours"][H]
        n_cal, n_te = len(cal["org"]), len(te["org"])
        log(f"[scores] H={H}: cal windows={n_cal}, test windows={n_te}, block={bh}h")

        err = {}
        pred = {}
        for b in backbones:
            for sd_ in seeds:
                rdir = tag_root / "point" / f"uci235__{b}__H{H}__seed{sd_}"
                p = np.load(rdir / "preds.npz")
                for split in ("cal", "test"):
                    s = data[split]
                    pr = p[split].astype(np.float64)
                    pred[(b, sd_, split)] = pr
                    err[(b, sd_, split)] = np.abs(pr - s["Ykw"]).mean(axis=1) / s["denom"]
                m = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
                point_rows.append(dict(backbone=b, horizon=H, seed=sd_,
                                       cal_nmae_mean=m["cal"]["nmae_mean"], cal_nmae_median=m["cal"]["nmae_median"],
                                       cal_risk10=m["cal"]["risk_tau10"], cal_risk20=m["cal"]["risk_tau20"],
                                       cal_risk30=m["cal"]["risk_tau30"], cal_risk40=m["cal"]["risk_tau40"],
                                       test_nmae_mean=m["test"]["nmae_mean"], test_nmae_median=m["test"]["nmae_median"],
                                       test_risk10=m["test"]["risk_tau10"], test_risk20=m["test"]["risk_tau20"],
                                       test_risk30=m["test"]["risk_tau30"], test_risk40=m["test"]["risk_tau40"],
                                       test_mae_abs=m["test"]["mae_abs"]))

        # ---- score bank: (backbone, seed, score_name, split) -> array ----
        bank = {}
        # (e) vol reference: std of last 24h / denom
        for split in ("cal", "test"):
            s = data[split]
            last = s["Xkw"][:, -24:]
            vol = last.std(axis=1) / s["denom"]
            for b in backbones:
                for sd_ in seeds:
                    bank[(b, sd_, "vol", split)] = vol

        # (b) ens_var: deep ensemble (M=5 seeds) std of predictions / denom
        for b in backbones:
            for split in ("cal", "test"):
                stack = np.stack([pred[(b, sd_, split)] for sd_ in seeds], axis=0)  # [S,N,H]
                v = stack.std(axis=0).mean(axis=1) / data[split]["denom"]
                for sd_ in seeds:
                    bank[(b, sd_, "ens_var", split)] = v

        # (d) disagree: std across 3 backbones' predictions (avg over seeds & steps) / denom
        for split in ("cal", "test"):
            acc = np.zeros(len(data[split]["org"]), dtype=np.float64)
            for sd_ in seeds:
                stack = np.stack([pred[(b, sd_, split)] for b in backbones], axis=0)  # [3,N,H]
                acc += stack.std(axis=0).mean(axis=1)
            dis = (acc / len(seeds)) / data[split]["denom"]
            for b in backbones:
                for sd_ in seeds:
                    bank[(b, sd_, "disagree", split)] = dis

        # (a) q_width: quantile head q90-q10 (relative width)
        for b in backbones:
            for sd_ in seeds:
                rdir = tag_root / "quantile" / f"uci235__{b}__H{H}__seed{sd_}"
                qp = np.load(rdir / "preds.npz")
                for split in ("cal", "test"):
                    q = qp[split].astype(np.float64)  # [N,3,H]
                    w = (q[:, 2] - q[:, 0]).mean(axis=1) / data[split]["denom"]
                    bank[(b, sd_, "q_width", split)] = w

        # (c) err_pred: GBDT on OOF residuals (train), features ex-ante
        F_tr = window_features(tr["Xkw"], tr["ts_org"], H, eps)
        F_cal = window_features(cal["Xkw"], cal["ts_org"], H, eps)
        F_te = window_features(te["Xkw"], te["ts_org"], H, eps)
        for b in backbones:
            oof = np.load(tag_root / "oof" / f"uci235__{b}__H{H}__oof.npz")
            e_oof = oof["e_oof"].astype(np.float64)
            gbr = HistGradientBoostingRegressor(
                loss="squared_error", max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                min_samples_leaf=50, l2_regularization=1.0, random_state=42)
            gbr.fit(F_tr, np.log(e_oof + 1e-3))
            s_cal = gbr.predict(F_cal)
            s_te = gbr.predict(F_te)
            for sd_ in seeds:
                bank[(b, sd_, "err_pred", "cal")] = s_cal
                bank[(b, sd_, "err_pred", "test")] = s_te
            # in-sample fit diagnostics (train period)
            r2_tr = float(gbr.score(F_tr, np.log(e_oof + 1e-3)))
            rho_cal = float(spearmanr(s_cal, err[(b, seeds[0], "cal")])[0])
            log(f"[err_pred] {b} H={H}: train R2(log e)={r2_tr:.3f} spearman(cal,seed42)={rho_cal:.3f}")

        # ---- gate AUROC/AUPR (window-level, block-mean, block-max) ----
        blk = {}
        for split in ("cal", "test"):
            keys = block_index(data[split]["ts_org"], bh)
            blk[split] = keys
        blk_dist = []
        for b in backbones:
            for sd_ in seeds:
                for split in ("cal", "test"):
                    e = err[(b, sd_, split)]
                    keys = blk[split]
                    sb, eb_max = block_aggregate(np.zeros(len(e)), e, keys, agg="max")
                    _, eb_mean = block_aggregate(np.zeros(len(e)), e, keys, agg="mean")
                    blk_dist.append(dict(
                        backbone=b, horizon=H, seed=sd_, split=split, n_blocks=int(len(eb_max)),
                        e_max_q50=float(np.median(eb_max)), e_max_q90=float(np.quantile(eb_max, 0.90)),
                        e_mean_q50=float(np.median(eb_mean)), e_mean_q90=float(np.quantile(eb_mean, 0.90)),
                        **{f"prev_max_tau{int(round(t * 100))}": float((eb_max > t).mean()) for t in taus},
                        **{f"prev_mean_tau{int(round(t * 100))}": float((eb_mean > t).mean()) for t in taus},
                    ))
                    for sc in SCORE_NAMES:
                        s = bank[(b, sd_, sc, split)]
                        rho = spearmanr(s, e)[0]
                        spear_rows.append(dict(backbone=b, horizon=H, seed=sd_, score=sc, split=split,
                                               spearman=float(rho)))
                        for level in ("window", "block_mean", "block_max"):
                            if level == "window":
                                ss, ee = s, e
                            elif level == "block_mean":
                                ss, ee = block_aggregate(s, e, keys, agg="mean")
                            else:
                                ss, ee = block_aggregate(s, e, keys, agg="max")
                            for tau in taus:
                                auroc, aupr, prev, n = gate_metrics(ss, ee, tau)
                                rows.append(dict(backbone=b, horizon=H, seed=sd_, score=sc, split=split,
                                                 level=level, tau=tau, auroc=auroc, aupr=aupr,
                                                 prevalence=prev, n=n))
        blk_rows.extend(blk_dist)

        # ---- main gate tau per horizon: H=1 -> 0.10; H=24 -> smallest tau with cal prev in [0.2,0.8] ----
        if H == 1:
            main_tau[H] = 0.10
        else:
            chosen = None
            for tau in taus:
                prevs = [float((err[(b, sd_, "cal")] > tau).mean()) for b in backbones for sd_ in seeds]
                if 0.15 <= float(np.mean(prevs)) <= 0.85:
                    chosen = tau
                    break
            main_tau[H] = chosen if chosen is not None else taus[-1]
        log(f"[scores] H={H}: main gate tau = {main_tau[H]:.2f}")

        # ---- ROC curves for the figure (test, window-level) ----
        from sklearn.metrics import roc_curve
        tau = main_tau[H]
        grid = np.linspace(0, 1, 101)
        for sc in SCORE_NAMES:
            tprs = []
            for b in backbones:
                for sd_ in seeds:
                    y = (err[(b, sd_, "test")] > tau).astype(int)
                    if y.sum() == 0 or y.sum() == len(y):
                        continue
                    fpr, tpr, _ = roc_curve(y, bank[(b, sd_, sc, "test")])
                    tprs.append(np.interp(grid, fpr, tpr))
            if tprs:
                roc_data[(H, sc)] = (grid, np.mean(tprs, axis=0), np.std(tprs, axis=0))

    # ---- tables ----
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "m1_gate_auroc_by_seed.csv", index=False)
    agg = (df.groupby(["horizon", "backbone", "score", "split", "level", "tau"], as_index=False)
             .agg(auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
                  aupr_mean=("aupr", "mean"), aupr_std=("aupr", "std"),
                  prevalence_mean=("prevalence", "mean"), n_mean=("n", "mean"),
                  n_valid=("auroc", "count")))
    df_all = df.assign(backbone="ALL")
    agg_all = (df_all.groupby(["horizon", "backbone", "score", "split", "level", "tau"], as_index=False)
                      .agg(auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
                           aupr_mean=("aupr", "mean"), aupr_std=("aupr", "std"),
                           prevalence_mean=("prevalence", "mean"), n_mean=("n", "mean"),
                           n_valid=("auroc", "count")))
    summary = pd.concat([agg, agg_all], ignore_index=True)
    summary.to_csv(TAB / "m1_gate_auroc_summary.csv", index=False)

    sp = pd.DataFrame(spear_rows)
    sp.to_csv(TAB / "m1_scores_spearman_by_seed.csv", index=False)
    sp_sum = (sp.assign(backbone="ALL")
                .groupby(["horizon", "backbone", "score", "split"], as_index=False)
                .agg(spearman_mean=("spearman", "mean"), spearman_std=("spearman", "std")))
    sp_sum.to_csv(TAB / "m1_scores_spearman_summary.csv", index=False)

    pd.DataFrame(point_rows).to_csv(TAB / "m1_point_metrics.csv", index=False)

    bdf = pd.DataFrame(blk_rows)
    bsum = (bdf.assign(backbone="ALL")
               .groupby(["horizon", "backbone", "split"], as_index=False).mean(numeric_only=True))
    bsum_all = (bdf.groupby(["horizon", "backbone", "split"], as_index=False).mean(numeric_only=True))
    pd.concat([bsum_all, bsum], ignore_index=True).to_csv(TAB / "m1_block_error_distribution.csv", index=False)

    # compact pivot for reading: test window-level AUROC at main tau and all taus
    for level, fname in (("window", "m1_gate_auroc_pivot_test_window.csv"),
                         ("block_mean", "m1_gate_auroc_pivot_test_block_mean.csv")):
        piv = summary[(summary["split"] == "test") & (summary["level"] == level)].copy()
        piv["tau_pct"] = (piv["tau"] * 100).round(0).astype(int)
        piv_tab = piv.pivot_table(index=["horizon", "score"], columns=["backbone", "tau_pct"],
                                  values="auroc_mean").round(3)
        piv_tab.to_csv(TAB / fname)
        print(f"\n=== test {level}-level AUROC (mean over seeds) ===")
        print(piv_tab.to_string())

    # block error distribution (H=1): max vs mean -> evidence for the block-error freeze
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, H in zip(axes, M1CFG["horizons"]):
        bh = M1CFG["block_hours"][H]
        data = prepare(H)
        s = data["test"]
        keys = block_index(s["ts_org"], bh)
        vals_max, vals_mean = [], []
        for b in backbones:
            for sd_ in seeds:
                p = np.load(tag_root / "point" / f"uci235__{b}__H{H}__seed{sd_}" / "preds.npz")["test"].astype(np.float64)
                e = np.abs(p - s["Ykw"]).mean(axis=1) / s["denom"]
                _, emx = block_aggregate(np.zeros(len(e)), e, keys, agg="max")
                _, emn = block_aggregate(np.zeros(len(e)), e, keys, agg="mean")
                vals_max.append(emx)
                vals_mean.append(emn)
        vals_max = np.concatenate(vals_max)
        vals_mean = np.concatenate(vals_mean)
        for vals, lab, col in ((vals_max, "block max e_B=max e_t", "#C44E52"),
                               (vals_mean, "block mean e_B=mean e_t", "#4C72B0")):
            xs = np.sort(vals)
            ys = np.arange(1, len(xs) + 1) / len(xs)
            ax.plot(xs, ys, color=col, lw=2, label=lab)
        for t in taus:
            ax.axvline(t, color="gray", ls=":", lw=1)
            ax.text(t, 0.02, f"{int(round(t * 100))}%", fontsize=7, ha="center")
        ax.set_xlim(0, 2.5)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("block error")
        ax.set_ylabel("CDF over blocks (test, pooled 3 backbones x 5 seeds)")
        ax.set_title(f"H={H}, block={bh}h ({len(vals_max) // (len(backbones) * len(seeds))} blocks/run)")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.3)
    fig.suptitle("M1 block error: max vs mean of window nMAE (evidence for block-level calibration freeze)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_m1_block_error_dist.png", dpi=150)
    plt.close(fig)

    # ---- figures ----
    colors = {"q_width": "#4C72B0", "ens_var": "#DD8452", "err_pred": "#55A868",
              "disagree": "#C44E52", "vol": "#8172B3"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, H in zip(axes, M1CFG["horizons"]):
        tau = main_tau[H]
        sub = summary[(summary["horizon"] == H) & (summary["split"] == "test") &
                      (summary["level"] == "window") & (np.isclose(summary["tau"], tau)) &
                      (summary["backbone"] != "ALL")]
        x = np.arange(len(SCORE_NAMES))
        w = 0.26
        for i, b in enumerate(backbones):
            vals = [float(sub[(sub["score"] == sc) & (sub["backbone"] == b)]["auroc_mean"].iloc[0])
                    if len(sub[(sub["score"] == sc) & (sub["backbone"] == b)]) else np.nan
                    for sc in SCORE_NAMES]
            ax.bar(x + (i - 1) * w, vals, width=w, label=b)
        ax.axhline(0.65, color="k", ls="--", lw=1, label="threshold 0.65")
        ax.axhline(0.5, color="gray", ls=":", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(SCORE_NAMES, rotation=15)
        ax.set_ylim(0.4, 1.0)
        ax.set_ylabel("Gate AUROC (test, window-level)")
        ax.set_title(f"H={H}, tau={int(round(tau * 100))}%")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("M1 gate AUROC: difficulty score vs window nMAE > tau (UCI235, 5 seeds)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_m1_gate_auroc.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, H in zip(axes, M1CFG["horizons"]):
        tau = main_tau[H]
        for sc in SCORE_NAMES:
            if (H, sc) not in roc_data:
                continue
            grid, m, s_ = roc_data[(H, sc)]
            ax.plot(grid, m, color=colors[sc], lw=1.8, label=sc)
            ax.fill_between(grid, np.clip(m - s_, 0, 1), np.clip(m + s_, 0, 1), color=colors[sc], alpha=0.12)
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(f"H={H}, tau={int(round(tau * 100))}% (test, window-level)")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.3)
    fig.suptitle("M1 gate ROC curves (mean +/- sd over 3 backbones x 5 seeds)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_m1_gate_roc.png", dpi=150)
    plt.close(fig)
    log(f"[scores] tables -> {TAB / 'm1_gate_auroc_summary.csv'}; figures -> fig_m1_gate_auroc.png, fig_m1_gate_roc.png")


# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["point", "quantile", "oof", "scores", "all"])
    ap.add_argument("--tag", default="m1", help="run root name under runs/")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--epochs-point", type=int, default=M1CFG["epochs_point"])
    ap.add_argument("--epochs-quantile", type=int, default=M1CFG["epochs_quantile"])
    ap.add_argument("--epochs-oof", type=int, default=M1CFG["epochs_oof"])
    ap.add_argument("--backbones", default=None, help="override: comma list (smoke only)")
    ap.add_argument("--seeds", default=None, help="override: comma list (smoke only)")
    ap.add_argument("--horizons", default=None, help="override: comma list (smoke only)")
    args = ap.parse_args()
    if args.backbones:
        M1CFG["backbones"] = args.backbones.split(",")
    if args.seeds:
        M1CFG["seeds"] = [int(s) for s in args.seeds.split(",")]
    if args.horizons:
        M1CFG["horizons"] = [int(h) for h in args.horizons.split(",")]

    t0 = time.time()
    gov = govern()
    log(f"govern={gov} stage={args.stage} tag={args.tag} device={args.device} cuda={torch.cuda.is_available()}")
    if args.stage in ("point", "all"):
        stage_point(args)
    if args.stage in ("quantile", "all"):
        stage_quantile(args)
    if args.stage in ("oof", "all"):
        stage_oof(args)
    if args.stage in ("scores", "all"):
        stage_scores(args)
    log(f"stage {args.stage} done in {time.time() - t0:.1f}s")
    # torch CUDA teardown can crash at interpreter exit on this host (0xC0000409); all outputs are
    # already written atomically, so exit cleanly without running module teardown.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
