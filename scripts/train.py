"""M0-4 training entry point: point forecasters with per-epoch checkpointing and atomic run status.

run_id = {dataset}__{backbone}__H{horizon}__seed{seed}
runs/<run_id>/last.pt      checkpoint after every epoch (atomic replace)
runs/<run_id>/status.json  written only when the run completes (atomic replace)
runs/<run_id>/metrics.json final metrics (atomic replace)

Resume: if last.pt exists and status.json is not completed, training continues from the last epoch.
Skip:   if status.json is completed, the run is skipped.
Test hook: --stop-after N simulates an interruption after epoch N (no status.json written).

Usage:
  python train.py --dataset uci235 --backbone dlinear --horizon 1 --seed 42 --epochs 8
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

RUNS = D.ROOT / "runs"


def atomic_write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch_save(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def prepare_dataset(dataset, horizon, L):
    if dataset != "uci235":
        raise ValueError("M0-4 smoke only supports dataset=uci235")
    h = pd.read_csv(D.PROC / "uci235_hourly.csv", parse_dates=["timestamp"])
    y = h["y"].to_numpy(dtype=np.float64)
    ts = pd.DatetimeIndex(h["timestamp"])
    bounds = D.split_bounds(len(y), D.CFG["cal_ratio"], D.CFG["test_ratio"])
    tr_a, tr_b = bounds["train"]
    mu = float(np.nanmean(y[tr_a:tr_b]))
    sd = float(np.nanstd(y[tr_a:tr_b]))
    splits = {}
    for split in ("train", "cal", "test"):
        a, b = bounds[split]
        stride = 1 if split == "train" else horizon
        X, Y, org = D.build_windows(y, L, horizon, a, b, stride)
        splits[split] = dict(
            X=((X - mu) / sd).astype(np.float32),
            Y=((Y - mu) / sd).astype(np.float32),
            org=org,
        )
    meta = dict(dataset=dataset, L=L, H=horizon, mu=mu, sd=sd, bounds=bounds,
                n_windows={k: int(len(v["org"])) for k, v in splits.items()},
                first_origin={k: str(ts[v["org"][0]]) for k, v in splits.items()},
                last_origin={k: str(ts[v["org"][-1]]) for k, v in splits.items()})
    return splits, meta, y


@torch.no_grad()
def eval_loss(model, X, Y, device, batch=1024):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(device)
        yb = torch.from_numpy(Y[i:i + batch]).to(device)
        out = model(xb)
        tot += float((out - yb).abs().sum())
        n += out.numel()
    return tot / max(n, 1)


@torch.no_grad()
def evaluate_windows(model, X, Y, mu, sd, device, batch=1024):
    """Denormalize and compute window nMAE / risk metrics with data.window_nmae."""
    model.eval()
    preds = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(device)
        preds.append(model(xb).cpu().numpy())
    Yhat = np.vstack(preds).astype(np.float64) * sd + mu
    Yo = Y.astype(np.float64) * sd + mu
    Xo = X.astype(np.float64) * sd + mu
    e, denom = D.window_nmae(Xo, Yo, Yhat, D.CFG["eps_floor_kw"])
    return dict(
        n=int(len(e)),
        nmae_mean=float(e.mean()), nmae_median=float(np.median(e)),
        risk_tau10=float((e > 0.10).mean()), risk_tau20=float((e > 0.20).mean()),
        risk_tau30=float((e > 0.30).mean()),
        mae_abs=float(np.abs(Yhat - Yo).mean()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="uci235")
    ap.add_argument("--backbone", default="dlinear", choices=["dlinear", "tcn", "lstm"])
    ap.add_argument("--horizon", type=int, default=1, choices=[1, 24])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--stop-after", type=int, default=None,
                    help="simulate interruption after this epoch index (no status.json written)")
    args = ap.parse_args()

    t_start = time.time()
    gov = govern()
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")

    run_id = f"{args.dataset}__{args.backbone}__H{args.horizon}__seed{args.seed}"
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    ckpt_path = run_dir / "last.pt"
    metrics_path = run_dir / "metrics.json"

    if status_path.exists():
        try:
            st = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            st = {}
        if st.get("status") == "completed":
            print(f"[skip] {run_id} already completed at {st.get('finished_at')}")
            return

    splits, meta, _ = prepare_dataset(args.dataset, args.horizon, D.CFG["L_hourly"])
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = build_model(args.backbone, D.CFG["L_hourly"], args.horizon).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.L1Loss()
    n_params = count_params(model)

    start_epoch = 0
    history = []
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["opt_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        history = list(ckpt["history"])
        print(f"[resume] {run_id} from epoch {start_epoch} (history len={len(history)})")

    tr = splits["train"]
    ds = TensorDataset(torch.from_numpy(tr["X"]), torch.from_numpy(tr["Y"]))
    g = torch.Generator().manual_seed(args.seed)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, generator=g, drop_last=False)

    print(f"[run] {run_id} device={device} params={n_params} train_windows={len(tr['X'])} "
          f"cal_windows={len(splits['cal']['X'])} test_windows={len(splits['test']['X'])}")
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(xb)
            n += len(xb)
        train_loss = tot / max(n, 1)
        cal_loss = eval_loss(model, splits["cal"]["X"], splits["cal"]["Y"], device)
        rec = dict(epoch=epoch, train_loss=train_loss, cal_loss=cal_loss,
                   lr=opt.param_groups[0]["lr"], sec=round(time.time() - t0, 2))
        history.append(rec)
        print(f"  epoch {epoch}: train_L1={train_loss:.5f} cal_L1={cal_loss:.5f} ({rec['sec']}s)")
        atomic_torch_save(dict(epoch=epoch, model_state=model.state_dict(), opt_state=opt.state_dict(),
                               history=history, args=vars(args)), ckpt_path)
        if args.stop_after is not None and epoch >= args.stop_after:
            print(f"[stopped] simulated interruption after epoch {epoch}; checkpoint kept, no status.json")
            return

    cal_metrics = evaluate_windows(model, splits["cal"]["X"], splits["cal"]["Y"], meta["mu"], meta["sd"], device)
    test_metrics = evaluate_windows(model, splits["test"]["X"], splits["test"]["Y"], meta["mu"], meta["sd"], device)
    finished_at = time.strftime("%Y-%m-%d %H:%M:%S")
    elapsed = time.time() - t_start
    metrics = dict(run_id=run_id, args=vars(args), meta=meta, n_params=n_params,
                   history=history, cal=cal_metrics, test=test_metrics,
                   elapsed_sec=round(elapsed, 1), finished_at=finished_at)
    atomic_write_json(metrics_path, metrics)
    status = dict(run_id=run_id, status="completed", dataset=args.dataset, backbone=args.backbone,
                  horizon=args.horizon, seed=args.seed, epochs=args.epochs, n_params=n_params,
                  device=str(device), final_train_loss=history[-1]["train_loss"],
                  final_cal_loss=history[-1]["cal_loss"],
                  test_nmae_mean=test_metrics["nmae_mean"], test_risk_tau10=test_metrics["risk_tau10"],
                  started_at=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_start)),
                  finished_at=finished_at, elapsed_sec=round(elapsed, 1), govern=gov)
    atomic_write_json(status_path, status)
    print(f"[done] {run_id}: train_L1 {history[0]['train_loss']:.5f} -> {history[-1]['train_loss']:.5f}; "
          f"test nMAE mean={test_metrics['nmae_mean']:.4f} risk@10%={test_metrics['risk_tau10']:.4f} "
          f"elapsed={elapsed:.1f}s")


if __name__ == "__main__":
    main()
