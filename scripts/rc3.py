"""rc3.py — RC3 core library: block construction, grouping, Lambda grids, grouped LTT (Holm),
minimum-sample fallback, block-level decision, evaluation metrics, and no-guarantee baselines.

Frozen at M1 (see AJSE_2027/15_M1_训练_难度分数与gateAUROC_v1.md §4):
  block      : 12h (H=1), 24h (H=24); clock-aligned, non-overlapping; 1 trial = 1 block
  block score: s_B = max_{t in B} s_t
  block error: e_B = mean_{t in B} e_t   (revised from max at M1)
  decision   : accept the whole block iff s_B <= lambda_hat_g; otherwise abstain (block-level)
  LTT        : p_j = BinomCDF(k_j; n_j, alpha) (lower tail), Holm step-down, safe set -> argmax cal acceptance
  Lambda     : within-group quantiles q05..q95 of TRAIN/VALIDATION s_B (m=30); never uses cal/test
  fallback   : |cal_g| < n_min_total -> parent group lambda_hat (in-household only); empty safe set -> abstain

Baselines (no finite-sample guarantee unless noted):
  global_ltt       : same LTT without grouping
  emp_group_match  : per-group threshold = cal quantile at RC3's within-group cal acceptance rate
  emp_global_match : global threshold = cal quantile at RC3's global cal acceptance rate
  emp_group_risk   : per-group largest Lambda threshold with cal empirical risk <= alpha
  emp_global_risk  : global largest Lambda threshold with cal empirical risk <= alpha
  cap_online       : CAP-style online adaptive threshold (ACI update on selected blocks only)
"""
import numpy as np
import pandas as pd
from scipy.stats import binom

DEFAULTS = dict(m=30, lo=0.05, hi=0.95, n_min=30, n_min_total=100, delta=0.10, procedure="holm")

GROUPINGS = ("global", "halfday", "daytype", "halfday_daytype")


# ----------------------------------------------------------------------------
# Blocks & groups
# ----------------------------------------------------------------------------
def block_index(ts_org, block_hours):
    """Integer block id aligned to clock (pandas 3 datetime64[us] -> force ns)."""
    ns = pd.DatetimeIndex(ts_org).as_unit("ns").asi8
    size = int(block_hours) * 3600 * 10 ** 9
    return (ns // size).astype(np.int64)


def make_blocks(ts_org, s_win, e_win, block_hours):
    """Aggregate window score/error to clock-aligned blocks.

    s_B = max s_t, e_B = mean e_t, n_win = number of windows in block.
    Returns DataFrame [block_id, t_start, n_win, s_B, e_B] sorted by t_start.
    """
    ts = pd.DatetimeIndex(ts_org)
    s = np.asarray(s_win, dtype=float)
    e = np.zeros(len(s)) if e_win is None else np.asarray(e_win, dtype=float)
    keys = block_index(ts, block_hours)
    order = np.argsort(keys, kind="stable")
    keys_s = keys[order]
    uniq, start_idx, counts = np.unique(keys_s, return_index=True, return_counts=True)
    s_B = np.maximum.reduceat(s[order], start_idx)
    e_B = np.add.reduceat(e[order], start_idx) / counts
    t_start = ts[order][start_idx]
    return pd.DataFrame(dict(block_id=uniq, t_start=t_start, n_win=counts, s_B=s_B, e_B=e_B))


def group_names(grouping):
    if grouping == "global":
        return ["ALL"]
    if grouping == "halfday":
        return ["AM", "PM"]
    if grouping == "daytype":
        return ["WD", "WE"]
    if grouping == "halfday_daytype":
        return ["AM_WD", "AM_WE", "PM_WD", "PM_WE"]
    raise ValueError(f"unknown grouping: {grouping}")


def group_labels(block_df, grouping):
    """Group label per block from its start timestamp (ex-ante, known at decision time)."""
    h = block_df["t_start"].dt.hour.to_numpy()
    wd = block_df["t_start"].dt.day_of_week.to_numpy() < 5
    if grouping == "global":
        return np.array(["ALL"] * len(block_df), dtype=object)
    if grouping == "halfday":
        return np.where(h < 12, "AM", "PM").astype(object)
    if grouping == "daytype":
        return np.where(wd, "WD", "WE").astype(object)
    if grouping == "halfday_daytype":
        return (np.where(h < 12, "AM", "PM") + "_" + np.where(wd, "WD", "WE")).astype(object)
    raise ValueError(f"unknown grouping: {grouping}")


def parent_map_for(grouping):
    if grouping == "global":
        return {"ALL": None}
    out = {"ALL": None}
    for g in group_names(grouping):
        out[g] = "ALL"
    return out


# ----------------------------------------------------------------------------
# Lambda grid, p-values, Holm, grouped LTT
# ----------------------------------------------------------------------------
def lambda_grid(s_values, m=30, lo=0.05, hi=0.95):
    """Fixed threshold grid from train/validation block scores (never cal/test)."""
    qs = np.linspace(lo, hi, m)
    return np.unique(np.quantile(np.asarray(s_values, dtype=float), qs))


def binomial_pvalue(n, k, alpha):
    """Lower-tail binomial CDF: P[Binomial(n, alpha) <= k]."""
    n = int(n)
    k = int(k)
    if n <= 0:
        return 1.0
    return float(binom.cdf(k, n, alpha))


def holm_select(p_values, delta):
    """Holm step-down; returns set of rejected indices (safe thresholds)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    safe = set()
    for rank, idx in enumerate(order):
        if p[idx] <= delta / (m - rank):
            safe.add(int(idx))
        else:
            break
    return safe


def fixed_sequence_select(p_values, delta, n_j=None, n_min=0):
    """Fixed-sequence over thresholds with n_j >= n_min in ascending lambda order: reject while p_j <= delta,
    stop at first non-rejection. Pre-registered sensitivity only (Holm is the primary procedure)."""
    safe = set()
    for j, pj in enumerate(p_values):
        if n_j is not None and n_j[j] < n_min:
            continue
        if pj <= delta:
            safe.add(j)
        else:
            break
    return safe


def ltt_group(s_cal, e_cal, Lambda, alpha, delta, tau, n_min=30, procedure="holm"):
    """LTT for one group on cal blocks. Returns dict with lambda_hat (None -> abstain), p-values, n_j, k_j."""
    s_cal = np.asarray(s_cal, dtype=float)
    e_cal = np.asarray(e_cal, dtype=float)
    Lambda = np.asarray(Lambda, dtype=float)
    m = len(Lambda)
    p = np.ones(m)
    n_j = np.zeros(m, dtype=int)
    k_j = np.zeros(m, dtype=int)
    for j, lam in enumerate(Lambda):
        acc = s_cal <= lam
        n = int(acc.sum())
        k = int((e_cal[acc] > tau).sum()) if n else 0
        n_j[j] = n
        k_j[j] = k
        p[j] = binomial_pvalue(n, k, alpha) if n >= n_min else 1.0
    if procedure == "holm":
        S = holm_select(p, delta)
    elif procedure == "fixed":
        S = fixed_sequence_select(p, delta, n_j=n_j, n_min=n_min)
    else:
        raise ValueError(procedure)
    out = dict(n_cal=int(len(s_cal)), n_j=n_j.tolist(), k_j=k_j.tolist(), p=p.tolist(),
               Lambda=[float(x) for x in Lambda], safe_idx=sorted(S))
    if not S:
        out.update(lambda_hat=None, abstain=True, accept_rate_cal=0.0, risk_cal=None, best_idx=None)
        return out
    best = max(S, key=lambda j: (n_j[j], -Lambda[j]))  # max cal acceptance, tie -> smaller lambda
    out.update(lambda_hat=float(Lambda[best]), abstain=False,
               accept_rate_cal=float(n_j[best] / len(s_cal)),
               risk_cal=float(k_j[best] / n_j[best]) if n_j[best] else None,
               best_idx=int(best))
    return out


def ltt_select(blocks_cal, Lambda_by_group, grouping, alpha, delta, tau, n_min=30,
               n_min_total=100, procedure="holm"):
    """Grouped LTT with minimum-sample fallback to parent (in-household only).

    blocks_cal: DataFrame with columns group, s_B, e_B (cal split only).
    Lambda_by_group: dict group -> threshold grid (built from train/validation blocks).
    Returns (final, details):
      final  : dict group -> {lambda_hat|None, source: own|fallback:<parent>|abstain, n_cal}
      details: dict group -> own ltt_group result
    """
    pm = parent_map_for(grouping)
    details = {}
    for g, Lambda in Lambda_by_group.items():
        sub = blocks_cal[blocks_cal["group"] == g]
        details[g] = ltt_group(sub["s_B"].to_numpy(), sub["e_B"].to_numpy(), Lambda, alpha, delta, tau,
                               n_min=n_min, procedure=procedure)
    final = {}
    for g in Lambda_by_group:
        n_g = int((blocks_cal["group"] == g).sum())
        if g == "ALL" or n_g >= n_min_total:
            d = details[g]
            final[g] = dict(lambda_hat=d["lambda_hat"], source="own" if not d["abstain"] else "abstain",
                            n_cal=n_g)
        else:
            p = pm.get(g)
            dpar = details.get(p) if p is not None else None
            if dpar is not None and not dpar["abstain"]:
                final[g] = dict(lambda_hat=dpar["lambda_hat"], source=f"fallback:{p}", n_cal=n_g)
            else:
                final[g] = dict(lambda_hat=None, source="abstain", n_cal=n_g)
    return final, details


# ----------------------------------------------------------------------------
# Decision & evaluation
# ----------------------------------------------------------------------------
def lambda_vector(groups, final):
    out = np.empty(len(groups), dtype=float)
    for i, g in enumerate(groups):
        d = final.get(g)
        lam = None if d is None else d.get("lambda_hat")
        out[i] = -np.inf if lam is None else float(lam)
    return out


def eval_decision(accept, e, groups, tau):
    """Block-level (and group-level) evaluation of an acceptance mask."""
    accept = np.asarray(accept, dtype=bool)
    e = np.asarray(e, dtype=float)
    groups = np.asarray(groups, dtype=object)
    n = len(e)
    n_acc = int(accept.sum())
    risk = float((e[accept] > tau).mean()) if n_acc else None
    per_group = {}
    worst, worst_g = None, None
    for g in sorted(set(groups.tolist())):
        m = groups == g
        a = accept & m
        ng = int(m.sum())
        na = int(a.sum())
        rg = float((e[a] > tau).mean()) if na else None
        per_group[str(g)] = dict(n=ng, n_acc=na, acc_rate=float(na / ng) if ng else None, risk=rg)
        if rg is not None and (worst is None or rg > worst):
            worst, worst_g = rg, str(g)
    return dict(n=n, n_acc=n_acc, acc_rate=float(n_acc / n) if n else None, risk=risk,
                worst_group_risk=worst, worst_group=worst_g, per_group=per_group)


def window_metrics(accept_blocks, block_of_window, e_win, tau):
    """Descriptive window-level metrics for a block-level decision (accept_blocks: bool per block)."""
    acc_w = np.asarray(accept_blocks, dtype=bool)[np.asarray(block_of_window)]
    e_win = np.asarray(e_win, dtype=float)
    n = len(e_win)
    n_acc = int(acc_w.sum())
    return dict(n_win=n, n_win_acc=n_acc, acc_rate_win=float(n_acc / n) if n else None,
                risk_win=float((e_win[acc_w] > tau).mean()) if n_acc else None)


# ----------------------------------------------------------------------------
# Baselines (no guarantee)
# ----------------------------------------------------------------------------
def empirical_risk_threshold(s_cal, e_cal, Lambda, alpha, tau, n_min=30):
    """Largest lambda in Lambda with n_j >= n_min and cal empirical risk <= alpha; else None."""
    s_cal = np.asarray(s_cal, dtype=float)
    e_cal = np.asarray(e_cal, dtype=float)
    best = None
    for lam in np.asarray(Lambda, dtype=float):
        acc = s_cal <= lam
        n = int(acc.sum())
        if n < n_min:
            continue
        k = int((e_cal[acc] > tau).sum())
        if k / n <= alpha:
            best = float(lam)
    return best


def empirical_risk_select(blocks_cal, Lambda_by_group, grouping, alpha, tau, n_min=30, n_min_total=100):
    pm = parent_map_for(grouping)
    own = {}
    for g, Lambda in Lambda_by_group.items():
        sub = blocks_cal[blocks_cal["group"] == g]
        own[g] = empirical_risk_threshold(sub["s_B"].to_numpy(), sub["e_B"].to_numpy(), Lambda, alpha, tau, n_min)
    final = {}
    for g in Lambda_by_group:
        n_g = int((blocks_cal["group"] == g).sum())
        if g == "ALL" or n_g >= n_min_total:
            final[g] = dict(lambda_hat=own[g], source="own" if own[g] is not None else "abstain", n_cal=n_g)
        else:
            p = pm.get(g)
            lam = own.get(p) if p is not None else None
            final[g] = dict(lambda_hat=lam, source=f"fallback:{p}" if lam is not None else "abstain", n_cal=n_g)
    return final


def empirical_coverage_threshold(s_cal, target_rate):
    """Cal quantile at level target_rate (matches acceptance rate, no guarantee)."""
    s = np.asarray(s_cal, dtype=float)
    if target_rate is None or target_rate <= 0 or len(s) == 0:
        return None
    if target_rate >= 1.0:
        return float(s.max())
    return float(np.quantile(s, target_rate))


def empirical_coverage_select(blocks_cal, grouping, target_rates, n_min_total=100):
    """Per-group (Mondrian) or global empirical threshold matching target cal acceptance rates.

    target_rates: dict group -> target acceptance rate on cal (e.g. RC3's within-group cal acceptance).
    Groups with |cal_g| < n_min_total fall back to the parent's (global) threshold.
    """
    pm = parent_map_for(grouping)
    final = {}
    for g in target_rates:
        n_g = int((blocks_cal["group"] == g).sum())
        if g == "ALL" or n_g >= n_min_total:
            lam = empirical_coverage_threshold(blocks_cal.loc[blocks_cal["group"] == g, "s_B"].to_numpy(),
                                               target_rates[g])
            final[g] = dict(lambda_hat=lam, source="own" if lam is not None else "abstain", n_cal=n_g)
        else:
            p = pm.get(g)
            r_par = target_rates.get(p)
            lam = empirical_coverage_threshold(blocks_cal.loc[blocks_cal["group"] == p, "s_B"].to_numpy(), r_par)
            final[g] = dict(lambda_hat=lam, source=f"fallback:{p}" if lam is not None else "abstain", n_cal=n_g)
    return final


def cap_online_decide(s_sorted, e_sorted, lam0, alpha, tau, gamma=0.05):
    """CAP-style online adaptive threshold: accept if s_t <= lam_t; update lam only on accepted blocks
    via ACI-style rule lam <- lam + gamma * (alpha - 1[e_t > tau]). Returns bool accept mask."""
    lam = -np.inf if lam0 is None else float(lam0)
    n = len(s_sorted)
    acc = np.zeros(n, dtype=bool)
    s_sorted = np.asarray(s_sorted, dtype=float)
    e_sorted = np.asarray(e_sorted, dtype=float)
    for t in range(n):
        if s_sorted[t] <= lam:
            acc[t] = True
            lam = lam + gamma * (alpha - (1.0 if e_sorted[t] > tau else 0.0))
    return acc
