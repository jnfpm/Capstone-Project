"""Evaluate transaction scores and alert decisions.

The modelling pipeline uses this module to compare ranking metrics, evaluate
alert budgets, summarise detection by scheme, estimate uncertainty and draw
precision-recall curves. The caller selects the eligible transactions before
passing their labels (y), scores (s), sampling weights (w) and metadata.

Read average precision alongside prevalence because laundering is rare.
Use inverse inclusion weights for sampled data and unit weights when every
transaction is represented once. The general-purpose budget_table, per_day
and psi_table helpers are available for standalone analyses. The current
modelling script uses its own daily summary, and preprocessing computes PSI
separately.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


# ==============================================================================
# Headline metrics
# ==============================================================================
def prevalence(y, w) -> float:
    """Return the weighted fraction of transactions labelled as laundering."""
    return float(np.average(y, weights=w))


def headline(y, s, w) -> dict:
    """Combine raw row and positive counts with weighted ranking metrics."""
    ap = average_precision_score(y, s, sample_weight=w)
    p = prevalence(y, w)
    # Keep observed sample counts alongside weighted rates. Dividing average
    # precision by prevalence gives its lift over the prevalence baseline.
    return {
        "rows": len(y),
        "positives": int(np.sum(y)),
        "prevalence": p,
        "pr_auc": ap,
        "pr_auc_lift": ap / p,
        "roc_auc": roc_auc_score(y, s, sample_weight=w),
    }


def compare(models_scores: dict, y, w) -> pd.DataFrame:
    """{name: scores} -> one row per model."""
    return (
        pd.DataFrame([{"model": k, **headline(y, s, w)} for k, s in models_scores.items()])
        .sort_values("pr_auc", ascending=False)
        .reset_index(drop=True)
    )


# ==============================================================================
# Alert budgets
# ==============================================================================
def threshold_for_budget(s, w, budget: float) -> float:
    """Return the score where cumulative weighted volume reaches the target.

    Applying this score as a threshold includes every transaction tied at the
    cutoff, so the resulting alert volume can exceed the target.
    """
    order = np.argsort(-s, kind="mergesort")
    # Accumulate weighted volume from the highest score down. The first
    # position at or above the target determines the cutoff score.
    cw = np.cumsum(w[order]) / w.sum()
    k = int(np.searchsorted(cw, budget, side="left"))
    return float(s[order][min(k, len(s) - 1)])


def at_threshold(y, s, w, thr: float, n_days: float | None = None) -> dict:
    """Count scores at or above the cutoff and compute weighted alert rates and metrics."""
    a = s >= thr
    # Precision divides the weight of alerted positives by the weight of all
    # alerts. Recall uses the weight of all positives as its denominator.
    tp = float(w[a & (y == 1)].sum())
    alerts_w = float(w[a].sum())
    pos_w = float(w[y == 1].sum())
    out = {
        "threshold": thr,
        "alerts": int(a.sum()),
        "alerts_weighted": alerts_w,
        "alert_rate": alerts_w / w.sum(),
        "precision": tp / alerts_w if alerts_w else np.nan,
        "recall": tp / pos_w if pos_w else np.nan,
        "true_positives": int((a & (y == 1)).sum()),
    }
    out["lift"] = out["precision"] / prevalence(y, w) if alerts_w else np.nan
    if n_days:
        out["alerts_per_day"] = alerts_w / n_days
    return out


def budget_table(
    y,
    s,
    w,
    budgets=(0.001, 0.0025, 0.005, 0.01, 0.02, 0.05),
    thresholds_from: tuple | None = None,
    n_days: float | None = None,
) -> pd.DataFrame:
    """Compare precision and recall at fixed thresholds for several budget targets.

    When thresholds_from is supplied, choose cutoffs from those reference
    scores and weights, then apply them to the evaluation data. Otherwise,
    choose and evaluate cutoffs on the same data. The modelling pipeline
    computes its fixed-threshold comparison directly.
    """
    rows = []
    for b in budgets:
        thr = threshold_for_budget(*(thresholds_from or (s, w)), b)
        rows.append({"budget": b, **at_threshold(y, s, w, thr, n_days)})
    return pd.DataFrame(rows)


def daily_topk(s, day, w, budget: float) -> np.ndarray:
    """Select the shortest ranked prefix that reaches the daily budget target.

    The last selected row can take weighted volume above the target. Stable
    sorting preserves input order among equal scores, so a tie at the cutoff
    can be split. The exported alerts use a score threshold that includes all
    rows tied at the cutoff.
    """
    s, w = np.asarray(s, float), np.asarray(w, float)
    day = pd.Series(np.asarray(day))
    alert = np.zeros(len(s), bool)
    for _, idx in day.groupby(day).groups.items():
        idx = np.asarray(idx)
        order = idx[np.argsort(-s[idx], kind="mergesort")]
        # Reset the budget each day. Add one because the search returns the
        # zero-based position of the final row to include.
        cw = np.cumsum(w[order]) / w[idx].sum()
        k = int(np.searchsorted(cw, budget, side="left")) + 1
        alert[order[:k]] = True
    return alert


def at_alerts(y, w, alert, n_days: float | None = None) -> dict:
    """Precision / recall for a given boolean alert set (weighted)."""
    tp = float(w[alert & (y == 1)].sum())
    aw, pw = float(w[alert].sum()), float(w[y == 1].sum())
    out = {
        "alerts": int(alert.sum()),
        "alert_rate": aw / w.sum(),
        "precision": tp / aw if aw else np.nan,
        "recall": tp / pw if pw else np.nan,
        "true_positives": int((alert & (y == 1)).sum()),
    }
    out["lift"] = out["precision"] / prevalence(y, w) if aw else np.nan
    if n_days:
        out["alerts_per_day"] = aw / n_days
    return out


def daily_budget_table(y, s, w, day, budgets=(0.001, 0.0025, 0.005, 0.01, 0.02)) -> pd.DataFrame:
    """Compare weighted alert metrics across daily review budgets."""
    n_days = pd.Series(np.asarray(day)).nunique()
    return pd.DataFrame(
        [{"budget": b, **at_alerts(y, w, daily_topk(s, day, w, b), n_days)} for b in budgets]
    )


def per_day(day, y, alert) -> pd.DataFrame:
    """Summarise daily counts, precision and recall without sampling weights.

    The modelling pipeline builds its daily summary separately with weights.
    """
    d = pd.DataFrame({"day": np.asarray(day), "y": y, "alert": alert}).assign(
        tp=lambda d: d.alert & (d.y == 1)
    )
    t = d.groupby("day").agg(
        rows=("y", "size"),
        positives=("y", "sum"),
        alerts=("alert", "sum"),
        true_positives=("tp", "sum"),
    )
    t["alert_rate"] = t.alerts / t.rows
    t["precision"] = t.true_positives / t.alerts
    t["recall"] = t.true_positives / t.positives
    return t


# ==============================================================================
# Breakdowns
# ==============================================================================
def recall_breakdown(meta: pd.DataFrame, alert: np.ndarray, by: str) -> pd.DataFrame:
    """Recall among positives, grouped by a meta column (positives have weight 1)."""
    pos = meta["y"].to_numpy() == 1
    # Group only labelled positives, retaining missing values as a separate
    # group so their detection rate remains visible.
    vals = ["(none)" if pd.isna(v) else v for v in meta.loc[pos, by].tolist()]
    d = pd.DataFrame({by: vals, "caught": alert[pos]})
    t = d.groupby(by)["caught"].agg(positives="size", caught="sum")
    t["recall"] = t["caught"] / t["positives"]
    return t.sort_values("positives", ascending=False)


def scheme_catch(meta: pd.DataFrame, alert: np.ndarray) -> pd.DataFrame:
    """Summarise each attempt and mark it as caught when any row triggers an alert.

    Pass only rows eligible for alerts, such as transactions dated within
    the test window. first_alert_step is the zero-based position among those
    rows, ordered by timestamp and then row_id. A value of zero means the
    first eligible transaction triggered an alert. The value is missing when
    the scheme has no alerts.
    """
    m = meta.assign(alert=alert)
    m = m[m["Attempt ID"].notna()].sort_values(["Attempt ID", "Timestamp", "row_id"])
    # Number eligible rows within each attempt. The row ID breaks ties when
    # two transactions share a timestamp.
    m["pos"] = m.groupby("Attempt ID").cumcount()
    g = m.groupby("Attempt ID")
    out = pd.DataFrame(
        {
            "pattern": g["Pattern Type"].first(),
            "truncated": g["scheme_truncated"].first(),
            "rows": g.size(),
            "rows_alerted": g["alert"].sum(),
            "first_alert_step": m[m.alert].groupby("Attempt ID")["pos"].min(),
        }
    )
    out["caught"] = out["rows_alerted"] > 0
    return out


def scheme_summary(sc: pd.DataFrame) -> pd.DataFrame:
    """Catch rate by pattern type, complete schemes and truncated ones separately."""
    t = sc.groupby(["pattern", "truncated"]).agg(
        schemes=("caught", "size"),
        caught=("caught", "sum"),
        row_recall=("rows_alerted", "sum"),
        rows=("rows", "sum"),
        median_first_alert_step=("first_alert_step", "median"),
    )
    t["catch_rate"] = t["caught"] / t["schemes"]
    # Pool transfers across schemes for row recall. Each scheme contributes
    # one observation to the separate scheme-level catch rate.
    t["row_recall"] = t["row_recall"] / t["rows"]
    return t.drop(columns="rows")


# ==============================================================================
# Uncertainty
# ==============================================================================
def cluster_bootstrap(
    y,
    s,
    w,
    groups,
    metric="pr_auc",
    B: int = 100,
    seed: int = 0,
    budget_thr: float | None = None,
    alert: np.ndarray | None = None,
) -> dict:
    """95% interval by resampling groups (sender accounts) with replacement.

    Implemented by giving every row the multiplicity of its group in the draw,
    so no data is copied. ``metric`` in {"pr_auc", "recall", "precision"}
    (the last two need ``budget_thr`` or a fixed boolean ``alert`` set, e.g.
    daily top-k; with ``alert`` the alert set is held fixed and only the
    accounts are resampled).
    """
    codes, uniq = pd.factorize(pd.Series(groups))
    G = len(uniq)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        # Draw as many accounts as in the original sample, with replacement.
        # Scale every row of an account by the number of times it was drawn.
        mult = np.bincount(rng.integers(0, G, G), minlength=G)[codes]
        ww = w * mult
        keep = ww > 0
        yy, ss, ww = y[keep], s[keep], ww[keep]
        if yy.sum() == 0:
            continue
        if metric == "pr_auc":
            vals.append(average_precision_score(yy, ss, sample_weight=ww))
        elif alert is not None:
            # Keep the original alert decisions fixed while reweighting the
            # transactions. The daily ranking is not rerun for each draw.
            vals.append(at_alerts(yy, ww, alert[keep])[metric])
        else:
            vals.append(at_threshold(yy, ss, ww, budget_thr)[metric])
    vals = np.array(vals, float)
    return {
        "metric": metric,
        "B": len(vals),
        "mean": float(np.nanmean(vals)),
        "lo": float(np.nanpercentile(vals, 2.5)),
        "hi": float(np.nanpercentile(vals, 97.5)),
    }


# ==============================================================================
# Drift
# ==============================================================================
def _psi(p, q, eps=1e-6):
    """Compute the population stability index for aligned bin proportions."""
    # Give empty bins a small positive floor so log ratios stay finite.
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    return float(np.sum((p - q) * np.log(p / q)))


def psi_table(
    train: pd.DataFrame, w_train, others: dict, numeric, categorical, bins: int = 10
) -> pd.DataFrame:
    """Compare feature distributions using the population stability index (PSI).

    For numeric features, use unweighted training quantiles to define bin
    edges and collapse repeated edges. Use sampling weights to estimate the
    proportions within bins and categories. The preprocessing pipeline uses
    a separate PSI implementation with weighted training quantiles.

    Interpret values up to 0.1 as stable, up to 0.25 as moderate drift,
    and larger values as substantial drift.
    """
    rows = []
    for c in numeric:
        x = train[c].to_numpy(float)
        edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
        # Use the same training-derived bins for every split. Open ends
        # include values outside the range observed in training.
        edges = (
            np.r_[-np.inf, edges[1:-1], np.inf]
            if len(edges) > 2
            else np.array([-np.inf, edges[0], np.inf])
        )

        def dist(v, ww):
            h = np.histogram(v, bins=edges, weights=ww)[0]
            return h / h.sum()

        p = dist(x, w_train)
        rows.append(
            {
                "feature": c,
                **{k: _psi(p, dist(d[c].to_numpy(float), ww)) for k, (d, ww) in others.items()},
            }
        )
    for c in categorical:
        p = pd.Series(w_train, index=train[c].astype(str)).groupby(level=0).sum()
        p = p / p.sum()
        r = {"feature": c}
        for k, (d, ww) in others.items():
            q = pd.Series(ww, index=d[c].astype(str)).groupby(level=0).sum()
            q = q / q.sum()
            # Align categories before comparison so levels present in only
            # one split are still included in the drift estimate.
            idx = p.index.union(q.index)
            r[k] = _psi(
                p.reindex(idx, fill_value=0).to_numpy(), q.reindex(idx, fill_value=0).to_numpy()
            )
        rows.append(r)
    t = pd.DataFrame(rows).set_index("feature")
    t["max_psi"] = t.max(axis=1)
    t["flag"] = pd.cut(t["max_psi"], [-1, 0.1, 0.25, np.inf], labels=["stable", "moderate", "big"])
    return t.sort_values("max_psi", ascending=False)


# ==============================================================================
# Plotting
# ==============================================================================
def plot_pr(ax, curves: dict, y, w, title=""):
    """curves = {name: scores}. Draws PR curves with the prevalence line."""
    for name, s in curves.items():
        p, r, _ = precision_recall_curve(y, s, sample_weight=w)
        ap = average_precision_score(y, s, sample_weight=w)
        ax.plot(r, p, label=f"{name} (AP {ap:.4f})", lw=1.5)
    ax.axhline(
        prevalence(y, w), ls="--", c="grey", lw=1, label=f"prevalence {prevalence(y, w):.4%}"
    )
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_yscale("log")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
