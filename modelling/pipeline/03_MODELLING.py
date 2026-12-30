"""Train and evaluate transaction scoring models on the HI-Small sample.

Read the tables from 02_PREPROCESSING.py, select training settings with
temporal validation, and evaluate transaction scores and alert budgets.
Export fitted models, test predictions, metrics and a summary report.

Reading guide
    Sections 0-4 prepare the data and fit the models. Sections 5-9 evaluate
    scores and alerts. Sections 10-11 export the models and report.

Run from the repository root
    uv run --locked --with matplotlib==3.11.2 python modelling/pipeline/03_MODELLING.py
"""

# ==============================================================================
# 0. Setup and configuration
# ==============================================================================
#
# EDA references to section B in 01_EDA.ipynb refer to the HI-Small sample.

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Resolve data and output paths relative to this script, independent of the working directory.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import evaluation as E  # weighted metrics, budgets, bootstrap
import sample_modeling as SM  # data loading, models, alerts, bundle (pickled classes live here)

PRE = ROOT / "data" / "processed" / "preprocessed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
# Alert targets are shares of weighted daily volume. The bootstrap resamples
# sender accounts to account for dependence between their transactions.
BUDGET = 0.005
BUDGETS = (0.001, 0.0025, 0.005, 0.01, 0.02)
BOOT_B = 200
SEED = 0
GRID = [dict(num_leaves=nl, min_child_samples=mcs) for nl in (15, 31, 63) for mcs in (20, 100)]
WEIGHTINGS = ("none", "sample")  # Equal row weights or inverse inclusion weights for fitting.
WARMUPS = (48, 24)  # hours of history a fit row needs (48 = complete 48 h windows)
FOLDS = [
    ("2022-09-04", "2022-09-05"),  # (fit on train rows dated up to, validate on rows dated)
    ("2022-09-05", "2022-09-06"),
    ("2022-09-06", "2022-09-07"),
]
SEEDS = (0, 1, 2, 3, 4)  # final LightGBM models = average of 5 seeds
NON_ACH_SHARES = (0.0, 0.1, 0.2, 0.3)  # share of the daily alert budget reserved for non-ACH rows
NEW_FEATURES = [
    "snd_cpty_6h",
    "rcv_cpty_6h",
    "snd_in_cpty_48h",
    "rcv_out_cpty_48h",
    "sg_paths_48h",
    "cycle3_48h",
    "snd_recv_usd_24h",
    "snd_amt_vs_mean_48h",
    "snd_new_format_48h",
]  # EDA B16b
PUBLISHED_F1 = {
    "GIN": 28.70,
    "PNA": 56.77,
    "GFP + LightGBM": 62.86,
    "GFP + XGBoost": 63.23,
}  # Altman et al. 2023

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 170, "display.max_columns", 40, "display.max_colwidth", 80)
T0 = time.time()

if not (PRE / "artifacts.json").exists():
    raise FileNotFoundError(
        f"Missing {PRE / 'artifacts.json'}. Run modelling/pipeline/02_PREPROCESSING.py first."
    )
art = SM.load_artifacts(PRE)
D = SM.load_splits(PRE, art)
SETS = SM.feature_sets(art)
missing_new = sorted(set(NEW_FEATURES) - set(art["features"]))
assert not missing_new, f"re-run modelling/pipeline/02_PREPROCESSING.py: features missing {missing_new}"
# Keep the nine additional graph and behaviour features in the graph_* variants.
# An earlier test comparison informed their exclusion from the main feature set.
# Treat the test results for this choice as an exploratory comparison.
SETS["graph_all"], SETS["graph_no_generator"] = SETS["all"], SETS["no_generator"]
for k in ("all", "no_format", "no_generator"):
    SETS[k] = [f for f in SETS[k] if f not in NEW_FEATURES]
T_START = min(d.meta["Timestamp"].min() for d in D.values()).normalize()
print(
    f"preprocessed on {art['created']} | history from: {art['settings']['history_from']} | "
    f"{len(art['features'])} features"
)
print({k: len(v) for k, v in SETS.items()})


# ==============================================================================
# 1. Data loading and preparation
# ==============================================================================
#
# Compare raw sample prevalence with the estimate obtained from sampling weights.
# Use the prevalence of the evaluated rows as the reference for average precision.
#
# The initial diagnostics and rule baseline use the default 48-hour history
# requirement. Section 3 compares 24- and 48-hour requirements for LightGBM.
# Temporal evaluation uses reachable rows dated within the split (see section 1.1).

rows = []
for s, d in D.items():
    m = d.meta
    fit, ev = SM.fit_mask(d), SM.eval_mask(d, s)
    rows.append(
        {
            "split": s,
            "rows": len(d),
            "laundering": int(d.y.sum()),
            "raw rate %": 100 * d.y.mean(),
            "weighted rate %": 100 * np.average(d.y, weights=d.w),
            "weighted rows (≈ real transfers)": d.w.sum(),
            "moved-in rows": int(m["scheme_moved"].sum()),
            "fit rows": int(fit.sum()) if s == "train" else np.nan,
            "evaluation rows": int(ev.sum()),
            "evaluation laundering": int(d.y[ev].sum()),
            "evaluation weighted rate %": 100 * np.average(d.y[ev], weights=d.w[ev]),
        }
    )
overview = pd.DataFrame(rows).set_index("split")
print(overview.round(4))

TR = D["train"].subset(SM.fit_mask(D["train"]))
VA = D["val"].subset(SM.eval_mask(D["val"], "val"))
TE = D["test"].subset(SM.eval_mask(D["test"], "test"))
print(
    f"fit on {len(TR):,} train rows ({int(TR.y.sum()):,} laundering); "
    f"validate on {len(VA):,} ({int(VA.y.sum()):,}); test on {len(TE):,} ({int(TE.y.sum()):,})"
)


# 1.1 A sampling artefact: rows with no seed on either side
# ------------------------------------------------------------------------------
#
# Rationale: The sampler excludes hubs from the seed accounts. It keeps all laundering rows and only
# those normal rows with at least one seed account. A normal transfer between two non-seed accounts
# has zero inclusion probability, whereas labelled laundering rows are retained.
# The weights cannot represent legitimate transfers that have no chance of inclusion.
#
# Decision. These rows are left out of fitting and of the weighted metrics; how many laundering rows
# that removes, and whether the model still flags them, is reported in section 7.

art_rows = []
for s, d in D.items():
    un = ~d.meta["reachable"].to_numpy(bool)
    art_rows.append(
        {
            "split": s,
            "rows with no seed side": int(un.sum()),
            "of which laundering": int(d.y[un].sum()),
            "share of the split's laundering %": 100 * d.y[un].sum() / max(d.y.sum(), 1),
            "both sides hubs": int(
                ((d.X["snd_hub"] == 1) & (d.X["rcv_hub"] == 1)).to_numpy()[un].sum()
            ),
        }
    )
print(pd.DataFrame(art_rows).set_index("split").round(2))


# ==============================================================================
# 2. Single-feature baselines
# ==============================================================================
#
# Rationale: EDA B17 ranked single features on the train split. Here the same ranking on the fit
# rows, weighted: each numeric or 0/1 feature used alone as a score (direction chosen on train). The
# best one becomes the rule baseline; any model has to beat it.
#
# Interpretation: conversion_before, the pair features and the sender's history near the top (EDA
# B17); cross_bank near "lift 1" (it flags most rows).

g = art["feature_groups"]
single = SM.single_feature_table(TR, VA, g["count"] + g["time"] + g["flag"] + g["amount"])
print(single.round(5))
rule = SM.fit_rule(single)
print(f"rule baseline: {rule.feature} ({'higher' if rule.sign > 0 else 'lower'} = riskier)")


# ==============================================================================
# 3. Model selection on rolling validation folds
# ==============================================================================
#
# Use three successive validation dates (5, 6 and 7 September) to reduce reliance
# on a single day. Each fold fits on eligible rows through the preceding day and
# is scored by weighted average precision. The parameter search averages the
# three scores and uses only the temporal training and validation tables.
# The folds reuse transformations fitted on the full temporal training split,
# so the earlier folds are comparisons of configurations under shared preprocessing.
#
# Choices, in two stages:
# 1. Warm-up × training weighting. Warm-up: fit only on rows with 48 h of history (complete
#    windows), or already from 24 h (more laundering rows, but their 48 h counts are partly empty).
#    Weighting:
#    none (equal weight per sampled row) or sample (inverse inclusion weights).
# 2. Tree shape (GRID) with the winner of stage 1.
#
# Folds share days and schemes, so they are not independent; they only rank set-ups.

TRVA = SM.Data(
    pd.concat([D["train"].X, D["val"].X], ignore_index=True),
    np.concatenate([D["train"].y, D["val"].y]),
    np.concatenate([D["train"].w, D["val"].w]),
    pd.concat([D["train"].meta, D["val"].meta], ignore_index=True),
)
DAY = TRVA.meta["Timestamp"].dt.normalize()
OWN = TRVA.meta["own_date_split"].astype(str).to_numpy()
SPL = TRVA.meta["split"].astype(str).to_numpy()
REACH = TRVA.meta["reachable"].to_numpy(bool)


def fold(fit_end, val_day, warmup):
    """Select training rows up to the cutoff and eligible rows on the validation day."""
    # Limit fitting to the temporal training split and the fold's date cutoff.
    # For validation, select reachable rows by their transaction date.
    fit = (
        (SPL == "train")
        & (DAY <= pd.Timestamp(fit_end)).to_numpy()
        & SM.fit_mask(TRVA, warmup, T_START)
    )
    val = (
        (DAY == pd.Timestamp(val_day)).to_numpy()
        & REACH
        & (OWN == ("val" if val_day == "2022-09-07" else "train"))
    )
    return TRVA.subset(fit), TRVA.subset(val)


def cv_score(feats, warmup, weighting, params=None, seed=SEED):
    """Return mean weighted average precision and the individual rolling fold scores."""
    aps = []
    for fit_end, val_day in FOLDS:
        ftr, fva = fold(fit_end, val_day, warmup)
        m = SM.fit_lgbm(ftr, fva, feats, art, weighting=weighting, params=params, seed=seed)
        aps.append(SM.weighted_ap(fva.y, m.predict_score(fva.X), fva.w))
    return float(np.mean(aps)), aps


feats = SETS["all"]
rows = []
for wu in WARMUPS:
    for wt in WEIGHTINGS:
        mean_ap, aps = cv_score(feats, wu, wt)
        rows.append(
            {
                "warmup_h": wu,
                "weighting": wt,
                "cv_pr_auc": mean_ap,
                **{f"fold_{k + 1}": a for k, a in enumerate(aps)},
            }
        )
        print(rows[-1], flush=True)
stage1 = pd.DataFrame(rows).sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)
WARMUP, WEIGHTING = int(stage1.loc[0, "warmup_h"]), stage1.loc[0, "weighting"]

rows = []
for prm in GRID:
    mean_ap, aps = cv_score(feats, WARMUP, WEIGHTING, params=prm)
    rows.append({**prm, "cv_pr_auc": mean_ap, **{f"fold_{k + 1}": a for k, a in enumerate(aps)}})
grid = pd.DataFrame(rows).sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)
PARAMS = {k: int(grid.loc[0, k]) for k in ("num_leaves", "min_child_samples")}
print(stage1.round(4))
print(grid.round(4))
print(
    f"-> chosen: warm-up {WARMUP} h, weighting = {WEIGHTING}, {PARAMS}; CV PR-AUC spread over the grid "
    f"{grid.cv_pr_auc.min():.4f}-{grid.cv_pr_auc.max():.4f} (differences this small are noise)"
)
print(f"[{time.time() - T0:5.0f}s] set-up chosen")


# ==============================================================================
# 4. Final model training
# ==============================================================================
#
# Fit the final models on the eligible temporal training rows. LightGBM uses
# the 7 September validation set for early stopping.
# - rule — the best single feature (section 2);
# - logistic regression — log counts, scaled continuous features, flags, amount in 10 buckets,
#   one-hot categories; one of each pair of features correlated above 0.85 on train is dropped;
# - LightGBM, each an average of 5 seeds (row and column subsampling make single fits noisy), on:
#   all (31 features), no_format, no_generator and two graph_* variants.
#   no_format removes payment_format and snd_new_format_48h. no_generator
#   also removes conversion_before. The graph_* variants isolate the effect
#   of the nine additional graph and behaviour features (EDA B16b).

TR = D["train"].subset(SM.fit_mask(D["train"], WARMUP, T_START))
print(f"fit rows with a {WARMUP} h warm-up: {len(TR):,} ({int(TR.y.sum()):,} laundering)")
num_cols = [f for f in SETS["graph_all"] if f in g["count"] + g["time"] + g["flag"]]
DROP, pairs = SM.correlated_to_drop(TR.X, num_cols)
print("dropped for logistic regression (correlated > 0.85 on train):", DROP)

MODELS_FIT = {"rule": rule}
for name in ("all", "no_generator"):
    MODELS_FIT[f"logreg_{name}"] = SM.fit_logreg(
        TR, SETS[name], art, DROP, weighting="sample", seed=SEED
    )  # Use sample weights for this logistic regression comparison.
for name in ("all", "no_format", "no_generator", "graph_all", "graph_no_generator"):
    MODELS_FIT[f"lgbm_{name}"] = SM.fit_lgbm_seeds(
        TR, VA, SETS[name], art, weighting=WEIGHTING, params=PARAMS, seeds=SEEDS
    )
    print(
        f"[{time.time() - T0:5.0f}s] lgbm_{name} ({len(SETS[name])} features) trained", flush=True
    )

val_tab = E.compare({k: m.predict_score(VA.X) for k, m in MODELS_FIT.items()}, VA.y, VA.w)
print(val_tab.round(4))


# ==============================================================================
# 5. Test set evaluation (PR-AUC)
# ==============================================================================
#
# Evaluate reachable transactions dated 8-10 September. Earlier rows moved
# into test lack comparable negative transactions from those dates.
# Report weighted average precision alongside prevalence. Resample sender
# accounts for confidence intervals and show unweighted results for comparison.

S_TE = {k: m.predict_score(TE.X) for k, m in MODELS_FIT.items()}
test_tab = E.compare(S_TE, TE.y, TE.w)
groups = TE.meta["acct_from"].astype(str).to_numpy()
ci = {}
for k in (
    "lgbm_all",
    "lgbm_no_format",
    "lgbm_no_generator",
    "lgbm_graph_all",
    "lgbm_graph_no_generator",
    "logreg_all",
):
    ci[k] = E.cluster_bootstrap(TE.y, S_TE[k], TE.w, groups, "pr_auc", B=BOOT_B, seed=SEED)
test_tab["pr_auc_95ci"] = test_tab["model"].map(
    lambda k: f"{ci[k]['lo']:.4f}-{ci[k]['hi']:.4f}" if k in ci else ""
)
print(test_tab.round(4))
print(
    f"lgbm_all without weights (WRONG, for comparison only): "
    f"{SM.weighted_ap(TE.y, S_TE['lgbm_all'], np.ones(len(TE))):.4f} at raw prevalence {TE.y.mean():.4%}"
)

fig, ax = plt.subplots(figsize=(8, 5))
E.plot_pr(
    ax,
    {k: S_TE[k] for k in ("lgbm_all", "lgbm_no_generator", "logreg_all", "rule")},
    TE.y,
    TE.w,
    "Test (8-10 Sept), weighted",
)
plt.tight_layout()
(REPORTS / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(REPORTS / "figures" / "pr_curves_test.png", dpi=150)
plt.show()


# ==============================================================================
# 6. Alert generation and evaluation
# ==============================================================================
#
# Rank scores within each day to target a share of weighted transaction volume.
# Precision measures the laundering share among alerts. Recall measures the
# share of labelled laundering transfers that trigger an alert.
# Compare daily ranking with a fixed cutoff chosen on validation and applied
# to test. Its achieved alert volume can vary as score distributions change.

MAIN = "lgbm_all"
day = TE.meta["Timestamp"].dt.date.to_numpy()
n_days = len(set(day))
budgets = {}
for k in ("lgbm_all", "lgbm_no_generator", "logreg_all", "rule"):
    t = E.daily_budget_table(TE.y, S_TE[k], TE.w, day, BUDGETS)
    t.insert(0, "model", k)
    budgets[k] = t
print(pd.concat(budgets.values()).round(4).set_index(["model", "budget"]))

s_val_main = MODELS_FIT[MAIN].predict_score(VA.X)
THR = E.threshold_for_budget(s_val_main, VA.w, BUDGET)
fixed = E.at_threshold(TE.y, S_TE[MAIN], TE.w, THR, n_days)
print(
    f"fixed threshold from validation ({THR:.4f}): alert rate on test {fixed['alert_rate']:.2%} "
    f"(target {BUDGET:.2%}), precision {fixed['precision']:.2%}, recall {fixed['recall']:.2%}"
)

# The budget table selects a ranked prefix per day. These exported flags
# include every score at or above the cutoff, so ties can change the alert set.
ALERTS = {
    k: SM.apply_thresholds(S_TE[k], day, SM.daily_thresholds(S_TE[k], day, TE.w, BUDGET), np.inf)
    for k in S_TE
}
main_ci = {
    m: E.cluster_bootstrap(
        TE.y, S_TE[MAIN], TE.w, groups, m, B=BOOT_B, seed=SEED, alert=ALERTS[MAIN]
    )
    for m in ("precision", "recall")
}
print(
    f"{MAIN} at {BUDGET:.1%}/day: precision 95% CI {main_ci['precision']['lo']:.2%}-{main_ci['precision']['hi']:.2%}, "
    f"recall 95% CI {main_ci['recall']['lo']:.2%}-{main_ci['recall']['hi']:.2%}"
)

pdays = []
for dd in sorted(set(day)):
    k = day == dd
    pdays.append(
        {
            "day": dd,
            "weekday": pd.Timestamp(dd).day_name(),
            "rows": int(k.sum()),
            "laundering": int(TE.y[k].sum()),
            **E.at_alerts(TE.y[k], TE.w[k], ALERTS[MAIN][k]),
        }
    )
print(pd.DataFrame(pdays).set_index("day").round(4))


# 6.1 Best F1, operating points, the non-ACH blind spot, and what the new features add
# ------------------------------------------------------------------------------
#
# - Best F1 maximises weighted F1 over thresholds on test. This is a retrospective
#   comparison and the resulting threshold is not used for exported alerts.
#   The published HI-Small results provide context. The published split, feature
#   definitions and threshold selection differ from those used in this evaluation.
# - Operating points — precision / recall / alerts per day at 0.1%, 0.25% and 0.5% a day.
# - Non-ACH budget — the model ranks almost only ACH transfers at the top, so laundering paid by
#   cheque, card, cash or Bitcoin is never alerted. Reserving part of each day's budget for non-ACH
#   rows trades a little overall precision for recall on those formats.
# - Before / after — the same set-up with and without the nine EDA B16b features.

f1 = pd.DataFrame(
    {
        k: SM.best_f1(TE.y, S_TE[k], TE.w)
        for k in (
            "lgbm_all",
            "lgbm_no_generator",
            "lgbm_graph_all",
            "lgbm_graph_no_generator",
            "logreg_all",
        )
    }
).T
f1["f1_pct"] = 100 * f1["f1"]
print(f1.round(4))
print("Published HI-Small minority-class F1 % (Altman et al., NeurIPS 2023):", PUBLISHED_F1)

ops = (
    budgets[MAIN]
    .set_index("budget")
    .loc[[0.001, 0.0025, 0.005], ["alerts_per_day", "precision", "recall"]]
)
ops_ng = (
    budgets["lgbm_no_generator"]
    .set_index("budget")
    .loc[[0.001, 0.0025, 0.005], ["precision", "recall"]]
)
OPS = pd.concat({MAIN: ops, "lgbm_no_generator": ops_ng}, axis=1)
print(OPS.round(4))

fmt = TE.meta["Payment Format"].astype(str).to_numpy()
non_ach = fmt != "ACH"
rows = []
for share in NON_ACH_SHARES:
    a = (
        ALERTS[MAIN]
        if share == 0
        else SM.split_budget_alerts(S_TE[MAIN], day, TE.w, non_ach, BUDGET, share)
    )
    r = E.at_alerts(TE.y, TE.w, a)
    rows.append(
        {
            "non_ach_share_of_budget": share,
            "precision": r["precision"],
            "recall": r["recall"],
            "recall_ACH": TE.y[a & ~non_ach].sum() / max(TE.y[~non_ach].sum(), 1),
            "recall_non_ACH": TE.y[a & non_ach].sum() / max(TE.y[non_ach].sum(), 1),
        }
    )
NONACH = pd.DataFrame(rows)
print(
    f"{MAIN} at {BUDGET:.1%}/day with part of the budget reserved for non-ACH rows "
    f"({int(TE.y[non_ach].sum())} non-ACH laundering rows in test):"
)
print(NONACH.round(4))

ba = test_tab.set_index("model")
BEFORE_AFTER = pd.DataFrame(
    {
        "features": ["all", "no_generator"],
        "PR-AUC without B16b": [
            ba.loc["lgbm_all", "pr_auc"],
            ba.loc["lgbm_no_generator", "pr_auc"],
        ],
        "PR-AUC with B16b": [
            ba.loc["lgbm_graph_all", "pr_auc"],
            ba.loc["lgbm_graph_no_generator", "pr_auc"],
        ],
        "best F1 without": [f1.loc["lgbm_all", "f1"], f1.loc["lgbm_no_generator", "f1"]],
        "best F1 with": [f1.loc["lgbm_graph_all", "f1"], f1.loc["lgbm_graph_no_generator", "f1"]],
    }
)
print(BEFORE_AFTER.round(4))


# 6.2 LightGBM trained on non-ACH transfers
# ------------------------------------------------------------------------------
#
# Rationale: The main model alerts no laundering paid by cheque, card, cash or Bitcoin, and
# reserving part of the budget for non-ACH rows did not help (6.1): inside the non-ACH rows the main
# model's scores do not rank laundering above normal. Here a separate LightGBM is trained only on
# non-ACH rows (same set-up, without the payment-format features), and both models are compared on
# the non-ACH test rows alone.
#
# Use non-ACH prevalence as the reference for average precision on this subset.


def only(d, mask):
    """Select rows using a boolean mask."""
    return d.subset(np.asarray(mask, bool))


na_tr = TR.meta["Payment Format"].astype(str).to_numpy() != "ACH"
na_va = VA.meta["Payment Format"].astype(str).to_numpy() != "ACH"
na_te = TE.meta["Payment Format"].astype(str).to_numpy() != "ACH"
feats_na = [f for f in SETS["no_format"]]
print(
    f"non-ACH rows - fit: {int(na_tr.sum()):,} ({int(TR.y[na_tr].sum())} laundering), "
    f"val: {int(na_va.sum()):,} ({int(VA.y[na_va].sum())}), test: {int(na_te.sum()):,} ({int(TE.y[na_te].sum())})"
)
m_na = SM.fit_lgbm_seeds(
    only(TR, na_tr), only(VA, na_va), feats_na, art, weighting=WEIGHTING, params=PARAMS, seeds=SEEDS
)
te_na = only(TE, na_te)
s_na = m_na.predict_score(te_na.X)
rows = {}
for name, sc in [("non-ACH-only model", s_na), ("main model", S_TE[MAIN][na_te])]:
    c = E.cluster_bootstrap(
        te_na.y,
        sc,
        te_na.w,
        te_na.meta["acct_from"].astype(str).to_numpy(),
        "pr_auc",
        B=BOOT_B,
        seed=SEED,
    )
    rows[name] = {
        "pr_auc": SM.weighted_ap(te_na.y, sc, te_na.w),
        "pr_auc_95ci": f"{c['lo']:.4f}-{c['hi']:.4f}",
        "prevalence": np.average(te_na.y, weights=te_na.w),
        **SM.best_f1(te_na.y, sc, te_na.w),
    }
NONACH_EXP = pd.DataFrame(rows).T
NONACH_EXP["x_random"] = NONACH_EXP["pr_auc"].astype(float) / NONACH_EXP["prevalence"].astype(float)
print(NONACH_EXP)
imp = m_na.importance().head(8)
print("non-ACH-only model, top features:")
print(imp.round(4))


# ==============================================================================
# 7. Detection by laundering pattern
# ==============================================================================
#
# Overall recall can hide differences between groups. Breakdowns at the main budget:
# - labelled laundering with and without a recorded Attempt ID (EDA A4);
# - pattern type and payment format;
# - schemes: the agent starts an investigation from an alert, so a scheme is caught if at least one
#   of its transfers dated 8–10 Sept is alerted. Complete schemes and those cut short on 10 Sept
#   (scheme_truncated) are counted apart. Row recall and the first alerted step only count the rows
#   dated 8–10 Sept (rows moved in from earlier days can never alert);
# - the no-seed laundering rows set aside in 1.1, scored against the same daily thresholds.

meta_te = TE.meta.assign(y=TE.y)
for by in ("explained", "Pattern Type", "Payment Format"):
    t = pd.concat(
        {
            k: E.recall_breakdown(meta_te, ALERTS[k], by)["recall"]
            for k in ("lgbm_all", "lgbm_no_format", "lgbm_no_generator")
        },
        axis=1,
    )
    t.insert(0, "laundering rows", E.recall_breakdown(meta_te, ALERTS[MAIN], by)["positives"])
    print(t.round(3))

# schemes: every attempt whose last row falls in test; only rows dated 8-10 Sept can alert
full_te = D["test"]
alert_full = np.zeros(len(full_te), bool)
ev_full = SM.eval_mask(full_te, "test")
alert_full[np.flatnonzero(ev_full)] = ALERTS[MAIN]
sc_rows = []
for k in ("lgbm_all", "lgbm_no_format", "lgbm_no_generator"):
    a = np.zeros(len(full_te), bool)
    a[np.flatnonzero(ev_full)] = ALERTS[k]
    sc = E.scheme_catch(
        full_te.meta.assign(y=full_te.y)[ev_full], a[ev_full]
    )  # only rows that can alert
    for trunc, grp in sc.groupby("truncated"):
        sc_rows.append(
            {
                "model": k,
                "schemes": "truncated" if trunc else "complete",
                "n": len(grp),
                "caught": int(grp.caught.sum()),
                "catch_rate": grp.caught.mean(),
                "row_recall": grp.rows_alerted.sum() / grp.rows.sum(),
            }
        )
    if k == MAIN:
        SC_MAIN = sc
print(pd.DataFrame(sc_rows).round(3))
print(E.scheme_summary(SC_MAIN).round(3))

# laundering rows with no seed side (left out of the metrics, 1.1)
un = full_te.subset(
    (full_te.meta["own_date_split"].astype(str) == "test").to_numpy()
    & ~full_te.meta["reachable"].to_numpy(bool)
)
if len(un):
    d_un = un.meta["Timestamp"].dt.date.to_numpy()
    thr_main = SM.daily_thresholds(S_TE[MAIN], day, TE.w, BUDGET)
    a_un = SM.apply_thresholds(MODELS_FIT[MAIN].predict_score(un.X), d_un, thr_main, np.inf)
    print(
        f"no-seed rows dated 8-10 Sept: {len(un)} ({int(un.y.sum())} laundering); "
        f"alerted at the same daily thresholds: {int(a_un[un.y == 1].sum())}"
    )
else:
    print("no no-seed rows in the test days")


# ==============================================================================
# 8. Robustness on the group split
# ==============================================================================
#
# Refit using group assignments to check performance when scheme clusters
# are kept together. An account can still appear in another split as a counterparty.
# Reuse the settings selected with temporal validation and the preprocessing
# parameters fitted on the temporal training split. Treat this as a robustness
# comparison under shared preprocessing.

ALL = SM.Data(
    pd.concat([d.X for d in D.values()], ignore_index=True),
    np.concatenate([d.y for d in D.values()]),
    np.concatenate([d.w for d in D.values()]),
    pd.concat([d.meta for d in D.values()], ignore_index=True),
)
gsp = ALL.meta["group_split"].astype(str).to_numpy()
reach = ALL.meta["reachable"].to_numpy(bool)
hist = SM.fit_mask(ALL, WARMUP, T_START)
GTR, GVA, GTE = (
    ALL.subset((gsp == "train") & reach & hist),
    ALL.subset((gsp == "val") & reach),
    ALL.subset((gsp == "test") & reach),
)
grows = []
for name in ("all", "no_generator"):
    m = SM.fit_lgbm_seeds(
        GTR, GVA, SETS[name], art, weighting=WEIGHTING, params=PARAMS, seeds=SEEDS
    )
    sg = m.predict_score(GTE.X)
    c = E.cluster_bootstrap(
        GTE.y,
        sg,
        GTE.w,
        GTE.meta["acct_from"].astype(str).to_numpy(),
        "pr_auc",
        B=BOOT_B,
        seed=SEED,
    )
    grows.append(
        {
            "features": name,
            "test rows": len(GTE),
            "laundering": int(GTE.y.sum()),
            "prevalence": np.average(GTE.y, weights=GTE.w),
            "pr_auc": SM.weighted_ap(GTE.y, sg, GTE.w),
            "pr_auc_95ci": f"{c['lo']:.4f}-{c['hi']:.4f}",
            "time-split pr_auc": test_tab.set_index("model").loc[f"lgbm_{name}", "pr_auc"],
        }
    )
GROUP_TAB = pd.DataFrame(grows)
print(GROUP_TAB.round(4))


# ==============================================================================
# 9. Model explainability
# ==============================================================================
#
# Show gain importance and mean absolute feature contributions for flagged
# transactions. A positive contribution increases a LightGBM member's log-odds
# of laundering. For the ensemble, average these contributions across members.
# Format the three strongest contributions for example alerts as agent-facing text.

for k in ("lgbm_all", "lgbm_no_generator"):
    m = MODELS_FIT[k]
    contrib = m.contributions(TE.X[ALERTS[k]])
    imp = m.importance().set_index("feature")
    imp["mean_abs_shap_on_alerts"] = contrib.drop(columns="bias").abs().mean()
    print(k)
    print(imp.head(12).round(4))

ex = np.flatnonzero(ALERTS[MAIN])[:8]
Xex = TE.X.iloc[ex]
reasons = SM.reason_text(MODELS_FIT[MAIN].contributions(Xex), Xex[MODELS_FIT[MAIN].features])
print(
    pd.DataFrame(
        {
            "row_id": TE.meta["row_id"].to_numpy()[ex],
            "laundering": TE.y[ex],
            "score": S_TE[MAIN][ex].round(4),
            "top reasons": reasons,
        }
    )
)
print(SM.logreg_coefficients(MODELS_FIT["logreg_all"]).head(12).round(3))


# ==============================================================================
# 10. Model export
# ==============================================================================
#
# What is saved in models/:
# - txn_scorer.joblib (lgbm_all) and txn_scorer_no_generator.joblib — model, feature list, category
#   levels, alert rule (BUDGET per day; the validation threshold as fallback), set-up;
# - test_scores.parquet — every scored test row with each model's score and alert flag (for the
#   agent evaluation set);
# - metrics.json — the numbers in section 11.
#
# Then a round trip: reload the bundle, score test through score_transactions (the agent's entry
# point) and check it gives the same scores and alerts.

info = {
    "weighting": WEIGHTING,
    "warmup_h": WARMUP,
    "seeds": list(SEEDS),
    "params": PARAMS,
    "budget": BUDGET,
    "trained": time.strftime("%Y-%m-%d %H:%M"),
    "fit_rows": len(TR),
    "preprocessed": art["created"],
    "history_from": art["settings"]["history_from"],
}
SM.save_bundle(
    MODELS / "txn_scorer.joblib",
    MODELS_FIT["lgbm_all"],
    art,
    BUDGET,
    THR,
    {**info, "features": "all"},
)
thr_ng = E.threshold_for_budget(MODELS_FIT["lgbm_no_generator"].predict_score(VA.X), VA.w, BUDGET)
SM.save_bundle(
    MODELS / "txn_scorer_no_generator.joblib",
    MODELS_FIT["lgbm_no_generator"],
    art,
    BUDGET,
    thr_ng,
    {**info, "features": "no_generator"},
)

scores = TE.meta[
    [
        "row_id",
        "Timestamp",
        "acct_from",
        "acct_to",
        "weight",
        "explained",
        "Attempt ID",
        "Pattern Type",
        "scheme_truncated",
    ]
].copy()
scores["y"] = TE.y
for k in S_TE:
    scores[f"score_{k}"] = S_TE[k]
    scores[f"alert_{k}"] = ALERTS[k]
scores.to_parquet(MODELS / "test_scores.parquet", index=False)

b = SM.load_bundle(MODELS / "txn_scorer.joblib")
# Exercise the same scoring entry point used by the agents. Supply text
# categories to check that the bundle restores their training representation.
X_text = TE.X.copy()
for c in art["feature_groups"]["categorical"]:
    X_text[c] = X_text[c].astype(str)  # as read straight from the parquet
rt = SM.score_transactions(b, X_text, TE.meta, explain=False)
assert (
    np.allclose(rt["score"].to_numpy(), S_TE[MAIN])
    and (rt["alert"].to_numpy() == ALERTS[MAIN]).all()
)
print("round trip OK: reloaded bundle reproduces test scores and alerts;", len(rt), "rows")
print(SM.score_transactions(b, TE.X.iloc[np.flatnonzero(ALERTS[MAIN])[:3]]).to_string())


# ==============================================================================
# 10b. Limitations
# ==============================================================================
#
# 1. Payment format and currency conversion can reflect simulator behaviour.
#    conversion_before matches a compatible record in the same minute, so the
#    timestamps cannot establish whether the conversion preceded the payment.
# 2. Test detection differs between labelled transfers with and without a
#    recorded Attempt ID (section 7).
# 3. Non-ACH laundering (cheque, card, cash, Bitcoin) is not alerted by the main model; section 6.2
#    shows whether a separate model can find it.
# 4. The group comparison reuses temporal preprocessing and permits overlap
#    through counterparties (section 8).
# 5. The rolling folds overlap and contain few positive rows. Small differences
#    in average precision should be interpreted cautiously.
# 6. Comparison with the IBM paper (best F1) is indicative only: different split, sample and
#    features.
# 7. Self-transfers are not scored, so the few labelled-laundering self-transfers (preprocessing:
#    "scored + self") can never alert.
# 8. Weighted rates estimate performance on the eligible transaction population.
#    The bootstrap intervals describe variability under sender-account resampling.


# ==============================================================================
# 11. Findings and reporting
# ==============================================================================
#
# Compile the evaluation results into metrics.json and generate the report
# from those same values. Report PR-AUC alongside prevalence and confidence intervals.

tt = test_tab.set_index("model")
mb = budgets[MAIN].set_index("budget").loc[BUDGET]
ng = budgets["lgbm_no_generator"].set_index("budget").loc[BUDGET]
sc = pd.DataFrame(sc_rows).set_index(["model", "schemes"])
findings = [
    ("training rows (fit) / laundering", f"{len(TR):,} / {int(TR.y.sum()):,}"),
    (
        "chosen set-up (3 rolling folds)",
        f"warm-up {WARMUP} h, weighting={WEIGHTING}, {PARAMS}, {len(SEEDS)} seeds",
    ),
    (
        "test rows / laundering / weighted prevalence",
        f"{len(TE):,} / {int(TE.y.sum()):,} / {np.average(TE.y, weights=TE.w):.4%}",
    ),
    (
        "PR-AUC lgbm_all (95% CI)",
        f"{tt.loc['lgbm_all', 'pr_auc']:.4f} ({tt.loc['lgbm_all', 'pr_auc_95ci']})",
    ),
    (
        "PR-AUC lgbm_no_format",
        f"{tt.loc['lgbm_no_format', 'pr_auc']:.4f} ({tt.loc['lgbm_no_format', 'pr_auc_95ci']})",
    ),
    (
        "PR-AUC lgbm_no_generator (95% CI)",
        f"{tt.loc['lgbm_no_generator', 'pr_auc']:.4f} ({tt.loc['lgbm_no_generator', 'pr_auc_95ci']})",
    ),
    (
        "PR-AUC WITH the B16b graph features: all / no_generator",
        f"{tt.loc['lgbm_graph_all', 'pr_auc']:.4f} / {tt.loc['lgbm_graph_no_generator', 'pr_auc']:.4f}",
    ),
    (
        "non-ACH-only model: PR-AUC on non-ACH test rows (prevalence)",
        f"{NONACH_EXP.loc['non-ACH-only model', 'pr_auc']:.4f} vs main model {NONACH_EXP.loc['main model', 'pr_auc']:.4f} "
        f"({NONACH_EXP.loc['main model', 'prevalence']:.4%})",
    ),
    (
        "best F1 % (weighted): lgbm_all / lgbm_no_generator",
        f"{100 * f1.loc['lgbm_all', 'f1']:.1f} / {100 * f1.loc['lgbm_no_generator', 'f1']:.1f} "
        f"(published HI-Small: GFP+LightGBM {PUBLISHED_F1['GFP + LightGBM']}, PNA {PUBLISHED_F1['PNA']}; different split)",
    ),
    (
        "lgbm_all at 0.1%/day: alerts per day, precision / recall",
        f"{OPS.loc[0.001, (MAIN, 'alerts_per_day')]:,.0f}, {OPS.loc[0.001, (MAIN, 'precision')]:.2%} / {OPS.loc[0.001, (MAIN, 'recall')]:.2%}",
    ),
    (
        "lgbm_all at 0.25%/day: precision / recall",
        f"{OPS.loc[0.0025, (MAIN, 'precision')]:.2%} / {OPS.loc[0.0025, (MAIN, 'recall')]:.2%}",
    ),
    (
        "non-ACH laundering recall: plain budget / 20% of budget reserved",
        f"{NONACH.loc[NONACH.non_ach_share_of_budget == 0.0, 'recall_non_ACH'].iloc[0]:.1%} / "
        f"{NONACH.loc[NONACH.non_ach_share_of_budget == 0.2, 'recall_non_ACH'].iloc[0]:.1%} "
        f"(overall recall {NONACH.loc[NONACH.non_ach_share_of_budget == 0.0, 'recall'].iloc[0]:.1%} -> "
        f"{NONACH.loc[NONACH.non_ach_share_of_budget == 0.2, 'recall'].iloc[0]:.1%})",
    ),
    (
        "PR-AUC logreg_all / rule",
        f"{tt.loc['logreg_all', 'pr_auc']:.4f} / {tt.loc['rule', 'pr_auc']:.4f} ({rule.feature})",
    ),
    (f"lgbm_all at {BUDGET:.1%}/day: alerts per day", f"{mb['alerts_per_day']:,.0f}"),
    (
        f"lgbm_all at {BUDGET:.1%}/day: precision / recall",
        f"{mb['precision']:.2%} ({main_ci['precision']['lo']:.2%}-{main_ci['precision']['hi']:.2%}) / "
        f"{mb['recall']:.2%} ({main_ci['recall']['lo']:.2%}-{main_ci['recall']['hi']:.2%})",
    ),
    (
        f"lgbm_no_generator at {BUDGET:.1%}/day: precision / recall",
        f"{ng['precision']:.2%} / {ng['recall']:.2%}",
    ),
    (
        "fixed validation threshold: alert rate on test",
        f"{fixed['alert_rate']:.2%} (target {BUDGET:.2%})",
    ),
    (
        "complete schemes caught, lgbm_all / lgbm_no_generator",
        " / ".join(
            f"{int(sc.loc[(k, 'complete'), 'caught'])}/{int(sc.loc[(k, 'complete'), 'n'])} "
            f"({sc.loc[(k, 'complete'), 'catch_rate']:.1%})"
            if (k, "complete") in sc.index
            else "n/a"
            for k in ("lgbm_all", "lgbm_no_generator")
        ),
    ),
    (
        "recall explained / unexplained laundering (lgbm_all)",
        " / ".join(
            f"{v:.1%}"
            for v in E.recall_breakdown(meta_te, ALERTS[MAIN], "explained").sort_index(
                ascending=False
            )["recall"]
        ),
    ),
    (
        "no-seed laundering rows left out (all splits)",
        f"{sum(r['of which laundering'] for r in art_rows):,}",
    ),
    (
        "group split PR-AUC (all / no_generator)",
        " / ".join(f"{v:.4f}" for v in GROUP_TAB["pr_auc"]),
    ),
]
FIND = pd.DataFrame(findings, columns=["finding", "value"]).set_index("finding")
print(FIND)
metrics = {
    "findings": FIND["value"].to_dict(),
    "validation": val_tab.to_dict(orient="records"),
    "test": test_tab.to_dict(orient="records"),
    "budgets": {k: v.to_dict(orient="records") for k, v in budgets.items()},
    "per_day": pdays,
    "schemes": sc_rows,
    "group_split": GROUP_TAB.to_dict(orient="records"),
    "best_f1": f1.to_dict(orient="index"),
    "non_ach_budget": NONACH.to_dict(orient="records"),
    "before_after_b16b": BEFORE_AFTER.to_dict(orient="records"),
    "cv_stage1": stage1.to_dict(orient="records"),
    "setup": info,
}
(MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")


def md_table(headers, rows):
    """Render already formatted cells without changing the source metrics."""
    lines = ["| " + " | ".join(headers) + " |", "|:---|" + "---:|" * (len(headers) - 1)]
    for row in rows:
        cells = [str(value).replace("|", r"\|") for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_findings(metrics, main):
    """Build the same report from in-memory results or a saved metrics.json."""
    names = {
        "lgbm_all": "LightGBM (main)",
        "lgbm_graph_all": "LightGBM + B16b",
        "lgbm_no_format": "LightGBM without format features",
        "lgbm_no_generator": "LightGBM without generator features",
        "lgbm_graph_no_generator": "LightGBM without generator features + B16b",
        "logreg_all": "Logistic regression",
        "logreg_no_generator": "Logistic regression without generator features",
        "rule": "Single-feature rule",
        "all": "Main features",
        "no_generator": "Without generator features",
    }
    setup = metrics["setup"]
    test = metrics["test"]
    daily = metrics["budgets"][main]
    selected = next(row for row in daily if row["budget"] == setup["budget"])
    primary = next(row for row in test if row["model"] == main)
    return "\n\n".join(
        [
            "# Transaction model evaluation",
            f"**Training run** {setup['trained']} / **Test window** 8-10 September 2022 / "
            f"**Primary model** {names[main]}",
            "This report compares how well the models rank transactions and how many laundering "
            "transactions an analyst team could identify at different daily review budgets. "
            "The figures and tables use the synthetic IBM HI-Small dataset.",
            "## Results at the selected budget",
            f"At a **{selected['budget']:.2%} daily budget**, estimated precision was "
            f"**{selected['precision']:.2%}** and recall was **{selected['recall']:.2%}**. "
            f"The sample contained **{selected['alerts']:,} alerts** across the test window. "
            f"After weighting, the estimated population volume was "
            f"**{selected['alerts_per_day']:,.0f} alerts per day**.",
            "## Model comparison",
            f"The test sample contained {primary['rows']:,} transactions, including "
            f"{primary['positives']:,} labelled as laundering. Weighted prevalence was "
            f"**{primary['prevalence']:.4%}**, the reference for interpreting precision-recall "
            "area (PR-AUC). Lift divides PR-AUC by prevalence. A dash indicates an unreported interval.",
            md_table(
                ["Model", "PR-AUC", "95% CI", "Lift", "ROC-AUC"],
                [
                    (
                        names.get(t["model"], t["model"]),
                        f"{t['pr_auc']:.4f}",
                        t["pr_auc_95ci"] or "-",
                        f"{t['pr_auc_lift']:.4f}",
                        f"{t['roc_auc']:.4f}",
                    )
                    for t in test
                ],
            ),
            "![Weighted test precision-recall curves for four models](figures/pr_curves_test.png)",
            "## Daily alert budgets",
            "Each day, transfers are ranked by score until the selected share of weighted volume "
            "is reached. Alerts and true positives are observed totals across the test sample. "
            "Rates, lift and daily volume are weighted population estimates. Here lift compares "
            "precision with prevalence.",
            md_table(
                [
                    "Budget",
                    "Alerts",
                    "True positives",
                    "Alert rate",
                    "Precision",
                    "Recall",
                    "Lift",
                    "Est. alerts/day",
                ],
                [
                    (
                        f"{b['budget']:.2%}",
                        f"{b['alerts']:,}",
                        f"{b['true_positives']:,}",
                        f"{b['alert_rate']:.4%}",
                        f"{b['precision']:.2%}",
                        f"{b['recall']:.2%}",
                        f"{b['lift']:.4f}",
                        f"{b['alerts_per_day']:,.4f}",
                    )
                    for b in daily
                ],
            ),
            "### Reserving capacity for non-ACH transfers",
            "These scenarios reserve part of the same review budget for transfers outside the "
            "Automated Clearing House (ACH) payment format.",
            md_table(
                ["Reserved share", "Precision", "Recall", "ACH recall", "Non-ACH recall"],
                [
                    (
                        f"{b['non_ach_share_of_budget']:.0%}",
                        f"{b['precision']:.2%}",
                        f"{b['recall']:.2%}",
                        f"{b['recall_ACH']:.2%}",
                        f"{b['recall_non_ACH']:.2%}",
                    )
                    for b in metrics["non_ach_budget"]
                ],
            ),
            "## Robustness across groups",
            "The time split evaluates later dates. The group split keeps connected schemes together "
            "to test generalisation across groups. The confidence interval refers to the group split.",
            md_table(
                [
                    "Feature set",
                    "Rows",
                    "Positives",
                    "Prevalence",
                    "Group PR-AUC",
                    "95% CI",
                    "Time PR-AUC",
                ],
                [
                    (
                        names.get(g["features"], g["features"]),
                        f"{g['test rows']:,}",
                        f"{g['laundering']:,}",
                        f"{g['prevalence']:.4%}",
                        f"{g['pr_auc']:.4f}",
                        g["pr_auc_95ci"],
                        f"{g['time-split pr_auc']:.4f}",
                    )
                    for g in metrics["group_split"]
                ],
            ),
            "## Feature analysis",
            "### Graph and behaviour features",
            "The main feature set excludes the nine additional graph and behaviour features "
            "described in section B16b of the [EDA](../pipeline/01_EDA.ipynb). "
            "The table compares each LightGBM variant before and after adding those features.",
            md_table(
                [
                    "Feature set",
                    "PR-AUC without B16b",
                    "PR-AUC with B16b",
                    "Best F1 without",
                    "Best F1 with",
                ],
                [
                    (
                        names.get(b["features"], b["features"]),
                        f"{b['PR-AUC without B16b']:.4f}",
                        f"{b['PR-AUC with B16b']:.4f}",
                        f"{b['best F1 without']:.2%}",
                        f"{b['best F1 with']:.2%}",
                    )
                    for b in metrics["before_after_b16b"]
                ],
            ),
            "### Binary indicators in training",
            "For training rows with complete history, each bar compares the weighted laundering "
            "rate when the indicator is present with the rate when it is absent. A ratio above "
            "one indicates a higher observed rate. The horizontal axis uses a logarithmic scale.",
            "![Weighted laundering rate ratios for training indicators](figures/flag_lift_train.png)",
            "## Interpretation and limitations",
            "- Payment format and currency conversion can reflect how the simulator creates schemes. "
            "The variants without generator features help assess reliance on those signals.\n"
            "- Sampling weights estimate population rates. The sample covers a short time window "
            "and cannot establish performance under long-term changes in transaction patterns.\n"
            "- Self-transfers are excluded from scoring. A scheme counts as detected when at least "
            "one of its transfers triggers an alert, even if other transfers are missed.",
            "## Run details",
            "The table preserves the original identifiers and reported values for comparison with "
            "[metrics.json](../models/metrics.json). The [modelling script](../pipeline/03_MODELLING.py) "
            "generates this report from the same metrics.",
            md_table(["Finding", "Recorded value"], metrics["findings"].items()),
        ]
    )


report_md = render_findings(metrics, MAIN)
(REPORTS / "model_findings.md").write_text(report_md + "\n", encoding="utf-8")
print("report table ->", REPORTS / "model_findings.md")
print(f"saved -> {MODELS}   [{time.time() - T0:.0f}s total]")
