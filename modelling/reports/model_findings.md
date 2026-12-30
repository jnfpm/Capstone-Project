# Transaction model evaluation

**Training run** 2026-12-30 12:36 / **Test window** 8-10 September 2022 / **Primary model** LightGBM (main)

This report compares how well the models rank transactions and how many laundering transactions an analyst team could identify at different daily review budgets. The figures and tables use the synthetic IBM HI-Small dataset.

## Results at the selected budget

At a **0.50% daily budget**, estimated precision was **14.83%** and recall was **65.24%**. The sample contained **2,024 alerts** across the test window. After weighting, the estimated population volume was **2,189 alerts per day**.

## Model comparison

The test sample contained 205,317 transactions, including 1,493 labelled as laundering. Weighted prevalence was **0.1139%**, the reference for interpreting precision-recall area (PR-AUC). Lift divides PR-AUC by prevalence. A dash indicates an unreported interval.

| Model | PR-AUC | 95% CI | Lift | ROC-AUC |
|:---|---:|---:|---:|---:|
| LightGBM (main) | 0.5482 | 0.4660-0.6070 | 481.4910 | 0.9855 |
| LightGBM + B16b | 0.5321 | 0.4546-0.5884 | 467.3677 | 0.9855 |
| LightGBM without format features | 0.4254 | 0.3626-0.4750 | 373.6058 | 0.9722 |
| LightGBM without generator features | 0.3674 | 0.3109-0.4162 | 322.6664 | 0.9721 |
| LightGBM without generator features + B16b | 0.3651 | 0.3075-0.4145 | 320.6675 | 0.9732 |
| Logistic regression | 0.1838 | 0.1424-0.2268 | 161.4044 | 0.9783 |
| Logistic regression without generator features | 0.0252 | - | 22.1203 | 0.9492 |
| Single-feature rule | 0.0137 | - | 12.0299 | 0.7329 |

![Weighted test precision-recall curves for four models](figures/pr_curves_test.png)

## Daily alert budgets

Each day, transfers are ranked by score until the selected share of weighted volume is reached. Alerts and true positives are observed totals across the test sample. Rates, lift and daily volume are weighted population estimates. Here lift compares precision with prevalence.

| Budget | Alerts | True positives | Alert rate | Precision | Recall | Lift | Est. alerts/day |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 0.10% | 852 | 731 | 0.1004% | 55.52% | 48.96% | 487.5996 | 438.9075 |
| 0.25% | 1,311 | 865 | 0.2507% | 26.31% | 57.94% | 231.0804 | 1,095.9024 |
| 0.50% | 2,024 | 974 | 0.5008% | 14.83% | 65.24% | 130.2763 | 2,188.8330 |
| 1.00% | 3,350 | 1,097 | 1.0012% | 8.36% | 73.48% | 73.3874 | 4,376.2697 |
| 2.00% | 5,926 | 1,218 | 2.0013% | 4.64% | 81.58% | 40.7634 | 8,747.7415 |

### Reserving capacity for non-ACH transfers

These scenarios reserve part of the same review budget for transfers outside the Automated Clearing House (ACH) payment format.

| Reserved share | Precision | Recall | ACH recall | Non-ACH recall |
|:---|---:|---:|---:|---:|
| 0% | 14.83% | 65.24% | 75.10% | 0.00% |
| 10% | 14.63% | 64.03% | 73.40% | 2.04% |
| 20% | 14.36% | 62.76% | 71.78% | 3.06% |
| 30% | 14.19% | 61.96% | 70.62% | 4.59% |

## Robustness across groups

The time split evaluates later dates. The group split keeps connected schemes together to test generalisation across groups. The confidence interval refers to the group split.

| Feature set | Rows | Positives | Prevalence | Group PR-AUC | 95% CI | Time PR-AUC |
|:---|---:|---:|---:|---:|---:|---:|
| Main features | 99,489 | 683 | 0.1062% | 0.4535 | 0.3613-0.5413 | 0.5482 |
| Without generator features | 99,489 | 683 | 0.1062% | 0.2659 | 0.2045-0.3293 | 0.3674 |

## Feature analysis

### Graph and behaviour features

The main feature set excludes the nine additional graph and behaviour features described in section B16b of the [EDA](../pipeline/01_EDA.ipynb). The table compares each LightGBM variant before and after adding those features.

| Feature set | PR-AUC without B16b | PR-AUC with B16b | Best F1 without | Best F1 with |
|:---|---:|---:|---:|---:|
| Main features | 0.5482 | 0.5321 | 59.39% | 57.64% |
| Without generator features | 0.3674 | 0.3651 | 43.30% | 42.51% |

### Binary indicators in training

For training rows with complete history, each bar compares the weighted laundering rate when the indicator is present with the rate when it is absent. A ratio above one indicates a higher observed rate. The horizontal axis uses a logarithmic scale.

![Weighted laundering rate ratios for training indicators](figures/flag_lift_train.png)

## Interpretation and limitations

- Payment format and currency conversion can reflect how the simulator creates schemes. The variants without generator features help assess reliance on those signals.
- Sampling weights estimate population rates. The sample covers a short time window and cannot establish performance under long-term changes in transaction patterns.
- Self-transfers are excluded from scoring. A scheme counts as detected when at least one of its transfers triggers an alert, even if other transfers are missed.

## Run details

The table preserves the original identifiers and reported values for comparison with [metrics.json](../models/metrics.json). The [modelling script](../pipeline/03_MODELLING.py) generates this report from the same metrics.

| Finding | Recorded value |
|:---|---:|
| training rows (fit) / laundering | 325,015 / 1,672 |
| chosen set-up (3 rolling folds) | warm-up 24 h, weighting=sample, {'num_leaves': 15, 'min_child_samples': 20}, 5 seeds |
| test rows / laundering / weighted prevalence | 205,317 / 1,493 / 0.1139% |
| PR-AUC lgbm_all (95% CI) | 0.5482 (0.4660-0.6070) |
| PR-AUC lgbm_no_format | 0.4254 (0.3626-0.4750) |
| PR-AUC lgbm_no_generator (95% CI) | 0.3674 (0.3109-0.4162) |
| PR-AUC WITH the B16b graph features: all / no_generator | 0.5321 / 0.3651 |
| non-ACH-only model: PR-AUC on non-ACH test rows (prevalence) | 0.0019 vs main model 0.0022 (0.0169%) |
| best F1 % (weighted): lgbm_all / lgbm_no_generator | 59.4 / 43.3 (published HI-Small: GFP+LightGBM 62.86, PNA 56.77; different split) |
| lgbm_all at 0.1%/day: alerts per day, precision / recall | 439, 55.52% / 48.96% |
| lgbm_all at 0.25%/day: precision / recall | 26.31% / 57.94% |
| non-ACH laundering recall: plain budget / 20% of budget reserved | 0.0% / 3.1% (overall recall 65.2% -> 62.8%) |
| PR-AUC logreg_all / rule | 0.1838 / 0.0137 (cycle3_48h) |
| lgbm_all at 0.5%/day: alerts per day | 2,189 |
| lgbm_all at 0.5%/day: precision / recall | 14.83% (13.21%-16.53%) / 65.24% (56.37%-72.81%) |
| lgbm_no_generator at 0.5%/day: precision / recall | 11.64% / 51.17% |
| fixed validation threshold: alert rate on test | 0.77% (target 0.50%) |
| complete schemes caught, lgbm_all / lgbm_no_generator | 106/107 (99.1%) / 100/107 (93.5%) |
| recall explained / unexplained laundering (lgbm_all) | 94.2% / 19.9% |
| no-seed laundering rows left out (all splits) | 0 |
| group split PR-AUC (all / no_generator) | 0.4535 / 0.2659 |
