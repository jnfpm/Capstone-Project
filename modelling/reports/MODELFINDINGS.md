# Transaction model evaluation

Training run 2026-12-08 20:31. Test window 8–10 September 2022. Main model: LightGBM. All figures use the synthetic IBM HI-Small dataset, and rates are weighted estimates for the whole population.

## Main result

At a **0.50% daily budget**, the main model has a precision of **14.83%** and a recall of **65.24%**: 2,024 alerts in the test sample, about 2,189 per day in the population.

## Model comparison

The test sample has 205,317 transactions, 1,493 of them laundering (weighted prevalence 0.1139%, the PR-AUC of a random ranking).

| Model | PR-AUC | 95% CI | ROC-AUC |
|:---|---:|---:|---:|
| LightGBM (main) | 0.5482 | 0.4660-0.6070 | 0.9855 |
| LightGBM + B16b | 0.5321 | 0.4546-0.5884 | 0.9855 |
| LightGBM without format features | 0.4254 | 0.3626-0.4750 | 0.9722 |
| LightGBM without generator features | 0.3674 | 0.3109-0.4162 | 0.9721 |
| LightGBM without generator features + B16b | 0.3651 | 0.3075-0.4145 | 0.9732 |
| Logistic regression | 0.1810 | 0.1405-0.2242 | 0.9784 |
| Logistic regression without generator features | 0.0251 | - | 0.9492 |
| Single-feature rule | 0.0137 | - | 0.7329 |

![Weighted test precision-recall curves for four models](figures/pr_curves_test.png)

## Daily alert budgets

Each day, transfers are ranked by score until the budget's share of volume is reached. Alerts and true positives are counts in the test sample.

| Budget | Alerts | True positives | Precision | Recall | Alerts per day |
|:---|---:|---:|---:|---:|---:|
| 0.10% | 852 | 731 | 55.52% | 48.96% | 439 |
| 0.25% | 1,311 | 865 | 26.31% | 57.94% | 1,096 |
| 0.50% | 2,024 | 974 | 14.83% | 65.24% | 2,189 |
| 1.00% | 3,350 | 1,097 | 8.36% | 73.48% | 4,376 |
| 2.00% | 5,926 | 1,218 | 4.64% | 81.58% | 8,748 |

## Other checks

**Non-ACH transfers.** The main budget catches 0.00% of laundering outside ACH. Reserving 20% of the budget for them raises this to 3.06% and lowers overall recall from 65.24% to 62.76%.

**Robustness.** A split that keeps connected schemes together (99,489 test rows, 683 laundering) gives a PR-AUC of 0.4535 (0.3613-0.5413), against 0.5482 on the time split. Without generator features it is 0.2659 against 0.3674.

**Graph features.** The nine graph and behaviour features of section B16b of the [EDA](../pipeline/01_EDA.ipynb) lower the PR-AUC (0.5482 to 0.5321), so the main model leaves them out.

**Indicators.** For training rows with complete history, each bar compares the laundering rate with and without a binary indicator (logarithmic scale).

![Weighted laundering rate ratios for training indicators](figures/flag_lift_train.png)

## Run details

| Finding | Value |
|:---|---:|
| training rows (fit) / laundering | 325,015 / 1,672 |
| chosen set-up (3 rolling folds) | warm-up 24 h, weighting=sample, {'num_leaves': 15, 'min_child_samples': 20}, 5 seeds |
| lgbm_all at 0.5%/day: precision / recall | 14.83% (13.21%-16.53%) / 65.24% (56.37%-72.81%) |
| fixed validation threshold: alert rate on test | 0.77% (target 0.50%) |
| complete schemes caught, lgbm_all / lgbm_no_generator | 106/107 (99.1%) / 100/107 (93.5%) |
| recall explained / unexplained laundering (lgbm_all) | 94.2% / 19.9% |
| best F1 % (weighted): lgbm_all / lgbm_no_generator | 59.4 / 43.3 (published HI-Small: GFP+LightGBM 62.86, PNA 56.77, on a different split) |
| non-ACH-only model: PR-AUC on non-ACH test rows (prevalence) | 0.0019 vs main model 0.0022 (0.0169%) |
| no-seed laundering rows left out (all splits) | 0 |

## Limitations

Payment format and currency conversion can reflect how the simulator builds schemes, which the models without generator features help measure. The test covers three days, so it cannot show how the model behaves when patterns change. Self-transfers are not scored, and a scheme counts as caught when at least one of its transfers is flagged.

The [modelling script](../pipeline/03_MODELLING.py) writes this report from [metrics.json](../models/metrics.json).
