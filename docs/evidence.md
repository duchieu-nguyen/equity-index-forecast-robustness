# Evidence map

Paths below are relative to [evidence](../evidence/). Historical CSV numbers are pipeline identifiers. Map by topic and article label. Some manuscript tables combine several files. No scripts overwrite the paper.

| Article material | Primary files or directories |
|---|---|
| 1–2, A1–A4 | ../replication/configs/training/production.yaml, training/configurations, baseline/appendix |
| 3–4 | baseline/reference/reference_accuracy.csv, baseline/multiseed/seed_summary.csv, baseline/reference/reference_excess_da.csv |
| 5–10 | baseline/reference, baseline/tables, baseline/multiseed |
| 11, E1–E4 | economic/portfolios, economic/cash_and_dividends, tables/econ_*.tex, tables/cash_dividends.tex |
| 12–14, A5 | sensitivity/comparison.csv, sensitivity/svr_tolerance, tables/15.tex |
| 15–16, C1–C4 | sensitivity/annual_refits, baseline/benchmarks, baseline/appendix, ../replication/configs/evaluation |
| 17 | inference/mcs_block_sensitivity.csv, inference/ranking_simultaneous_bounds.csv |
| 18 | extensions/reselection_vs_baseline.csv, extensions/russell_vs_sp500.csv |
| 19 | tables/inference.tex, sensitivity/comparison.csv, sensitivity/annual_refits |
| B1–B4 | training/audit, tables/patience.tex |
| B5–B6 | extensions/sp500_reselection/candidates.json, training/audit/training_budget.csv, training/neural_budget.csv |
| D1–D14 | baseline/benchmarks, baseline/multiseed, baseline/ablation, baseline/robustness, tables |
| F1 | inference/multi_seed_h2.csv and multi_seed_h3.csv |
| F2 | inference/delta_cer_holm.csv |
| F3 | inference/xgboost_direct_difference_test.csv and xgboost_direct_bootstrap.csv |
| F4 | extensions/russell2000/russell_regimes.csv and extensions/russell2000/h2_h3.csv |
| Figures | In figures/, main figures 1–6 use 1.pdf, 2.pdf, 3.pdf, 4.pdf, 7.pdf and seed_refit.pdf. Figures D1 and D2 use B1.pdf and 5.pdf. |

Model scores in reference_accuracy and multi_seed_aggregate_metrics are fractions. Multiply by 100 for percentages. Matched delta_skill is the extension minus the original S&P 500 score. CER delta_pp is already in percentage points. Intervals are marginal and Holm families are specific to a test and protocol. The extended selection and Russell panels use sp500_reselection and russell2000 respectively. Missing probabilities denote unavailable tests.
