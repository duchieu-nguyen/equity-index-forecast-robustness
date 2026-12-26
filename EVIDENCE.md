# Evidence map

Paths below are relative to [evidence](evidence/). Historical CSV numbers are pipeline identifiers. Map by topic and article label. Some manuscript tables combine several files. No scripts overwrite the paper.

| Article material | Primary files or directories |
|---|---|
| 1–2, A1–A4 | ../configs/training_v3/production.yaml, training_v3/configurations, baseline/appendix |
| 3–4 | baseline/reference/reference_accuracy.csv, baseline/multiseed/seed_summary.csv, baseline/reference/reference_excess_da.csv |
| 5–10 | baseline/reference, baseline/tables, baseline/multiseed |
| 11, E1–E4 | v31/economic, v31_cash, typeset/econ_*.tex, typeset/cash_dividends.tex |
| 12–14, A5 | v31/comparison.csv, svr_tolerance_v3, typeset/15.tex |
| 15–16, C1–C4 | v31/annual, baseline/benchmarks, baseline/appendix, ../configs/evaluation_v3 |
| 17 | inference/mcs_block_sensitivity.csv, inference/ranking_simultaneous_bounds.csv |
| 18 | extensions/A_vs_V3.csv, extensions/Russell_vs_SP500.csv |
| 19 | typeset/inference.tex, v31/comparison.csv, v31/annual |
| B1–B4 | training_v3/audit, typeset/patience.tex |
| B5–B6 | extensions/candidates.json, training_v3/audit/training_budget.csv, neural_budget.csv |
| D1–D14 | baseline/benchmarks, baseline/multiseed, baseline/ablation, baseline/robustness, typeset |
| F1 | inference/multi_seed_h2.csv and multi_seed_h3.csv |
| F2 | inference/delta_cer_holm.csv |
| F3 | inference/xgboost_direct_difference_test.csv and xgboost_direct_bootstrap.csv |
| F4 | extensions/russell_regimes.csv and extensions/B/h2_h3.csv |
| Figures | In figures/, main figures 1–6 use 1.pdf, 2.pdf, 3.pdf, 4.pdf, 7.pdf and seed_refit.pdf. Figures D1 and D2 use B1.pdf and 5.pdf. |

Model scores in reference_accuracy and multi_seed_aggregate_metrics are fractions. Multiply by 100 for percentages. Matched delta_skill is the extension minus the original S&P 500 score. CER delta_pp is already in percentage points. Intervals are marginal and Holm families are specific to a test and protocol. The extended selection and Russell panels use A and B respectively. Missing probabilities denote unavailable tests.

