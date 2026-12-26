<!-- Header / Banner UIT -->
<p align="center">
  <a href="https://www.uit.edu.vn/" title="Trường Đại học Công nghệ Thông tin - ĐHQG TP.HCM" style="border: none;">
    <img src="https://i.imgur.com/WmMnSRt.png" alt="Trường Đại học Công nghệ Thông tin | University of Information Technology" width="650">
  </a>
</p>

# How robust are equity index return forecasts? Evidence from the S&P 500 and Russell 2000

**Doan Duc Hieu Nguyen and Phi Long Duong** · *Under review*

## Overview

We compare eight forecasting models with the historical mean for the S&P 500 and Russell 2000 over 1, 5, 20, 60 and 120 trading days. We ask whether relative performance changes with forecast horizon (RQ1), volatility regime (RQ2) and evaluation period (RQ3). The repository links the main article and Appendices A–F to the underlying analyses, saved results and publication exhibits.

For example, the 60-day S&P 500 TSMixer forecast scored **7.59%** out of sample at seed 42, while the mean score across ten fits was **−36.77%**. [Compare the individual fits](evidence/baseline/multiseed/seed_summary.csv) or [check the scores offline](#quick-verification).

## Repository Structure

```text
docs/                         Data, replication and exhibit guides
evidence/                     Public results
├── baseline/                 Reference tests, seeds, benchmarks and ablations
├── training/                 Fit budgets, configurations and diagnostics
├── sensitivity/              440 scores, solver tolerance and annual refits
├── extensions/               Matched comparisons and candidate scores
│   ├── sp500_reselection/    candidates.json and multi-seed results
│   └── russell2000/          Second-index tests and state counts
├── economic/                 Portfolios, cash and dividends
├── inference/                Bootstrap, Holm, model confidence sets and ranks
├── tables/                   LaTeX table fragments
└── figures/                  Publication PDFs
replication/                  Working directory for estimation
├── src/                      Preprocessing, training, evaluation and extensions
├── configs/                  Search spaces, tests and frozen designs
├── environments/             Requirements and input checksums
│   └── manifests/            Software and hardware by recorded job group
├── tests/                    Unit and integration tests
├── checksums.json            SHA-256 digests of distributed files
├── verify.py                 Package integrity and selected results
├── check_scores.py           Aggregate and dated forecast checks
├── results/                  Local runs only, including dated forecasts
└── outputs/                  Local statistical tables and bootstrap draws
```

## Data Sources & Integrity

The dates below are the access dates reported in the paper. The [data guide](docs/data.md) lists filenames and sample boundaries.

| Series | Provider | Accessed | Role |
| --- | --- | --- | --- |
| [^GSPC](https://finance.yahoo.com/quote/%5EGSPC/history/) | Yahoo Finance | 29 Sep 2026 | S&P 500 prices and volume |
| [^SP500TR](https://finance.yahoo.com/quote/%5ESP500TR/history/) | Yahoo Finance | 22 Dec 2026 | Dividend-inclusive S&P 500 returns |
| [^RUT](https://finance.yahoo.com/quote/%5ERUT/history/) | Yahoo Finance | 24 Dec 2026 | Russell 2000 prices and volume |
| [VIXCLS](https://fred.stlouisfed.org/series/VIXCLS) | FRED | 28 Sep 2026 | Implied volatility for both indices |
| [DTB3](https://fred.stlouisfed.org/series/DTB3) | FRED | 22 Dec 2026 | Three-month Treasury bill discount rate |
| [DGS3MO](https://fred.stlouisfed.org/series/DGS3MO) | FRED | 22 Dec 2026 | Three-month constant maturity Treasury yield |

Raw files and dated prediction stores containing realised returns are excluded from the public release. Obtain data under the providers’ terms. [fetch_inputs.py](replication/fetch_inputs.py) requests missing series only with `--download` and checks the six files against [archived digests](replication/environments/input_hashes.json). Revisions, extra observations and CSV formatting can change a digest. Investigate mismatches before claiming an exact replication.

- **VIXCLS** — Carry the previous observation forward on three missing trading dates. The change on each is zero.
- **Volume** — Replace the zero on 24 May 2023 with the preceding valid volume before computing percentage changes.
- **^SP500TR** — On 6 January 2021 all four prices coincide. Estimate the open using the S&P 500 price-index open multiplied by the previous close’s total-return to price-index ratio.

Both panels use 6351 initial training, 1360 validation and 1362 holdout origins. The S&P 500 holdout had already been examined before several sensitivity checks. The Russell comparison shares dates, VIX and 8514 of 9252 reported volume values. Its primary volatility rule assigns only 26 dates to the low state in five runs.

## Software Environments & Hardware

| Run | Python | scikit-learn | XGBoost | PyTorch | Optuna | Requirements |
| --- | --- | --- | --- | --- | --- | --- |
| Reference | 3.11.9 | 1.9.0 | 3.2.0 | 2.6.0+cu124 | 5.0.0 | [reference.txt](replication/environments/reference.txt) |
| Sensitivity | 3.13.16 | 1.6.1 | 3.4.1 | 2.11.0+cu130 | 5.0.0 | [sensitivity.txt](replication/environments/sensitivity.txt) |

Use separate environments and install the appropriate PyTorch build separately. Some extension exports recorded Optuna **5.1.0**. The [job manifests](replication/environments/manifests/jobs.json) describe the exporting environments. A visible GPU does not establish which device ran every earlier fit.

The reference workstation used an Intel Core i9-13900H and an 8 GB GeForce RTX 4060 Laptop GPU. Extension manifests also record Tesla T4 and NVIDIA L4 devices. The 540 reference jobs sum to **62.7 job-hours**, roughly 2.6 days if run serially at the recorded speeds. Parallelism, restarts and early stopping affect elapsed time. The 62.7 hours exclude later experiments and resampling. Allow several days for a full run.

| Neural fits | Count |
| --- | ---: |
| S&P 500 reference including ablations | 3340 |
| Annual refits and patience checks | 174 + 100 |
| S&P 500 multi-seed selection and refits | 1800 + 200 |
| Russell 2000 | 3300 |
| [Total](evidence/training/neural_budget.csv) | **8914** |

## Quick Verification

From the repository root, use Python 3.11 or later. Both commands run offline with the standard library and require no GPU.

```sh
python replication/verify.py
python replication/check_scores.py
```

The first command checks file integrity, the 600 candidate records, 17 of 20 selection changes and selected statistical results. The second reconstructs **440 OOS R² scores** as `1 − MSE_model / MSE_HM` from the [saved losses](evidence/sensitivity/reference_all.csv). Eleven panels of 40 include one duplicate baseline, leaving ten distinct specifications. It also recomputes H1 finite-sample bootstrap probabilities and Holm adjustments and checks model confidence set membership counts and simultaneous rank bounds.

### With locally saved forecasts

The following commands require the relevant local runs and dependencies. The first reads all eleven dated holdout panels, including `results/training_v3/predictions/holdout_predictions.parquet` and the sensitivity and annual overlays. It compares scores against the archive at absolute tolerance 1e−10. The remaining commands require the validation, benchmark, portfolio and price inputs listed in the [replication guide](docs/replication.md).

```sh
cd replication
python check_scores.py --results results
python -m src.inference.run_all --task audit
python -m src.inference.run_all --resume
```

The last command runs missing inference tasks, including model confidence sets (MCS), simultaneous ranks and bootstrap tests. A fresh 9999-draw analysis can take substantial time. Completed tasks with matching hashes are reused. The public files alone support the aggregate checks. The [tables](evidence/tables/) and [figures](evidence/figures/) are saved exports. The evaluation pipeline produces analytical tables and plots, but final typesetting and some composite exhibits require the manuscript layout.

## Full Replication

Start from a clean copy. Run the following blocks from `replication/`, using the same working directory across environments. Keep archived results separate from newly generated files.

### 1. Reference environment and inputs

```sh
python -m pip install -r environments/reference.txt
python fetch_inputs.py --download
python prepare_sp500.py
python src/preprocessing/russell2000/audit_and_reproduce_sp500.py
python src/preprocessing/russell2000/run_russell2000_pipeline.py
```

The notebook runner executes eight notebooks in order using the `python3` kernel. Ensure that kernel uses the reference environment. For an exact archive check, run `python verify.py --inputs` before starting a new fit. This is a strict byte comparison. In a clean regeneration using the archived raw series, both final panels matched at absolute and relative tolerances of 1e−12, but six derived S&P 500 CSV files had different byte hashes. Keep the original files for an exact replay and treat regenerated inputs as a separate run.

### 2. Purging, tuning, refitting and evaluation

```sh
python -m src.training.cli audit
python -m src.training.cli dry-run
python -m src.training.cli run
python -m src.training.cli validate-artifacts
python -m src.evaluation.cli validate-inputs
python -m src.evaluation.cli run
python -m src.training.svr_sensitivity --workers 2
python -m src.evaluation.svr_sensitivity
```

The training pipeline enforces target availability at each split. It compares ARIMA, Ridge, SVR, XGBoost, LSTM, Transformer, TCN and TSMixer. The last two commands compare fixed and reselected SVR configurations under tighter solver tolerance.

### 3. Sensitivity environment and portfolio tests

Switch environments, retain the same working directory and install the sensitivity PyTorch build.

```sh
python -m pip install -r environments/sensitivity.txt
python -m src.sensitivity.v31_run check
python -m src.sensitivity.v31_run all --workers 2
python -m src.sensitivity.v31_cash
python -m src.inference.run_all --resume
```

This stage expands Ridge and SVR grids, standardises XGBoost targets, varies LSTM patience, performs annual refits and evaluates portfolios with trading costs, cash income and dividends.

### 4. Multi-seed selection and matched Russell 2000 comparison

The archived lock includes original trial timings and file hashes. For **fresh estimation only**, follow the [new-design instructions](docs/replication.md#multi-seed-selection-and-russell-2000) before preflight. Preserve the original lock for exact checks. Never mix new checkpoints with the archived design.

```sh
python -m src.extensions.v32 preflight
python -m src.extensions.v32 all --device cuda --with-statistics
```

## Randomness & Resampling Controls

| Purpose | Settings |
| --- | --- |
| Holdout fits | `42, 101, 202, 303, 404, 505, 606, 707, 808, 909`. Reference seed 42 enters once. |
| S&P 500 candidate rescoring | `1101, 1202, 1303`, disjoint from holdout seeds |
| H1 synchronised moving blocks | `20260401 + b` |
| Rolling fluctuation test | `20260402 + b + B` |
| [Saved-path inference](replication/configs/inference/statistical_evaluation_v3_1.yaml) | Base seed `20261223`, 9999 draws, block lengths 20, 60 and 120 |

Here `b` denotes block length and `B` the draw count. The primary reference H1 and rolling tests use 4999 draws. The Monte Carlo probability is `(c + 1) / (B + 1)` for `c` exceedances. Reported scores averaged across fits differ from scores of averaged forecasts.

## Tables & Figures Mapping

The scripts below generate the underlying statistics. Article numbering differs from internal export names. See the [file-level evidence map](docs/evidence.md) for additional CSVs and LaTeX fragments.

| Article | Analysis or source | Saved evidence |
| --- | --- | --- |
| Tables 1–2 | [Feature construction](replication/src/training/data/dataset.py) and [design](replication/configs/training/production.yaml) | [Training budget](evidence/training/audit/training_budget.csv) |
| Tables 3–4 | [Accuracy](replication/src/evaluation/metrics/accuracy.py) and [directional tests](replication/src/evaluation/inference/dm_and_da.py) | [Scores](evidence/baseline/reference/reference_accuracy.csv) and [excess DA](evidence/baseline/reference/reference_excess_da.csv) |
| Tables 5–10 | [H1](replication/src/evaluation/inference/h1_horizon.py), [H2](replication/src/evaluation/inference/h2_regimes.py), [H3](replication/src/evaluation/inference/h3_stability.py) | [Reference tests](evidence/baseline/reference/) |
| Table 11 | [Allocation](replication/src/sensitivity/v31_economic.py) | [Portfolio outcomes](evidence/economic/portfolios/primary.csv) |
| Tables 12–14 | [Grid changes](replication/src/sensitivity/v31.py) and [SVR tolerance](replication/src/evaluation/svr_sensitivity.py) | [Comparison](evidence/sensitivity/comparison.csv) and [SVR](evidence/sensitivity/svr_tolerance/) |
| Tables 15–16 | [Annual refits](replication/src/sensitivity/v31_annual.py) and [benchmark tests](replication/src/evaluation/robustness/benchmarks.py) | [Refits](evidence/sensitivity/annual_refits/) and [benchmarks](evidence/baseline/benchmarks/) |
| Table 17 | [Ranking and MCS](replication/src/inference/inference.py) | [Ranks](evidence/inference/ranking_simultaneous_bounds.csv) and [MCS](evidence/inference/mcs_results.csv) |
| Table 18 | [Matched comparisons](replication/src/extensions/v32_statistics.py) | [S&P 500](evidence/extensions/reselection_vs_baseline.csv) and [Russell 2000](evidence/extensions/russell_vs_sp500.csv) |
| Table 19 | [Panel summaries](replication/src/sensitivity/v31_run.py) | [All panels](evidence/sensitivity/reference_all.csv) |
| Figures 1–4 | [Calendar, regimes, rolling tests and seed plots](replication/src/evaluation/reporting/figures.py) | [1](evidence/figures/1.pdf) · [2](evidence/figures/2.pdf) · [3](evidence/figures/3.pdf) · [4](evidence/figures/4.pdf) |
| Figures 5–6 | [SVR fits](replication/src/training/svr_sensitivity.py) and [annual fits](replication/src/sensitivity/v31_annual.py) | [5](evidence/figures/7.pdf) · [6](evidence/figures/seed_refit.pdf) |
| A1–A5 | [Training runner](replication/src/training/experiments/runner.py) and [SVR selection](replication/src/training/svr_sensitivity.py) | [Selected parameters](evidence/training/configurations/selected_hyperparameters.json) and [A5](evidence/tables/A5.tex) |
| B1–B6 | [Training](replication/src/training/experiments/runner.py) and [rescoring](replication/src/extensions/v32.py) | [Diagnostics](evidence/training/audit/), [candidates](evidence/extensions/sp500_reselection/candidates.json) and [fit totals](evidence/training/neural_budget.csv) |
| C1–C4 | [Annual comparison](replication/src/sensitivity/v31_annual.py) and [evaluation](replication/src/evaluation/runner.py) | [Annual](evidence/sensitivity/annual_refits/) and [appendix](evidence/baseline/appendix/) |
| D1–D14, Figures D1–D2 | [Robustness modules](replication/src/evaluation/robustness/) and [plots](replication/src/evaluation/reporting/figures.py) | [Seeds](evidence/baseline/multiseed/), [ablations](evidence/baseline/ablation/ablation_results.csv), [D1](evidence/figures/B1.pdf) and [D2](evidence/figures/5.pdf) |
| E1–E4 | [Portfolios](replication/src/sensitivity/v31_economic.py) and [cash](replication/src/sensitivity/v31_cash.py) | [Costs](evidence/economic/portfolios/cost_sensitivity.csv) and [dividends](evidence/economic/cash_and_dividends/sensitivity.csv) |
| F1–F4 | [Saved-path inference](replication/src/inference/run_all.py) and [Russell tests](replication/src/extensions/v32_statistics.py) | [F1](evidence/inference/multi_seed_h2.csv), [F2](evidence/inference/delta_cer_holm.csv), [F3](evidence/inference/xgboost_direct_difference_test.csv) and [F4](evidence/extensions/russell2000/russell_regimes.csv) |

## License & Citation

The original code is available under the [MIT License](LICENSE). The licence does not cover third-party market data, the university logo or the manuscript.

Use the [citation metadata](CITATION.cff) or the following BibTeX entry while the manuscript is under review. Once published, cite the journal article using its final year, journal and DOI.

```bibtex
@unpublished{nguyen_duong_equity_forecasts,
  author = {Nguyen, Doan Duc Hieu and Duong, Phi Long},
  title  = {How robust are equity index return forecasts? Evidence from the {S\&P 500} and {Russell 2000}},
  note   = {Manuscript under review},
  url    = {https://github.com/duchieu-nguyen/equity-index-forecast-robustness}
}
```
