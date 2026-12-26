<!-- Header / Banner UIT -->
<p align="center">
  <a href="https://www.uit.edu.vn/" title="Trường Đại học Công nghệ Thông tin - ĐHQG TP.HCM" style="border: none;">
    <img src="https://i.imgur.com/WmMnSRt.png" alt="Trường Đại học Công nghệ Thông tin | University of Information Technology" width="650">
  </a>
</p>

# Equity index forecast robustness

Replication code and results for *How robust are equity index return forecasts? Evidence from the S&P 500 and Russell 2000* by Doan Duc Hieu Nguyen and Phi Long Duong.

Can a forecast that beats the historical mean in one training run still beat it when we change the random seed? For the S&P 500 at 60 trading days, TSMixer achieved an out-of-sample R² of **7.59%** with the reference seed. Its mean R² across ten fits was **−36.77%**. This repository lets readers trace that comparison from the reported scores to the model selection and evaluation procedures.

## Quick start

Download and extract the repository or clone it. From the repository root, run the following command with **Python 3.11 or later**.

```sh
python verify.py
```

This offline check uses only the Python standard library. It takes no market data, network access or GPU. Run it before editing the files, as the first step verifies their checksums.

The script checks selected scores, recomputes the winners of 20 neural searches from 600 candidate records, checks Russell 2000 regime counts and reviews adjusted portfolio results. Each successful check prints `PASS`. To estimate the models and recompute the tests from daily data, follow the [replication guide](docs/replication.md).

## Research questions

| Question | Comparison |
| --- | --- |
| RQ1 · Forecast horizon | How does performance relative to the historical mean vary across 1, 5, 20, 60 and 120 trading days? |
| RQ2 · Volatility | Does relative performance vary across volatility regimes, and does this relationship depend on the horizon? |
| RQ3 · Stability | Do the results persist across calendar periods and rolling windows? |

The study compares ARIMA, Ridge, SVR, XGBoost, LSTM, TCN, Transformer and TSMixer. Both indices use the same 9073 forecast dates, with 6351 for initial training, 1360 for walk-forward validation and 1362 for holdout evaluation.

## Trace the results

| Analysis | Where to start |
| --- | --- |
| Compare a single fit with the distribution across seeds | [Reference scores](evidence/baseline/reference/reference_accuracy.csv) · [Seed summaries](evidence/baseline/multiseed/seed_summary.csv) |
| Inspect how scoring candidates across three seeds changed 17 of 20 neural selections | [Candidate records](evidence/extensions/sp500_reselection/candidates.json) · [S&P 500 comparison](evidence/extensions/reselection_vs_baseline.csv) |
| Compare indices on the same dates | [Russell 2000 versus S&P 500](evidence/extensions/russell_vs_sp500.csv) · [Regime counts](evidence/extensions/russell2000/russell_regimes.csv) |
| Examine portfolio outcomes and statistical uncertainty | [Certainty-equivalent differences](evidence/inference/delta_cer_holm.csv) · [Block-length sensitivity](evidence/inference/mcs_block_sensitivity.csv) |

The [evidence map](docs/evidence.md) matches manuscript tables and figures to files and explains the units. The mean score across fits differs from the score of an ensemble that averages predictions before evaluation.

## Repository layout

| Directory | Contents |
| --- | --- |
| [docs](docs/) | Data sources, replication steps and the map from paper tables to result files |
| [src](src/) | Preprocessing for each index, training, evaluation, sensitivity analysis, inference and extensions |
| [configs](configs/) | Experiment settings and frozen design records |
| [environments](environments/) | Dependencies, software versions and input checksums |
| [evidence](evidence/) | Model scores, portfolio results, statistical tests, figures and LaTeX tables |
| [tests](tests/) | Checks organised by the corresponding source module |

## Reproduce the study

1. Obtain the series listed in [Data and provenance](docs/data.md) and prepare the common forecast calendar.
2. Review the [recorded environments](environments/recorded.json) and follow the [replication guide](docs/replication.md) for the reference run, sensitivity checks and matched-index experiments.
3. Compare newly generated outputs with the archived [evidence](evidence/). The [source code](src/), [configurations](configs/) and [tests](tests/) document the implementation.

The public package excludes raw market data, dated prediction stores, training checkpoints, local logs and submission files. Access to third-party data is subject to the providers’ terms.

## Interpretation

The S&P 500 holdout had been examined before several sensitivity analyses. The Russell 2000 comparison shares dates, VIX inputs and most reported volume observations with the S&P 500. The primary Russell 2000 volatility rule identifies just 26 low-volatility dates in five runs, limiting the evidence for that state.

## Citation

Please cite the accompanying manuscript when using this repository. Author and title metadata are available in [CITATION.cff](CITATION.cff).
