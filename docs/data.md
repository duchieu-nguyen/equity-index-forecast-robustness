# Inputs and provenance

Run `cd replication` from the repository root first. All paths and commands below are relative to that directory.

Use inputs you are authorised to access. Historical snapshots may change after provider revisions. Local input checksums are listed in [input_hashes.json](../replication/environments/input_hashes.json). With the complete archived input tree present, run `python verify.py --inputs` for a byte-level comparison. Differences in CSV formatting alone can change a digest.

| Series | Provider | Local input |
|---|---|---|
| S&P 500 price index | [Yahoo Finance](https://finance.yahoo.com/quote/%5EGSPC/history/) | dataset/1.0.0_sp500.csv |
| Russell 2000 price index | [Yahoo Finance](https://finance.yahoo.com/quote/%5ERUT/history/) | Russell2000_Preprocessing_V3_2/03_RAW_DATA/1.0.0_russell2000.csv |
| CBOE volatility index | [FRED VIXCLS](https://fred.stlouisfed.org/series/VIXCLS) | dataset/1.0.0_vixcls.csv |
| Three-month Treasury rates | [DTB3](https://fred.stlouisfed.org/series/DTB3) and [DGS3MO](https://fred.stlouisfed.org/series/DGS3MO) | results/v31_cash/inputs/DTB3.csv and DGS3MO.csv |
| S&P 500 total return | [Yahoo Finance](https://finance.yahoo.com/quote/%5ESP500TR/history/) | results/v31_cash/inputs/SP500TR.json |

Use daily, unadjusted OHLC prices. The source price CSV has Date, Open, High, Low, Close, Adj Close and Volume columns. The VIX file has observation_date and VIXCLS. Use ISO dates. The S&P 500 snapshot ends on 29 September 2026. The common raw sample spans 2 January 1990 through 28 September 2026. The price series use local trading dates. The Treasury and total-return cache format and query windows are defined in src/sensitivity/v31_cash.py.

Use `python fetch_inputs.py --download` to request missing inputs and `python prepare_sp500.py` to run the S&P 500 notebooks. For manual execution, run the eight notebooks under src/preprocessing/sp500 in filename order from the `replication/` directory with a Python kernel. Their outputs include dataset/2.0.0_return.csv and dataset/3.0.3_val_folds.csv. The common processed calendar has 9073 dates, split into 6351 training, 1360 validation and 1362 holdout origins. The last signal is 7 April 2026. Labels extend beyond it.

After supplying the Russell and cash inputs, run the following in order. The preprocessing scripts write local reports and may query providers for additional metadata.

```sh
python src/preprocessing/russell2000/audit_and_reproduce_sp500.py
python src/preprocessing/russell2000/run_russell2000_pipeline.py
```

The optional download_and_audit_russell2000.py script uses yfinance. Provider access and historical coverage are outside this package. The indices share VIXCLS and most reported volume observations. The Russell study is a matched-date comparison. The primary Russell volatility rule yields 26 Low dates in five runs, so interaction tests require caution.

