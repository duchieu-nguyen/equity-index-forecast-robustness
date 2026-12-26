"""Phase 2 & Phase 3: Download Russell 2000 (^RUT) & Comprehensive Data Quality Audit."""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = REPO_ROOT / "Russell2000_Preprocessing_V3_2" / "03_RAW_DATA"
META_DIR = REPO_ROOT / "Russell2000_Preprocessing_V3_2" / "10_METADATA"
REPORTS_DIR = REPO_ROOT / "reports" / "russell2000"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_retry(ticker: str, start: str, end: str, max_attempts: int = 4) -> pd.DataFrame:
    last_err: Exception | None = None
    for attempt in range(max_attempts):
        try:
            df = yf.download(
                ticker,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=False,
                progress=False,
            )
            if df is not None and not df.empty:
                return df
        except Exception as exc:  # pragma: no cover
            last_err = exc
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to download {ticker}: {last_err}")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = download_with_retry("^RUT", start="1990-01-02", end="2026-09-29")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    ordered_cols = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    df = df[ordered_cols].sort_values("Date").reset_index(drop=True)

    raw_path = RAW_DIR / "1.0.0_russell2000.csv"
    df.to_csv(raw_path, index=False)

    meta = {
        "actual_ticker": "^RUT",
        "provider": "Yahoo Finance (yfinance)",
        "source_url": "https://finance.yahoo.com/quote/%5ERUT/history/",
        "download_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "requested_start_date": "1990-01-02",
        "requested_end_date_inclusive": "2026-09-28",
        "api_end_date_exclusive": "2026-09-29",
        "actual_first_observation": str(df["Date"].iloc[0]),
        "actual_last_observation": str(df["Date"].iloc[-1]),
        "number_of_observations": int(len(df)),
        "yfinance_version": yf.__version__,
        "download_parameters": {"interval": "1d", "auto_adjust": False},
        "columns": ordered_cols,
        "sha256": sha256_file(raw_path),
    }
    (META_DIR / "1.0.0_russell2000_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Phase 3: Data Quality Audit
    rut = df.copy()
    rut["Date_dt"] = pd.to_datetime(rut["Date"])
    rut["Year"] = rut["Date_dt"].dt.year

    # 3.1 Basic integrity
    n_dup = int(rut["Date_dt"].duplicated().sum())
    is_mono = bool(rut["Date_dt"].is_monotonic_increasing)
    na_counts = {c: int(rut[c].isna().sum()) for c in ordered_cols}
    num_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    inf_counts = {c: int(np.isinf(rut[c].astype(float)).sum()) for c in num_cols}
    neg_prices = int((rut[["Open", "High", "Low", "Close", "Adj Close"]] < 0).any(axis=1).sum())
    zero_prices = int((rut[["Open", "High", "Low", "Close", "Adj Close"]] == 0).any(axis=1).sum())
    neg_vol = int((rut["Volume"] < 0).sum())
    zero_vol = int((rut["Volume"] == 0).sum())

    max_oc = rut[["Open", "Close"]].max(axis=1)
    min_oc = rut[["Open", "Close"]].min(axis=1)
    bad_high = rut["High"] < max_oc - 1e-9
    bad_low = rut["Low"] > min_oc + 1e-9
    bad_hl = rut["High"] < rut["Low"] - 1e-9
    ohlc_violation = bad_high | bad_low | bad_hl

    invalid_rows = rut.loc[
        ohlc_violation | (rut["Volume"] <= 0) | (rut[["Open", "High", "Low", "Close"]] <= 0).any(axis=1),
        ordered_cols,
    ].copy()
    invalid_rows["reason"] = ""
    invalid_rows.loc[bad_high[invalid_rows.index], "reason"] += "High<max(O,C);"
    invalid_rows.loc[bad_low[invalid_rows.index], "reason"] += "Low>min(O,C);"
    invalid_rows.loc[bad_hl[invalid_rows.index], "reason"] += "High<Low;"
    invalid_rows.loc[rut.loc[invalid_rows.index, "Volume"] == 0, "reason"] += "ZeroVolume;"
    invalid_rows.to_csv(REPORTS_DIR / "INVALID_OBSERVATIONS.csv", index=False)

    # 3.2 OHLC quality by year
    rut["all_eq"] = (rut["Open"] == rut["High"]) & (rut["High"] == rut["Low"]) & (rut["Low"] == rut["Close"])
    rut["o_eq_c"] = rut["Open"] == rut["Close"]
    rut["h_eq_l"] = rut["High"] == rut["Low"]
    rut["intraday_range"] = (rut["High"] - rut["Low"]) / rut["Close"]
    rut["overnight_ret"] = np.log(rut["Open"] / rut["Close"].shift(1))
    rut["log_ret"] = np.log(rut["Close"] / rut["Close"].shift(1))
    rut["close_adj_diff"] = np.abs(rut["Close"] - rut["Adj Close"])

    ohlc_yr = rut.groupby("Year").agg(
        n_days=("Date", "count"),
        n_ohlc_all_eq=("all_eq", "sum"),
        pct_ohlc_all_eq=("all_eq", lambda s: round(100.0 * s.mean(), 2)),
        n_open_eq_close=("o_eq_c", "sum"),
        n_high_eq_low=("h_eq_l", "sum"),
        n_ohlc_violations=("Date", lambda s: int(ohlc_violation.loc[s.index].sum())),
        mean_intraday_range=("intraday_range", "mean"),
    ).reset_index()
    ohlc_yr.to_csv(REPORTS_DIR / "OHLC_QUALITY_BY_YEAR.csv", index=False)

    # Longest consecutive all_eq
    grp_eq = (rut["all_eq"] != rut["all_eq"].shift()).cumsum()
    longest_eq = int(rut.loc[rut["all_eq"]].groupby(grp_eq).size().max()) if rut["all_eq"].any() else 0
    reliable_ohlc_dates = rut.loc[~rut["all_eq"], "Date"]
    first_reliable_ohlc = str(reliable_ohlc_dates.iloc[0]) if not reliable_ohlc_dates.empty else "N/A"

    # 3.3 Volume integrity & SP500 comparison
    rut["zero_vol"] = rut["Volume"] == 0
    rut["rep_vol"] = rut["Volume"] == rut["Volume"].shift(1)
    rut["vol_pct_chg"] = rut["Volume"].replace(0, np.nan).pct_change(1)
    vol_yr = rut.groupby("Year").agg(
        n_days=("Date", "count"),
        n_zero_vol=("zero_vol", "sum"),
        pct_zero_vol=("zero_vol", lambda s: round(100.0 * s.mean(), 2)),
        n_repeated_vol=("rep_vol", "sum"),
        median_vol=("Volume", "median"),
    ).reset_index()
    vol_yr.to_csv(REPORTS_DIR / "VOLUME_QUALITY_BY_YEAR.csv", index=False)

    grp_zv = (rut["zero_vol"] != rut["zero_vol"].shift()).cumsum()
    longest_zero_vol = int(rut.loc[rut["zero_vol"]].groupby(grp_zv).size().max()) if rut["zero_vol"].any() else 0
    first_reliable_vol = str(rut.loc[rut["Volume"] > 0, "Date"].iloc[0]) if (rut["Volume"] > 0).any() else "N/A"

    # Compare Volume with S&P 500
    sp = pd.read_csv(REPO_ROOT / "dataset" / "1.0.0_sp500.csv")
    sp_merged = pd.merge(
        rut[["Date", "Year", "Volume"]].rename(columns={"Volume": "RUT_Vol"}),
        sp[["Date", "Volume"]].rename(columns={"Volume": "SP_Vol"}),
        on="Date",
        how="inner",
    )
    sp_merged["exact_eq"] = sp_merged["RUT_Vol"] == sp_merged["SP_Vol"]
    sp_merged["abs_diff"] = np.abs(sp_merged["RUT_Vol"] - sp_merged["SP_Vol"])
    vol_cmp_yr = sp_merged.groupby("Year").agg(
        common_days=("Date", "count"),
        exact_eq_count=("exact_eq", "sum"),
        pct_exact_eq=("exact_eq", lambda s: round(100.0 * s.mean(), 2)),
        mean_abs_diff=("abs_diff", "mean"),
    ).reset_index()
    vol_cmp_yr.to_csv(REPORTS_DIR / "VOLUME_COMPARISON_SP500.csv", index=False)

    n_common = len(sp_merged)
    n_eq_vol = int(sp_merged["exact_eq"].sum())
    pct_eq_vol = 100.0 * n_eq_vol / n_common if n_common else 0.0
    pearson_vol = float(sp_merged["RUT_Vol"].corr(sp_merged["SP_Vol"], method="pearson"))
    spearman_vol = float(sp_merged["RUT_Vol"].corr(sp_merged["SP_Vol"], method="spearman"))
    grp_veq = (sp_merged["exact_eq"] != sp_merged["exact_eq"].shift()).cumsum()
    longest_eq_vol = int(sp_merged.loc[sp_merged["exact_eq"]].groupby(grp_veq).size().max()) if sp_merged["exact_eq"].any() else 0

    # Price convention report
    price_md = f"""# Russell 2000 Price Convention Report

- **Index**: Russell 2000 (`^RUT`, price-return index, not total-return)
- **Close vs Adj Close max abs difference**: `{rut['close_adj_diff'].max():.6f}` (identical price-return series, `auto_adjust=False`)
- **Daily log return**: min `{rut['log_ret'].min():.6f}` ({rut.loc[rut['log_ret'].idxmin(), 'Date']}), max `{rut['log_ret'].max():.6f}` ({rut.loc[rut['log_ret'].idxmax(), 'Date']})
- **Overnight return**: min `{rut['overnight_ret'].min():.6f}`, max `{rut['overnight_ret'].max():.6f}`
- **Crash observations**: Preserved as genuine market events (no winsorization).
"""
    (REPORTS_DIR / "PRICE_CONVENTION_REPORT.md").write_text(price_md, encoding="utf-8")

    qual_md = f"""# Russell 2000 Raw Data Quality Audit

## 1. Basic Integrity
- **Rows**: {len(rut)} ({rut['Date'].iloc[0]} to {rut['Date'].iloc[-1]})
- **Duplicate dates**: {n_dup} | **Strictly monotonic**: {is_mono}
- **Missing values**: {na_counts}
- **Inf values**: {inf_counts}
- **Negative/Zero prices**: neg={neg_prices}, zero={zero_prices}
- **OHLC relationship violations**: {int(ohlc_violation.sum())}

## 2. OHLC Historical Quality
- **Dates with Open=High=Low=Close**: {int(rut['all_eq'].sum())} ({100.0*rut['all_eq'].mean():.2f}%)
- **Dates with Open=Close**: {int(rut['o_eq_c'].sum())} | **High=Low**: {int(rut['h_eq_l'].sum())}
- **Longest consecutive Open=High=Low=Close**: {longest_eq}
- **Earliest reliable OHLC date**: {first_reliable_ohlc}

## 3. Volume Integrity & Comparison with S&P 500
- **Zero-volume days**: {zero_vol} | **Longest zero-volume streak**: {longest_zero_vol}
- **First reliable positive-volume date**: {first_reliable_vol}
- **Repeated-volume days**: {int(rut['rep_vol'].sum())}
- **Common dates with S&P 500**: {n_common}
- **Exact Volume equality with S&P 500**: {n_eq_vol} / {n_common} ({pct_eq_vol:.2f}%)
- **Longest consecutive identical-volume streak**: {longest_eq_vol}
- **Pearson r**: {pearson_vol:.6f} | **Spearman rho**: {spearman_vol:.6f}
- **Mean absolute difference**: {sp_merged['abs_diff'].mean():.2f}
"""
    (REPORTS_DIR / "RAW_DATA_QUALITY.md").write_text(qual_md, encoding="utf-8")

    print("=== DOWNLOAD & QUALITY AUDIT SUMMARY ===")
    print(f"Rows: {len(rut)} | {rut['Date'].iloc[0]} -> {rut['Date'].iloc[-1]}")
    print(f"OHLC all_eq: {int(rut['all_eq'].sum())} | ohlc_violations: {int(ohlc_violation.sum())} | first_reliable_ohlc: {first_reliable_ohlc}")
    print(f"Zero volume: {zero_vol} | first_reliable_vol: {first_reliable_vol}")
    print(f"SP500 Volume exact equality: {n_eq_vol}/{n_common} ({pct_eq_vol:.2f}%), Pearson={pearson_vol:.4f}, Spearman={spearman_vol:.4f}")


if __name__ == "__main__":
    main()

