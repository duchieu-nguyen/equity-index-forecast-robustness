"""Ex post cash and dividend sensitivities for the frozen V3.1 allocations.

Run python -m src.sensitivity.v31_cash --download once, then omit --download for offline
replication. The separate output tree leaves the frozen V3.1 manifests intact.
All returns and CER values in CSVs are decimals. Only the display table uses %.
"""
import argparse
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/v31_cash"
SOURCES = {
    "DTB3": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3",
    "DGS3MO": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO",
    "SP500TR": ("https://query1.finance.yahoo.com/v8/finance/chart/%5ESP500TR"
                "?period1=1603843200&period2=1775865600&interval=1d"),
}
FORECASTS = {
    "v3": ROOT / "results/training_v3/predictions/holdout_predictions.parquet",
    "annual": ROOT / "results/v31/annual/paired.parquet",
}
CALENDAR = ROOT / "results/v31/economic/calendar.csv"
BASELINE = ROOT / "results/v31/economic/all.parquet"
PRICE = ROOT / "dataset/1.0.0_sp500.csv"
MODELS = ["ARIMA", "LSTM_42", "Ridge_42", "SVR", "TCN_42", "TSMixer_42",
          "Transformer_42", "XGBoost_42"]
INDEX = ["panel", "horizon", "strategy", "schedule", "gamma", "bps", "model"]


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_sources(download):
    folder = OUT / "inputs"
    folder.mkdir(exist_ok=True, parents=True)
    source_log = {}
    files = {}
    prior = OUT / "manifest.json"
    hashes = json.loads(prior.read_text(encoding="utf-8"))["sources"] if prior.is_file() else {}
    for name, url in SOURCES.items():
        path = folder / (name + (".json" if name == "SP500TR" else ".csv"))
        if download and not path.exists():
            request = Request(url, headers={"User-Agent": "Mozilla/5.0"}) if name == "SP500TR" else url
            for attempt in range(3):
                try:
                    with urlopen(request, timeout=15) as response:
                        data = response.read()
                    break
                except OSError:
                    if attempt == 2:
                        raise
            if name == "SP500TR":
                check(json.loads(data)["chart"]["result"][0]["meta"]["symbol"] == "^SP500TR",
                      "Wrong total-return series")
            else:
                check(name in pd.read_csv(io.BytesIO(data), nrows=1), "Wrong FRED series")
            path.write_bytes(data)
        check(path.exists(), f"Missing {path}. Supply --download for initial retrieval.")
        if name in hashes:
            check(digest(path) == hashes[name]["sha256"], f"Input differs from cached run: {name}")
        source_log[name] = dict(url=url, sha256=digest(path),
                                retrieved_utc=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat())
        files[name] = path
    return files, source_log


def cash_accrual(quotes, origins, days, name):
    """Accrue calendar days between opens using a strictly pre-signal fixing."""
    q = quotes.dropna().sort_index()
    check(q.index.is_unique and q.index.is_monotonic_increasing, "Duplicate fixing")
    ix = q.index.searchsorted(origins, side="left") - 1
    check((ix >= 0).all(), "Missing historical fixing")
    dates = q.index[ix]
    check(((origins - dates).days <= 7).all() and (dates < origins).all(), "Stale/future fixing")
    rate = q.iloc[ix].to_numpy(dtype=float) / 100
    if name == "DTB3":
        # Bank discount on par. Assume 91 days to maturity and constant daily accrual.
        price = 1 - rate * 91 / 360
        check((price > 0).all(), "Invalid discount price")
        cash = price ** (-days / 91) - 1
    elif name == "DGS3MO":
        # Investment-basis proxy, simple ACT/365.
        cash = rate * days / 365
    else:
        raise ValueError(name)
    return dates, rate, cash


def total_opens(tr, px):
    """Proxy for an isolated flat OHLC bar using the prior closing index ratio."""
    flat = tr[["open", "high", "low", "close"]].nunique(axis=1).eq(1) & px.High.gt(px.Low)
    replacement = px.Open * (tr.close / px.Close).shift(1)
    adjusted = tr.open.astype(float).mask(flat, replacement)
    check(np.isfinite(adjusted).all() and (adjusted > 0).all(), "Missing TR open")
    return adjusted, flat


def build_calendar(files):
    cal = pd.read_csv(CALENDAR, parse_dates=["origin", "entry", "exit"])
    check(len(cal) == 1362 and cal.origin.is_unique and cal.origin.is_monotonic_increasing,
          "Unexpected signal calendar")
    days = (cal.exit - cal.entry).dt.days.to_numpy()
    check((days > 0).all() and (cal.origin < cal.entry).all() and
          np.array_equal(cal.entry.values[1:], cal.exit.values[:-1]), "Broken trading dates")
    dates = pd.DatetimeIndex([cal.entry.iloc[0], *cal.exit])
    px = pd.read_csv(PRICE, index_col="Date", parse_dates=True).loc[dates]
    np.testing.assert_allclose(px.Open.pct_change(fill_method=None).iloc[1:], cal.market,
                               rtol=0, atol=1e-13)
    tr_data = json.loads(files["SP500TR"].read_bytes())["chart"]["result"][0]
    check(tr_data["meta"]["symbol"] == "^SP500TR", "Wrong symbol")
    idx = pd.to_datetime(tr_data["timestamp"], unit="s", utc=True).tz_convert(
        "America/New_York").normalize().tz_localize(None)
    tr = pd.DataFrame(tr_data["indicators"]["quote"][0], index=idx).loc[dates]
    check(tr.index.equals(dates) and px.index.equals(dates), "TR dates do not match")
    check(np.isfinite(tr[["open", "high", "low", "close"]]).all().all(), "Missing TR data")
    adjusted, flat = total_opens(tr, px)
    cal["TR_raw"] = tr.open.pct_change(fill_method=None).iloc[1:].to_numpy()
    cal["TR"] = adjusted.pct_change(fill_method=None).iloc[1:].to_numpy()
    cal["days"] = days
    cal["zero"] = 0.
    for name in ("DTB3", "DGS3MO"):
        q = pd.read_csv(files[name], index_col=0, parse_dates=True, na_values=".")[name]
        cal[name + "_date"], cal[name + "_quote"], cal[name] = cash_accrual(
            q, pd.DatetimeIndex(cal.origin), days, name)
    check(np.isfinite(cal[["market", "TR", "TR_raw", "DTB3", "DGS3MO"]]).all().all()
          and (cal.variance > 0).all(), "Invalid economic inputs")
    return cal, [dict(date=str(t.date()), reported=float(tr.at[t, "open"]),
                      proxy=float(adjusted.loc[t])) for t in tr.index[flat]]


def net_components(weights, equity, cash):
    """Compute pre-fee portfolio returns and turnover after both legs drift."""
    r = equity[:, None]
    gross = weights * r + (1 - weights) * cash[:, None]
    drift = weights * (1 + r) / (1 + gross)
    trade = abs(weights - np.vstack([np.zeros_like(weights[:1]), drift[:-1]]))
    trade[-1] += weights[-1] * (1 + r[-1])
    return gross, trade


def allocations(frame, cal, h):
    dates = pd.DatetimeIndex(cal.origin)
    f = frame.pivot(index="forecast_origin", columns="key", values="y_pred").loc[dates, MODELS]
    hm = frame.groupby("forecast_origin").y_hm
    check(hm.nunique(dropna=False).eq(1).all(), "Inconsistent HM")
    f.insert(0, "HM", hm.first().loc[dates])
    pred = f.to_numpy(float)
    check(np.isfinite(pred).all(), "Incomplete predictions")
    var = cal.variance.to_numpy()[:, None]
    for risk in (3, 5, 10):
        for rule, signal in [
            ("mv", np.clip(np.expm1(pred) / (risk * h * var), 0, 1)),
            ("sign", (pred > 0).astype(float)),
            ("vol_sign", (pred > 0) * np.minimum(1, .10 / np.sqrt(252 * var))),
        ]:
            total = signal.cumsum(axis=0)
            total[h:] -= total[:-h]
            for schedule, w in [
                ("staggered", np.clip(total / h, 0, 1)),
                ("renew", signal[np.arange(len(cal)) // h * h]),
            ]:
                yield risk, rule, schedule, np.column_stack([np.ones(len(cal)), w])


def evaluate(cal):
    rows = []
    names = ["BuyHold", "HM", *MODELS]
    for panel, path in FORECASTS.items():
        df = pd.read_parquet(path)
        df = df.loc[df.seed.isna() | (df.seed == 42)].copy()
        df["key"] = df.model + np.where(df.seed.isna(), "", "_42")
        check(len(df) == len(cal)*40 and set(df.key) == set(MODELS), "Bad reference panel")
        for horizon, group in df.groupby("horizon"):
            h = int(horizon[:-1])
            check(len(group) == len(cal)*8, "Bad horizon")
            for risk, rule, schedule, w in allocations(group, cal, h):
                fees = [0, 5, 10, 25, 50] if rule == "mv" and schedule == "staggered" and risk == 5 else [10]
                for index in ("market", "TR", "TR_raw"):
                    for cash in ("zero", "DTB3", "DGS3MO"):
                        gross, turn = net_components(w, cal[index].to_numpy(), cal[cash].to_numpy())
                        for fee in fees:
                            net = gross - fee * 1e-4 * turn
                            score = 252 * (net.mean(0) - .5 * risk * net.var(0, ddof=1))
                            for i, name in enumerate(names):
                                rows.append([panel, h, rule, schedule, risk, fee, name, index, cash,
                                             score[i], score[i]-score[1], score[i]-score[0]])
    return pd.DataFrame(rows, columns=INDEX + ["equity", "cash", "cer", "delta_cer_hm", "delta_cer_buyhold"])


def validate(data):
    keys = INDEX + ["equity", "cash"]
    check(not data.duplicated(keys).any() and len(data) == 19800 and
          np.isfinite(data.cer).all(), "Incomplete scenario grid")
    orig = pd.read_parquet(BASELINE).set_index(INDEX)
    base = data.query("equity == 'market' and cash == 'zero'").copy()
    # The archive stores the identical one-session schedules once.
    base.loc[base.horizon == 1, "schedule"] = "staggered"
    delta = abs(base.cer.to_numpy() - orig.loc[base.set_index(INDEX).index].cer.to_numpy())
    check(np.max(delta) < 1e-10, "Failed frozen CER replication")
    check(data[data.model == "BuyHold"].groupby(INDEX + ["equity"]).cer.nunique().eq(1).all(),
          "Cash affected buy-and-hold")
    return float(np.max(delta))


def summarise(data):
    by = ["panel", "equity", "cash", "strategy", "schedule", "gamma", "bps"]
    rows = []
    for key, group in data.groupby(by, sort=False):
        candidates = group[group.model.isin(MODELS)]
        check(len(candidates) == 40, "Wrong comparison count")
        def score(h, name):
            return group[(group.horizon == h) & (group.model == name)].cer.item()
        rows.append([*key, (candidates.delta_cer_hm > 0).sum(),
                     (candidates.delta_cer_buyhold > 0).sum(),
                     candidates.delta_cer_hm.median(), candidates.delta_cer_buyhold.median(),
                     score(60, "TSMixer_42"), score(60, "HM"), score(5, "Transformer_42"),
                     score(60, "BuyHold")])
    return pd.DataFrame(rows, columns=by + ["above_hm", "above_bh", "median_gap_hm",
                        "median_gap_bh", "tsmixer60", "hm60", "transformer5", "bh"])



def table_e4(primary):
    """Render the six accounting conventions. Keep the raw-open check in CSV."""
    idx = primary.set_index(["panel", "equity", "cash"])
    lines = [r"""\begin{table}[!htbp]
\centering
\setlength{\tabcolsep}{2pt}
\tbl{Cash income and dividends under staggered mean--variance allocation.}
{\footnotesize%
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llcccccccc@{}}
\toprule
 & & \multicolumn{3}{c}{Fixed} & \multicolumn{4}{c}{Annual} & \\
Equity & Cash & $>$HM & $>$BH & TS60 & $>$HM & $>$BH & TS60 & TF5 & BH \\
\colrule"""]
    for equity, label in [("market", "Price"), ("TR", "Total")]:
        for cash in ("zero", "DTB3", "DGS3MO"):
            fixed = idx.loc[("v3", equity, cash)]
            annual = idx.loc[("annual", equity, cash)]
            check(fixed.bh == annual.bh, "Different passive benchmark")
            cells = [label, "Zero" if cash == "zero" else cash]
            for row in [fixed, annual]:
                cells.extend([str(int(row.above_hm)), str(int(row.above_bh)), f"{100*row.tsmixer60:.2f}"])
            cells.extend([f"{100*annual.transformer5:.2f}", f"{100*fixed.bh:.2f}"])
            lines.append(" & ".join(cells) + r" \\")
    lines.append(r"""\botrule
\end{tabular*}}
\label{tab:cash_dividends}
\begin{tabnote}
Counts compare unrounded CERs for 40 pairs with HM and buy-and-hold (BH) at $\gamma=5$ and 10 bp. TS60, TF5 and BH give annual CER (\%) for 60D TSMixer, 5D Transformer and buy-and-hold. Total includes reinvested dividends.
\end{tabnote}
\end{table}""")
    return "\n".join(lines) + "\n"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing inputs only")
    args = parser.parse_args()
    files, sources = cache_sources(args.download)
    cal, flat = build_calendar(files)
    data = evaluate(cal)
    error = validate(data)
    summary = summarise(data)
    primary = summary.query("strategy=='mv' and schedule=='staggered' and gamma==5 and bps==10")
    check(len(primary) == 18, "Missing primary scenarios")
    counts = primary.set_index(["equity", "panel", "cash"])[["above_hm", "above_bh"]]
    check(counts.loc["TR"].sort_index().equals(counts.loc["TR_raw"].sort_index()),
          "Reported vs proxy TR opens change counts. Review the appendix.")
    for file, df in [("calendar", cal), ("results", data), ("sensitivity", summary), ("primary", primary)]:
        df.to_csv(OUT / (file + ".csv"), index=False)
    (OUT / "cash_dividends.tex").write_text(table_e4(primary), encoding="utf-8")
    manifest = dict(sources=sources, flat_bars=flat, max_baseline_cer_error=error,
                    signal_dates=len(cal), scenarios=len(primary), rows=len(data),
                    sha256={str(p.relative_to(ROOT)):digest(p) for p in [
                        *FORECASTS.values(), CALENDAR, BASELINE, PRICE, Path(__file__).resolve(), OUT / "cash_dividends.tex",
                        *sorted(OUT.glob("*.csv"))]}, pandas=pd.__version__, numpy=np.__version__)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(primary.drop(columns=["strategy","schedule","gamma","bps"]).to_string(index=False))
    print("Largest baseline CER discrepancy", error, "TR flat bars", flat)


if __name__ == "__main__":
    main()

