"""Fetch missing provider inputs only on explicit request. Never replace a snapshot."""
from pathlib import Path
from urllib.request import urlopen
import argparse
import hashlib
import json


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--download", action="store_true", help="Request missing data from Yahoo Finance and FRED")
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parent, help="Existing input tree to check")
    args = cli.parse_args()
    here = Path(__file__).resolve().parent
    expected = json.loads((here / "environments/input_hashes.json").read_text())
    sources = [k for k in expected if "1.0.0_" in k or k.startswith("results/v31_cash/inputs/")]
    if len(sources) != 6:
        raise ValueError(sources)
    if args.download:
        if args.root.resolve() != here:
            cli.error("Download only in the replication directory")
        from src.sensitivity.v31_cash import cache_sources
        from src.preprocessing.russell2000.download_and_audit_russell2000 import download_with_retry
        import pandas as pd
        for name in sources:
            path = here / name
            if path.exists() or name.startswith("results/"):
                continue
            path.parent.mkdir(exist_ok=True, parents=True)
            if "vixcls" in name:
                url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS&cosd=1990-01-02&coed=2026-09-28"
                with urlopen(url, timeout=45) as stream:
                    data = stream.read()
                if b"VIXCLS" not in data[:100]:
                    raise ValueError("Unexpected FRED response")
                with path.open("xb") as f:
                    f.write(data)
            else:
                ticker, end = ("^RUT", "2026-09-29") if "russell" in name else ("^GSPC", "2026-09-30")
                prices = download_with_retry(ticker, "1990-01-02", end)
                if isinstance(prices.columns, pd.MultiIndex):
                    prices.columns = prices.columns.get_level_values(0)
                prices = prices.reset_index().sort_values("Date")
                prices["Date"] = pd.to_datetime(prices.Date).dt.strftime("%Y-%m-%d")
                prices[["Date","Open","High","Low","Close","Adj Close","Volume"]].to_csv(path,index=False,mode="x")
        cache_sources(True)
    changed = []
    for name in sources:
        path = args.root / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "MISSING"
        print("MATCH" if digest == expected[name] else "CHECK", name, digest)
        if digest != expected[name]:
            changed.append(name)
    if changed:
        raise SystemExit("Check coverage, revisions and file formatting before treating these inputs as the archived snapshot.")


if __name__ == "__main__":
    main()
