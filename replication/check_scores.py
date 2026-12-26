from pathlib import Path
from collections import defaultdict
import argparse
import csv
import math

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence"


def rows(name):
    with (EVIDENCE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, item):
    if not ok:
        raise ValueError(item)


def scores():
    panels = defaultdict(dict)
    for r in rows("sensitivity/reference_all.csv"):
        pair = r["model"], r["horizon"]
        cells = panels[r["panel"]]
        require(pair not in cells and int(r["n"]) == 1362, pair)
        value = 1 - float(r["mse_model"]) / float(r["mse_bench"])
        require(abs(value - float(r["oos_r2"])) < 1e-10, pair)
        cells[pair] = float(r["oos_r2"])
    require(len(panels) == 11 and len(panels["v3"]) == 40 and
            all(d.keys() == panels["v3"].keys() for d in panels.values()), "panel coverage")
    print("PASS  440 OOS R² scores from archived MSEs")
    return panels


def dated(root, panels):
    import pandas as pd
    maximum = 0
    for name, expected in panels.items():
        base = root / "v31" / name
        if name == "v3":
            base = root / "training_v3"
        elif "_" in name:
            base = root / "v31/annual" / name
        df = pd.read_parquet(base / "predictions/holdout_predictions.parquet")
        df = df.loc[df.is_reference.eq(True)]
        groups = df.groupby(["model", "horizon"], observed=True)
        require(set(groups.groups) == set(expected), name)
        for pair, g in groups:
            require(len(g) == g.forecast_origin.nunique() == 1362, pair)
            require(g[["y_true", "y_pred", "y_hm"]].notna().all().all(), pair)
            score = 1 - ((g.y_true-g.y_pred)**2).sum() / ((g.y_true-g.y_hm)**2).sum()
            error = abs(score - expected[pair])
            require(error < 1e-10, (name, pair, error))
            maximum = max(maximum, error)
    print(f"PASS  440 scores from dated predictions, max absolute error {maximum:.3g}")


def inference():
    families = defaultdict(list)
    for r in rows("baseline/reference/h1_sync_bootstrap.csv"):
        p = (int(r["exceedances"]) + 1) / (int(r["n_boot"]) + 1)
        require(math.isclose(p, float(r["raw_p_finite_mc"]), abs_tol=1e-12), r["family"])
        families[r["family"]].append((p, float(r["holm_p"])))
    for group in families.values():
        require(len(group) == 8, "H1 family")
        running = 0
        for i, (p, adj) in enumerate(sorted(group)):
            running = max(running, min(1, (len(group)-i)*p))
            require(abs(running-adj) < 1e-10, "Holm")
    for r in rows("inference/mcs_results.csv"):
        kept = set(r["surviving"].split(";"))
        require(len(kept) == int(r["size"]) and ("HM" in kept) == (r["hm_retained"] == "True"), "MCS")
    for r in rows("inference/ranking_simultaneous_bounds.csv"):
        require(1 <= int(r["lower"]) <= float(r["observed_rank"]) <= int(r["upper"]) <= 9, "rank bounds")
    print("PASS  H1 bootstrap probabilities and Holm adjustments, MCS counts and rank bounds")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--results", type=Path, help="Local results directory with all eleven panels")
    args = cli.parse_args()
    panels = scores()
    inference()
    if args.results:
        dated(args.results, panels)
