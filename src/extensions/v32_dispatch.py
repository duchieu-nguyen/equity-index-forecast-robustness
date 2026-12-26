"""Run the V3.2 three-machine schedule with the original training pipeline."""

import argparse
import csv
import os
from pathlib import Path, PurePosixPath
import shutil
import time
import zipfile

from pyarrow.parquet import ParquetFile

from src.extensions import v32
from src.training.experiments.job_manager import is_job_valid_complete
from src.training.utils.io_atomic import atomic_write


SITES = ("colab", "local", "kaggle")
KAGGLE_WORKERS = ("0", "1")
PLAN = v32.ROOT / "configs/extensions/v3_2_dispatch.csv"


def read_plan():
    with PLAN.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    jobs = {(row["stage"], row["model"], row["horizon"]): row for row in rows}
    if len(jobs) != len(rows) or jobs.keys() != set(v32.expected()):
        raise ValueError("The dispatch plan must cover each of the 100 V3.2 groups exactly once.")
    earlier = set()
    for job, row in jobs.items():
        stage, model, horizon = job
        if row["site"] not in SITES or row["lane"] != ("cpu" if stage == "b-cpu" else "gpu"):
            raise ValueError(f"Invalid site or lane: {row}")
        workers = KAGGLE_WORKERS if row["site"] == "kaggle" else ("",)
        if row["worker"] not in workers:
            raise ValueError(f"Invalid GPU worker: {row}")
        if stage.endswith("-hold"):
            prior = (stage.replace("-hold", "-tune"), model, horizon)
            if prior not in earlier or any(jobs[prior][key] != row[key] for key in ("site", "worker")):
                raise ValueError(f"Holdout needs its preceding tuning job on the same worker: {job}")
        earlier.add(job)
    return rows


def job_directory(row):
    track, stage = row["stage"].split("-")
    key = v32.group(row["model"], row["horizon"])
    folder = "A_tuning" if (track, stage) == ("a", "tune") else f"{track.upper()}_jobs"
    return v32.OUT / folder / key


def fit_complete(folder):
    done = folder / "done.json"
    predictions = folder / "predictions.parquet"
    if not done.is_file() or not predictions.is_file() or (folder / "failed.json").exists():
        return False
    record = v32.read(done)
    return record.get("status") == "completed" and record.get("prediction_sha256") == v32.sha256_file(predictions)


def verify_cpu_fits(rows, lock):
    """Check portable fingerprints before reusing any locally imported CPU fits."""
    inputs = {name.replace(chr(92), "/"): digest for name, digest in lock["inputs"].items()}
    count = 0
    for row in rows:
        destination = job_directory(row)
        cfg = v32.settings("B", destination)
        dataset = Path(cfg["paths"]["processed_dataset"]).relative_to(v32.ROOT).as_posix()
        hashes = {cfg["_meta"]["config_hash"], v32.colab_cpu_config_hash(cfg)}
        prefix = f"{row['model']}_{row['horizon']}"
        folders = [destination / "validation" / f"val_{prefix}_f{fold}" for fold in range(1, 6)]
        folders.append(destination / "holdout" / f"holdout_{prefix}")
        for folder in folders:
            if not (folder / "done.json").is_file():
                continue
            metadata = v32.read(folder / "done.json")
            if (metadata.get("job_id") != folder.name or metadata.get("config_hash") not in hashes
                    or (folder / "failed.json").exists()
                    or not is_job_valid_complete(folder, metadata["config_hash"], inputs[dataset])):
                raise ValueError(f"Cannot verify the saved CPU fit: {folder}")
            count += 1
    return count


def job_complete(row, lock):
    stage, model, horizon = (row[field] for field in ("stage", "model", "horizon"))
    destination = job_directory(row)
    if stage == "a-tune":
        selection = destination / "selection.json"
        if not selection.is_file():
            return False
        key = v32.group(model, horizon)
        return v32.read(selection) == v32.select(lock, key)
    prefix = f"{model}_{horizon}"
    if stage in {"b-tune", "b-cpu", "b-hold"}:
        if not all(fit_complete(destination / "validation" / f"val_{prefix}_f{f}") for f in range(1, 6)):
            return False
        if stage == "b-tune":
            return (destination / "configurations/selected_hyperparameters.json").is_file()
    seeds = lock["evaluation_seeds"] if stage != "b-cpu" else [None]
    reference = v32.settings("A")["protocol"]["reference_seed"]
    for seed in seeds:
        name = f"holdout_{prefix}" if seed is None else f"holdout_{prefix}_s{seed}"
        folder = "holdout" if seed in (None, reference) else "multiseed"
        if not fit_complete(destination / folder / name):
            return False
    exports = {"holdout": 1362 * len(seeds)}
    if stage.startswith("b-"):
        exports["validation"] = 1360
    for name, count in exports.items():
        path = destination / "predictions" / f"{name}_predictions.parquet"
        if not path.is_file() or ParquetFile(path).metadata.num_rows != count:
            return False
    return True


def archive_groups(rows, archive):
    folders = sorted({job_directory(row) for row in rows})

    def write(tmp):
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as bundle:
            for folder in folders:
                for path in folder.rglob("*"):
                    if path.is_file() and not path.name.endswith(".tmp"):
                        bundle.write(path, path.relative_to(v32.OUT).as_posix())

    atomic_write(archive, write)
    print(f"Saved {archive}", flush=True)


def restore_groups(rows, archive):
    allowed = {tuple(job_directory(row).relative_to(v32.OUT).parts) for row in rows}
    with zipfile.ZipFile(archive) as bundle:
        entries = bundle.infolist()
        files = set()
        for entry in entries:
            path = PurePosixPath(entry.filename)
            if (entry.is_dir() or path.parts[:2] not in allowed or len(path.parts) < 3
                    or ".." in path.parts or "\\" in entry.filename or ":" in entry.filename
                    or path.as_posix().casefold() in files):
                raise ValueError(f"Unexpected file in {archive}: {entry.filename}")
            files.add(path.as_posix().casefold())
            target = v32.OUT.joinpath(*path.parts)
            if target.exists():
                with target.open("rb") as existing, bundle.open(entry) as incoming:
                    for chunk in iter(lambda: incoming.read(1 << 20), b""):
                        if existing.read(len(chunk)) != chunk:
                            break
                    else:
                        if not existing.read(1):
                            continue
                raise ValueError(f"Existing file differs from archive: {target}")
        for entry in entries:
            target = v32.OUT.joinpath(*PurePosixPath(entry.filename).parts)
            if target.exists():
                continue

            def write(tmp):
                with bundle.open(entry) as incoming, tmp.open("wb") as destination:
                    shutil.copyfileobj(incoming, destination)

            atomic_write(target, write)
    print(f"Imported {archive}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", choices=SITES, help="Owner of the groups")
    parser.add_argument("--lane", choices=("cpu", "gpu"), help="Select a lane for a site with mixed work")
    parser.add_argument("--worker", choices=KAGGLE_WORKERS, help="Required for Kaggle training")
    parser.add_argument("--plan", action="store_true", help="Print the schedule without training")
    parser.add_argument("--snapshot", type=Path, help="Write an archive after each stage and on interruption")
    parser.add_argument("--pack", type=Path, help="Archive this owner's existing files without training")
    parser.add_argument("--restore", type=Path, help="Import this owner's archive without training")
    parser.add_argument("--export-cpu", type=Path, help="Export completed and partial CPU work from Colab")
    parser.add_argument("--hours", type=float, help="Estimated budget for starting new steps this session")
    args = parser.parse_args()
    if sum(bool(value) for value in (args.plan, args.pack, args.restore, args.export_cpu)) > 1:
        parser.error("Choose one of --plan, --pack, --restore or --export-cpu.")
    if args.hours is not None and args.hours <= 0:
        parser.error("--hours must be positive.")
    if args.worker is not None and args.site != "kaggle":
        parser.error("--worker is only for Kaggle.")

    plan = read_plan()
    if args.export_cpu:
        if args.site != "colab":
            parser.error("--export-cpu is intended for the existing Colab CPU files.")
        cpu_rows = [row for row in plan if row["stage"] == "b-cpu"]
        count = verify_cpu_fits(cpu_rows, v32.preflight())
        if not count:
            raise RuntimeError("No completed CPU fits in this Colab directory.")
        print(f"Verified {count} completed CPU fits before export.", flush=True)
        archive_groups(cpu_rows, args.export_cpu)
        return

    rows = [
        row for row in plan
        if row["site"] == args.site and (args.lane is None or row["lane"] == args.lane)
        and (args.worker is None or row["worker"] == args.worker)
    ]
    if not rows:
        parser.error("No groups assigned to this site and lane.")
    if args.plan:
        for row in rows:
            lane = f"gpu{row['worker']}" if row["worker"] else row["lane"]
            print(lane, row["stage"], row["model"], row["horizon"],
                  row["initial_status"], row["estimated_remaining_hours"])
        return
    if args.pack:
        lock = v32.preflight()
        pending = [row for row in rows if not job_complete(row, lock)]
        if pending:
            raise RuntimeError(f"{len(pending)} groups are incomplete. First pending group: {pending[0]}")
        archive_groups(rows, args.pack)
        return
    if args.restore:
        restore_groups(rows, args.restore)
        return
    lanes = {row["lane"] for row in rows}
    if len(lanes) != 1:
        parser.error("Use --lane to run CPU and GPU in separate processes.")
    if args.site == "kaggle" and args.worker is None:
        parser.error("Run each Kaggle worker in its own process with --worker 0 or --worker 1.")
    if args.worker is not None and os.environ.get("CUDA_VISIBLE_DEVICES") != args.worker:
        parser.error(f"Set CUDA_VISIBLE_DEVICES={args.worker} before starting this worker.")

    lock = v32.preflight()
    lane = next(iter(lanes))
    device = "cpu" if lane == "cpu" else "cuda"
    resume_colab_cpu = args.site == "local" and lane == "cpu"
    if resume_colab_cpu:
        count = verify_cpu_fits(rows, lock)
        print(f"Verified {count} previously completed CPU fits.", flush=True)
    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for this lane.")
        if args.worker is not None and torch.cuda.device_count() != 1:
            raise RuntimeError("A Kaggle worker must see exactly its assigned GPU.")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    started = time.monotonic()
    try:
        for row in rows:
            job = (row["stage"], row["model"], row["horizon"])
            if job_complete(row, lock):
                print("SKIP verified", *job, flush=True)
                continue
            if row["initial_status"] == "done":
                raise RuntimeError(f"Existing outputs missing for {job}. Check the Drive folder or imported archive.")
            projected = (time.monotonic() - started) / 3600 + float(row["estimated_remaining_hours"] or 0)
            if args.hours is not None and projected > args.hours:
                if args.snapshot and not args.snapshot.is_file():
                    archive_groups(rows, args.snapshot)
                print("Budget reached before", *job, flush=True)
                return
            print("START", *job, flush=True)
            if resume_colab_cpu:
                v32.execute(*job, lock, device, resume_colab_cpu=True)
            else:
                v32.execute(*job, lock, device)
            if not job_complete(row, lock):
                raise RuntimeError(f"Missing completed output after {job}")
            print("DONE", *job, flush=True)
            if args.snapshot:
                archive_groups(rows, args.snapshot)
    except (Exception, KeyboardInterrupt):
        if args.snapshot:
            archive_groups(rows, args.snapshot)
        raise
    if args.snapshot and not args.snapshot.is_file():
        archive_groups(rows, args.snapshot)
    if args.worker is not None:
        lane = f"gpu{args.worker}"
    print("FINISHED", args.site, lane, flush=True)


if __name__ == "__main__":
    main()
