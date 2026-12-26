"""Structured logging and runtime ETA tracking."""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
import sys
import time
from pathlib import Path


def format_duration(seconds: float) -> str:
    """Format a duration in seconds into a concise human-readable string."""
    s = max(0.0, float(seconds))
    if s >= 3600.0:
        h = int(s // 3600)
        m = int((s % 3600) // 60)
        return f"{h}h{m:02d}m"
    if s >= 60.0:
        return f"{s / 60.0:.1f}m"
    return f"{s:.1f}s"


def format_eta_with_clock(remaining_seconds: float) -> str:
    """Format remaining duration together with local estimated completion clock time."""
    rem = max(0.0, float(remaining_seconds))
    eta_dt = datetime.now() + timedelta(seconds=rem)
    clock = eta_dt.strftime("%H:%M:%S") if rem < 86400.0 else eta_dt.strftime("%m-%d %H:%M")
    return f"{format_duration(rem)} (~{clock})"


class FlushFileHandler(logging.FileHandler):
    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


def setup_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    """Create or retrieve a logger with stdout and immediate-flush file output."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "[%(asctime)s][%(levelname)s][%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = FlushFileHandler(str(log_file), encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    return logger


class ProgressTracker:
    """Tracks completed jobs and computes measured-runtime ETA (recent window)."""

    def __init__(self, total_jobs: int, recent_window: int = 10) -> None:
        self.total_jobs = max(1, int(total_jobs))
        self.recent_window = max(1, int(recent_window))
        self.completed = 0
        self.skipped = 0
        self.failed = 0
        self.measured_seconds: list[float] = []
        self.start_time = time.monotonic()

    def record_done(self, elapsed_sec: float | None = None, skipped: bool = False) -> None:
        self.completed += 1
        if skipped:
            self.skipped += 1
        elif elapsed_sec is not None:
            self.measured_seconds.append(float(elapsed_sec))

    def record_failed(self) -> None:
        self.failed += 1

    def format_status(self) -> str:
        done = self.completed + self.failed
        remaining = max(0, self.total_jobs - done)
        if self.measured_seconds and remaining > 0:
            recent = self.measured_seconds[-self.recent_window:]
            avg_s = sum(recent) / len(recent)
            eta_s = avg_s * remaining
            eta_str = format_eta_with_clock(eta_s)
        elif remaining == 0:
            eta_str = "0.0s (done)"
        else:
            eta_str = "N/A"
        pct = 100.0 * done / self.total_jobs
        return (
            f"Progress: {done}/{self.total_jobs} ({pct:.1f}%) | "
            f"done={self.completed} (skipped={self.skipped}) failed={self.failed} | "
            f"ETA={eta_str}"
        )

