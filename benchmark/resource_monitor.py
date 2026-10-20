"""Method-stage wall-time and host-memory monitoring utilities."""

from __future__ import annotations

import csv
from datetime import datetime
import os
from pathlib import Path
import threading
import time
from typing import Optional


METHOD_RESOURCE_COLUMNS = (
    "dataset",
    "n_cells",
    "n_genes",
    "n_hvg",
    "method",
    "dim",
    "status",
    "start_time",
    "end_time",
    "method_elapsed_sec",
    "method_start_tree_rss_mb",
    "method_peak_tree_rss_mb",
    "method_peak_tree_rss_increment_mb",
    "monitor_scope",
    "sample_interval_sec",
    "error_type",
    "error_message",
)


def initialize_method_resource_log(path: str) -> None:
    """Create or truncate a method-stage resource TSV with a stable header."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=METHOD_RESOURCE_COLUMNS,
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()


def append_method_resource_row(path: str, row: dict) -> None:
    """Append one method-stage resource record to an initialized TSV."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not output_path.exists():
        initialize_method_resource_log(str(output_path))
    clean_row = {column: row.get(column, "") for column in METHOD_RESOURCE_COLUMNS}
    with output_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=METHOD_RESOURCE_COLUMNS,
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writerow(clean_row)


def _read_linux_rss_kb(pid: int) -> Optional[int]:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError):
        return None
    return None


def _read_linux_children(pid: int) -> set[int]:
    children: set[int] = set()
    task_root = Path(f"/proc/{pid}/task")
    try:
        task_dirs = list(task_root.iterdir())
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return children
    for task_dir in task_dirs:
        try:
            text = (task_dir / "children").read_text(encoding="utf-8").strip()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        for value in text.split():
            try:
                children.add(int(value))
            except ValueError:
                continue
    return children


def _linux_process_tree_rss_kb(root_pid: int) -> Optional[int]:
    """Return the concurrent RSS sum for root_pid and its live descendants."""
    if not Path("/proc").is_dir():
        return None
    pending = [int(root_pid)]
    seen: set[int] = set()
    total_kb = 0
    found = False
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        rss_kb = _read_linux_rss_kb(pid)
        if rss_kb is not None:
            total_kb += rss_kb
            found = True
        pending.extend(_read_linux_children(pid) - seen)
    return total_kb if found else None


def _fallback_self_peak_rss_kb() -> Optional[int]:
    """Best-effort fallback when Linux /proc process-tree sampling is unavailable."""
    try:
        import resource

        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys_platform_is_macos():
            value //= 1024
        return value
    except (ImportError, OSError, ValueError):
        return None


def sys_platform_is_macos() -> bool:
    import sys

    return sys.platform == "darwin"


def _kb_to_mb(value: Optional[int]):
    if value is None:
        return "NA"
    return round(float(value) / 1024.0, 2)


def _clean_error_text(error: Optional[BaseException]) -> str:
    if error is None:
        return ""
    return " ".join(str(error).replace("\t", " ").splitlines())


class MethodResourceMonitor:
    """Sample host RSS for the current process tree during one method stage."""

    def __init__(self, sample_interval_sec: float = 0.2, root_pid: Optional[int] = None):
        if sample_interval_sec <= 0:
            raise ValueError("sample_interval_sec must be positive.")
        self.sample_interval_sec = float(sample_interval_sec)
        self.root_pid = int(root_pid or os.getpid())
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._start_perf = 0.0
        self._start_time = ""
        self._start_rss_kb: Optional[int] = None
        self._peak_rss_kb: Optional[int] = None
        self._monitor_scope = "unavailable"

    def _read_rss_kb(self) -> Optional[int]:
        value = _linux_process_tree_rss_kb(self.root_pid)
        if value is not None:
            self._monitor_scope = "linux_process_tree_current_rss"
            return value
        value = _fallback_self_peak_rss_kb()
        if value is not None:
            self._monitor_scope = "self_process_lifetime_peak_rss_fallback"
        return value

    def _sample(self) -> None:
        value = self._read_rss_kb()
        if value is None:
            return
        with self._lock:
            if self._peak_rss_kb is None or value > self._peak_rss_kb:
                self._peak_rss_kb = value

    def _sample_loop(self) -> None:
        while not self._stop_event.wait(self.sample_interval_sec):
            self._sample()

    def start(self) -> None:
        self._start_time = datetime.now().astimezone().isoformat(timespec="seconds")
        self._start_perf = time.perf_counter()
        self._start_rss_kb = self._read_rss_kb()
        self._peak_rss_kb = self._start_rss_kb
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self, status: str, error: Optional[BaseException] = None) -> dict:
        self._sample()
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.sample_interval_sec * 2))
        self._sample()
        elapsed = time.perf_counter() - self._start_perf
        end_time = datetime.now().astimezone().isoformat(timespec="seconds")
        if self._start_rss_kb is None or self._peak_rss_kb is None:
            increment_mb = "NA"
        else:
            increment_mb = round(max(0, self._peak_rss_kb - self._start_rss_kb) / 1024.0, 2)
        return {
            "status": status,
            "start_time": self._start_time,
            "end_time": end_time,
            "method_elapsed_sec": round(elapsed, 6),
            "method_start_tree_rss_mb": _kb_to_mb(self._start_rss_kb),
            "method_peak_tree_rss_mb": _kb_to_mb(self._peak_rss_kb),
            "method_peak_tree_rss_increment_mb": increment_mb,
            "monitor_scope": self._monitor_scope,
            "sample_interval_sec": self.sample_interval_sec,
            "error_type": type(error).__name__ if error is not None else "",
            "error_message": _clean_error_text(error),
        }
