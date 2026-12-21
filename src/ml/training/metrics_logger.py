"""Metric logging to JSONL + CSV with optional plots.

The JSONL file is the source of truth (append-only); the CSV is rewritten from
the recorded history so its columns always cover every metric seen so far.
Plotting is optional and lazily imports matplotlib.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.utils.errors import DependencyError
from src.utils.io import atomic_write_text, read_jsonl


class MetricsLogger:
    """Append-only metric logger for a single training run."""

    def __init__(self, log_dir: str | Path, *, model_id: Optional[str] = None) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.model_id = model_id or self.log_dir.name
        self.jsonl_path = self.log_dir / "metrics.jsonl"
        self.csv_path = self.log_dir / "metrics.csv"

    # ------------------------------------------------------------------ #
    def log(self, record: Dict[str, Any]) -> None:
        """Append one record (e.g. an epoch's metrics) to JSONL and CSV."""

        row = dict(record)
        if self.model_id and "model_id" not in row:
            row["model_id"] = self.model_id
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            fh.flush()
        self._rewrite_csv()

    def log_epoch(self, epoch: int, metrics: Dict[str, Any]) -> None:
        self.log({"epoch": int(epoch), **metrics})

    def history(self) -> List[Dict[str, Any]]:
        if not self.jsonl_path.exists():
            return []
        return list(read_jsonl(self.jsonl_path))

    # ------------------------------------------------------------------ #
    def _rewrite_csv(self) -> None:
        rows = self.history()
        if not rows:
            return
        columns: List[str] = []
        for row in rows:
            for key in row.keys():
                if key not in columns:
                    columns.append(key)
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})
        atomic_write_text(self.csv_path, buffer.getvalue())

    def plot(
        self,
        metric_keys: Sequence[str],
        *,
        output_path: Optional[str | Path] = None,
    ) -> Path:
        """Plot the given metrics across epochs (requires matplotlib)."""

        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:  # pragma: no cover - optional dependency
            raise DependencyError(
                "matplotlib is required to plot metrics.",
                hint="Install matplotlib>=3.8 or skip plotting.",
            ) from exc

        rows = self.history()
        epochs = [row.get("epoch", i) for i, row in enumerate(rows)]
        fig, ax = plt.subplots(figsize=(8, 5))
        for key in metric_keys:
            values = [row.get(key) for row in rows]
            if any(v is not None for v in values):
                ax.plot(epochs, values, label=key)
        ax.set_xlabel("epoch")
        ax.set_ylabel("value")
        ax.legend()
        ax.grid(True, alpha=0.3)
        target = Path(output_path) if output_path else self.log_dir / "metrics.png"
        fig.tight_layout()
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


__all__ = ["MetricsLogger"]
