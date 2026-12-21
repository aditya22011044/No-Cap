#!/usr/bin/env python3
"""Thin CLI over :func:`src.data.audit.run_audit`.

Runs the dataset audit and prints the artifact paths that were written. Heavy
steps (network catalog lookups, media hashing) remain opt-in via the flags.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.audit import run_audit  # noqa: E402


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the NO-CAP AI dataset audit.")
    parser.add_argument("--data-root", default=None, help="directory containing dataset folders.")
    parser.add_argument("--output-dir", default=None, help="output dir (default artifacts/dataset_audit).")
    parser.add_argument(
        "--include-catalog",
        action="store_true",
        help="query the remote Kaggle catalog (requires network/credentials).",
    )
    parser.add_argument(
        "--sample-size", type=int, default=20, help="records to normalise per dataset (sampled validation)."
    )
    parser.add_argument(
        "--include-leakage",
        action="store_true",
        help="hash media files to detect duplicates (expensive).",
    )
    args = parser.parse_args(argv)

    written = run_audit(
        data_root=args.data_root,
        output_dir=args.output_dir,
        include_catalog=args.include_catalog,
        sample_size=args.sample_size,
        include_leakage=args.include_leakage,
    )

    print(f"Dataset audit complete: {len(written)} artifacts written.")
    for name in sorted(written):
        print(f"  {name}: {written[name]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
