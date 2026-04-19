"""
Run Stage 1 on every subject .npy under EEG/EEG and save (N, 62, 100) arrays.

Usage (from eeg-data root):
  python scripts/run_stage1_all_subjects.py
  python scripts/run_stage1_all_subjects.py --input-dir EEG/EEG --output-dir processed/stage1

Optional test on one file:
  python scripts/run_stage1_all_subjects.py --only sub2.npy
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocess.stage1 import preprocess_session  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1 all subjects → saved .npy windows")
    p.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "EEG" / "EEG",
        help="Folder containing sub*.npy files",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "processed" / "stage1",
        help="Where to write stage1_<name>.npy",
    )
    p.add_argument(
        "--only",
        type=str,
        default=None,
        help="If set, process only this filename (e.g. sub2.npy)",
    )
    args = p.parse_args()

    input_dir: Path = args.input_dir.resolve()
    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)

    files = sorted(input_dir.glob("*.npy"))
    if args.only:
        files = [input_dir / args.only]
        if not files[0].is_file():
            raise FileNotFoundError(files[0])

    if not files:
        raise FileNotFoundError(f"No .npy files in {input_dir}")

    print("Input dir:", input_dir)
    print("Output dir:", output_dir)
    print("Files:", len(files))

    for i, path in enumerate(files):
        t0 = time.perf_counter()
        eeg = np.load(path)
        windows, meta = preprocess_session(eeg)
        out_name = f"stage1_{path.stem}.npy"
        out_path = output_dir / out_name
        np.save(out_path, windows)
        dt = time.perf_counter() - t0
        print(
            f"[{i + 1}/{len(files)}] {path.name} -> {out_name}  "
            f"shape={windows.shape}  windows={meta['total_windows']}  {dt:.1f}s"
        )

    print("Done.")


if __name__ == "__main__":
    main()
