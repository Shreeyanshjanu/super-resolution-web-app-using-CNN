"""Download SEN2NAIP cross-sensor pairs, clean and harmonise them.

    python -m training.prepare_dataset --raw /kaggle/temp/raw --out /kaggle/temp/sen2naip
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from training.data import download, prepare


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = p.parse_args(argv)
    if not a.skip_download:
        print("Downloading SEN2NAIP cross-sensor (2.2 GB)...", flush=True)
        download(a.raw)
    print("Quality control + harmonisation...", flush=True)
    print(json.dumps(prepare(a.raw, a.out, a.workers), indent=2))


if __name__ == "__main__":
    main()
