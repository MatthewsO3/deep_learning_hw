"""Pool the four fold runs of one experiment into a single out-of-fold RMSE.

    python scripts/oof.py models/reference

Each fold run (python -m src.train --fold k) wrote a *_val.csv: its predictions
for the photographs it did not train on. The four files together cover every
training photograph exactly once, so pooling their rows gives one honest score
for the whole experiment, with no leaderboard submission spent.

The folds differ in size, so the pooled score is one RMSE computed over all the
rows at once, not the mean of the four per-fold RMSEs. Only the rows with
eval_ok == 1 count, the same photographs train.py reports its fold score on.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "usability"


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser(description="Out-of-fold RMSE for a models/<name> folder")
    ap.add_argument("folder", help="the --out folder of an experiment, e.g. models/reference")
    a = ap.parse_args()

    folder = Path(a.folder)
    files = sorted(folder.glob("*_val.csv"))
    if len(files) != 4:
        print(f"{folder}: found {len(files)} *_val.csv files, expected 4", file=sys.stderr)
        return 1

    frames = []
    for f in files:
        df = pd.read_csv(f)
        ok = df[df["eval_ok"] == 1]
        print(f"{f.name}: RMSE {rmse(ok[TARGET], ok['pred']):.4f} on {len(ok)}")
        frames.append(ok)

    pooled = pd.concat(frames, ignore_index=True)
    print(f"out-of-fold RMSE {rmse(pooled[TARGET], pooled['pred']):.4f} on {len(pooled)} photographs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
