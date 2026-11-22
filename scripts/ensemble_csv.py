"""Average several submission CSVs into one ensemble submission.

An ensemble is just the mean of the members' predictions, and a submission CSV
*is* a model's predictions on the test set. So averaging the CSVs is a complete
ensemble, with no checkpoints, no GPU and no re-inference needed. Useful when the
members were trained in different places (e.g. separate Kaggle runs) and you only
have the submission files.

    python scripts/ensemble_csv.py a.csv b.csv c.csv --out submissions/ensemble.csv
    python scripts/ensemble_csv.py a.csv b.csv --weights 2,1 --out submissions/ens.csv

Every input must have the same image_id set and an `image_id` + `usability`
column (the competition's submission format). The output is clipped to [0, 1].
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "usability"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+", help="two or more submission CSVs to average")
    ap.add_argument("--out", required=True, help="where to write the ensemble CSV")
    ap.add_argument("--weights", default=None,
                    help="optional comma-separated weights, one per CSV (default: equal)")
    a = ap.parse_args()

    if len(a.csvs) < 2:
        raise SystemExit("give at least two CSVs to average")

    frames = [pd.read_csv(c).set_index("image_id")[TARGET] for c in a.csvs]
    # align on image_id; every member must cover the same ids
    ids = frames[0].index
    for c, f in zip(a.csvs, frames, strict=True):
        if set(f.index) != set(ids):
            raise SystemExit(f"{c} has a different image_id set than {a.csvs[0]}")

    mat = np.column_stack([f.loc[ids].to_numpy() for f in frames])  # (N, members)

    if a.weights:
        w = np.array([float(x) for x in a.weights.split(",")], dtype=float)
        if len(w) != len(a.csvs):
            raise SystemExit(f"got {len(w)} weights for {len(a.csvs)} CSVs")
        w = w / w.sum()
        pred = mat @ w
    else:
        pred = mat.mean(axis=1)

    out = pd.DataFrame({"image_id": ids, TARGET: np.clip(pred, 0, 1).round(5)})
    dst = Path(a.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst, index=False)
    print(f"averaged {len(a.csvs)} submissions ({'weighted' if a.weights else 'equal'}) "
          f"-> {dst}  ({len(out)} rows, mean {pred.mean():.4f}, sd {pred.std():.4f})")


if __name__ == "__main__":
    main()
