"""Breast-level cohort: quality control, labels and the fit / validation / calibration / test partitions.

usage: python scripts/01_build_cohort.py --png-dir data/vindr-mammo-png-0.15mm --work work
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from boxcontra.cli import parser, setup  # noqa: E402
from boxcontra.cohort import build_cohort  # noqa: E402

if __name__ == "__main__":
    args, cfg, layout = setup(parser(__doc__.splitlines()[0], png=True))
    c = build_cohort(args.png_dir, cfg)
    layout.root.mkdir(parents=True, exist_ok=True)
    c.to_csv(layout.cohort, index=False)
    inc = c[c.qc_status == "included"]
    print(inc.groupby("partition").agg(breasts=("breast_id", "size"), studies=("study_id", "nunique"),
                                       positive=("birads", lambda b: int((b >= 4).sum()))).to_string())
    print("excluded breasts:", int((c.qc_status != "included").sum()))
