"""Final ABMIL, CONTRA and RANDREF heads: trained on the fit partition, early stopping on the validation partition,
seeds 17, 42 and 2026; P(BI-RADS >= 4) of every test breast is written to <work>/test/<model>_<seed>.npy.

usage: python scripts/09_test_heads.py --work work [--models abmil contra randref]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from boxcontra.cli import parser, setup  # noqa: E402
from boxcontra.cohort import load_cohort  # noqa: E402
from boxcontra.io import save_npy_atomic  # noqa: E402
from boxcontra.mil import TileBags, make_head, train_head  # noqa: E402

if __name__ == "__main__":
    ap = parser(__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=["abmil", "contra", "randref"], choices=["abmil", "contra", "randref"])
    args, cfg, layout = setup(ap)
    c = load_cohort(layout.cohort, cfg)
    bags = TileBags(c, layout.tiles, layout.features, layout.pca, cfg, args.device)
    part = c.partition.to_numpy()
    fit, val, test = (np.flatnonzero(part == p) for p in ["fit", "validation", "test"])
    for name in args.models:
        make = make_head(name, bags, layout, cfg)
        for seed in cfg["heads"]["test_seeds"]:
            out = layout.test_head(name, seed)
            if out.exists():
                continue
            p, _ = train_head(make, bags, fit, val, test, seed=seed, cfg=cfg)
            save_npy_atomic(out, p)
            print("saved", out, flush=True)
