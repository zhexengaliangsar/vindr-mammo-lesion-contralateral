"""Five-fold cross-validation of the ABMIL, CONTRA and RANDREF heads on the development partitions.

For fold f and seed s the head is trained on the other four folds minus an inner validation set (inner fold 0 of a
seven-fold study split, seed s) used for early stopping, with training seed 100 s + f. Writes
<work>/cv/<model>.npy, [seeds, breasts] P(BI-RADS >= 4), NaN outside the development partitions.

usage: python scripts/06_cv_heads.py --work work [--models abmil contra randref]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from boxcontra.cli import parser, setup  # noqa: E402
from boxcontra.cohort import load_cohort  # noqa: E402
from boxcontra.io import save_npy_atomic  # noqa: E402
from boxcontra.mil import TileBags, cv_heads, make_head  # noqa: E402
from boxcontra.stats import auroc  # noqa: E402

if __name__ == "__main__":
    ap = parser(__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=["abmil", "contra", "randref"], choices=["abmil", "contra", "randref"])
    args, cfg, layout = setup(ap)
    c = load_cohort(layout.cohort, cfg)
    bags = TileBags(c, layout.tiles, layout.features, layout.pca, cfg, args.device)
    dev = c.dev.to_numpy()
    y = c.y.to_numpy()
    for name in args.models:
        preds = cv_heads(make_head(name, bags, layout, cfg), bags, cfg["heads"]["cv_seeds"], cfg)
        save_npy_atomic(layout.cv_head(name), preds)
        print(name, "out-of-fold AUROC per seed", [round(auroc(y[dev], p[dev]), 4) for p in preds], flush=True)
