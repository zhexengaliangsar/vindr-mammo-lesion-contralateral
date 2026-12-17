"""Contralateral feature predictors with cross-fitting (CONTRA) and the random-reference predictor (RANDREF).

CONTRA: one predictor per development CV fold j, trained on the development breasts outside fold j; a development
breast takes the residual of the predictor that did not see it, and a test breast the mean residual of the five.
RANDREF: one predictor in which every breast is compared with the opposite breast of a randomly assigned breast;
it is trained on all development breasts (no labels are used) and gives the residuals of every breast.

usage: python scripts/05_train_predictors.py --work work
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from boxcontra.cli import parser, setup  # noqa: E402
from boxcontra.cohort import load_cohort  # noqa: E402
from boxcontra.mil import TileBags  # noqa: E402
from boxcontra.predictor import crossfit, train_predictor  # noqa: E402


def save(path, Z, V):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"Z": Z, "V": V}, path)


if __name__ == "__main__":
    ap = parser(__doc__.splitlines()[0])
    ap.add_argument("--only", choices=["contra", "randref"], default=None)
    args, cfg, layout = setup(ap)
    c = load_cohort(layout.cohort, cfg)
    bags = TileBags(c, layout.tiles, layout.features, layout.pca, cfg, args.device)
    if args.only in (None, "contra"):
        parts = []
        for j in range(cfg["cv"]["folds"]):
            f = layout.residual(f"contra_fold{j}")
            if not f.exists():
                print(f"CONTRA predictor without fold {j}", flush=True)
                Z, V, best = train_predictor(bags, cfg, exclude_fold=j)
                save(f, Z, V)
            d = torch.load(f)
            parts.append((d["Z"], d["V"]))
        Z, V = crossfit(parts, c.fold.to_numpy())
        save(layout.residual("contra"), Z, V)
        print("saved", layout.residual("contra"))
    if args.only in (None, "randref"):
        print("RANDREF predictor", flush=True)
        Z, V, best = train_predictor(bags, cfg, random_reference=True)
        save(layout.residual("randref"), Z, V)
        print("saved", layout.residual("randref"))
