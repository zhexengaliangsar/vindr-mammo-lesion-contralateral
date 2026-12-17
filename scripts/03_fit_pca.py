"""PCA of the frozen tile features (768 -> 384 dimensions), fitted on 200,000 random development tiles with
foreground >= 25%. Test images are not used.

usage: python scripts/03_fit_pca.py --work work
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from boxcontra.cli import parser, setup  # noqa: E402
from boxcontra.features import fit_pca  # noqa: E402

if __name__ == "__main__":
    args, cfg, layout = setup(parser(__doc__.splitlines()[0]))
    fc = cfg["features"]
    z = np.load(layout.tiles)
    ids, off, fg = z["ids"].astype(str), z["offsets"], z["fg"]
    c = pd.read_csv(layout.cohort)
    dev_images = set(c[c.partition.isin(cfg["data"]["dev_partitions"])][["cc_image_id", "mlo_image_id"]].values.ravel())
    rows = np.concatenate([np.arange(off[i], off[i + 1]) for i, k in enumerate(ids) if k in dev_images])
    rows = rows[fg[rows] >= cfg["tiles"]["min_foreground"]]
    rng = np.random.default_rng(fc["pca_seed"])
    rows = np.sort(rng.choice(rows, min(fc["pca_sample"], len(rows)), replace=False))
    mean, comp = fit_pca(np.load(layout.features, mmap_mode="r"), rows, fc["pca_dims"])
    np.savez(layout.pca, mean=mean, comp=comp)
    print("PCA fitted on", len(rows), "development tiles")
