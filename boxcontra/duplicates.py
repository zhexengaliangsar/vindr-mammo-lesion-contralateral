"""Screen for near-identical studies (copies).

Every image of an included breast is reduced to a 32 x 48 px thumbnail (PIL box filter, float64). Two images of the
same laterality and view from different studies are a match when the root-mean-square grey-level difference of their
thumbnails is below the threshold (2.0 grey levels). Study pairs with at least one matching image are reported.
"""
import concurrent.futures
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .io import read_gray_png


def thumbnail(path, width: int, height: int) -> np.ndarray:
    gray = read_gray_png(Path(path).read_bytes())
    return np.asarray(Image.fromarray(gray).resize((width, height), Image.BOX), np.float64).ravel()


def find_duplicate_studies(cohort: pd.DataFrame, png_dir, cfg: dict, workers: int = 8) -> pd.DataFrame:
    """Study pairs (study_a < study_b) with the number of matching images and the largest matching RMS."""
    dc = cfg["duplicates"]
    png_dir = Path(png_dir)
    img = pd.concat([cohort[["study_id", "laterality", f"{v}_image_id"]].rename(columns={f"{v}_image_id": "image_id"}).assign(view=v)
                     for v in ["cc", "mlo"]], ignore_index=True)
    paths = [png_dir / "images" / s / f"{i}.png" for s, i in zip(img.study_id, img.image_id)]
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        TH = np.stack(list(pool.map(lambda p: thumbnail(p, dc["thumb_width"], dc["thumb_height"]), paths)))
    rows = []
    for _, g in img.groupby(["laterality", "view"]):
        gi = g.index.to_numpy()
        X, st = TH[gi], g.study_id.to_numpy()
        sq = (X**2).sum(1)
        for s0 in range(0, len(gi), 1024):
            d = np.sqrt(np.clip(sq[s0 : s0 + 1024, None] + sq[None, :] - 2 * X[s0 : s0 + 1024] @ X.T, 0, None) / X.shape[1])
            d[st[s0 : s0 + 1024, None] == st[None, :]] = np.inf
            for a, b in zip(*np.nonzero(d < dc["rms_threshold"])):
                if gi[a + s0] < gi[b]:
                    sa, sb = st[a + s0], st[b]
                    rows.append((min(sa, sb), max(sa, sb), float(d[a, b])))
    pairs = pd.DataFrame(rows, columns=["study_a", "study_b", "rms"])
    return pairs.groupby(["study_a", "study_b"]).agg(images=("rms", "size"), rms_max=("rms", "max")).reset_index()
