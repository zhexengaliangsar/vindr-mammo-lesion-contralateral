"""Tile every view of the included breasts and encode the tiles with frozen DINOv2 ViT-B/14.

Writes <work>/tiles.npz (image ids in sorted order, tile coordinates, foreground fractions, breast boxes, PNG shapes)
and <work>/features_vitb14.npy ([n_tiles, 768] float16, mean of the patch tokens). Each image is encoded in batches
of at most 128 of its own tiles.

usage: python scripts/02_tiles_and_features.py --png-dir data/vindr-mammo-png-0.15mm --work work
"""
import concurrent.futures
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from boxcontra.cli import parser, setup  # noqa: E402
from boxcontra.features import encode_tiles, load_dinov2  # noqa: E402
from boxcontra.io import load_png  # noqa: E402
from boxcontra.tiles import foreground, make_tiles  # noqa: E402


def tile_image(job, png_dir, tc):
    study, image = job
    gray = load_png(png_dir, study, image)
    if gray.size == 0 or np.ptp(gray) == 0:
        raise ValueError("empty or constant PNG")
    box, mask, s, _ = foreground(gray)
    tiles, xyxy, fg = make_tiles(gray, box, mask, s, tc["size"], tc["stride"], tc["min_foreground"], tc["max_tiles_cached"])
    return tiles, xyxy, fg, np.asarray(box, np.int32), np.asarray(gray.shape, np.int32)


if __name__ == "__main__":
    args, cfg, layout = setup(parser(__doc__.splitlines()[0], png=True, hub=True))
    tc, fc = cfg["tiles"], cfg["features"]
    c = pd.read_csv(layout.cohort)
    c = c[c.qc_status == "included"]
    study_of = {**dict(zip(c.cc_image_id, c.study_id)), **dict(zip(c.mlo_image_id, c.study_id))}
    ids = np.array(sorted(study_of))
    enc = load_dinov2(fc["frozen_backbone"], fc["hub_commit"], args.hub_dir, args.device).eval()
    feats, xyxy, fg, boxes, shapes, offsets = [], [], [], [], [], [0]
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        jobs = [(study_of[i], i) for i in ids]
        for k, (tiles, xy, f, box, shape) in enumerate(pool.map(lambda j: tile_image(j, args.png_dir, tc), jobs)):
            for s in range(0, len(tiles), fc["encode_batch"]):
                feats.append(encode_tiles(enc, tiles[s : s + fc["encode_batch"]], args.device).astype(np.float16))
            xyxy.append(xy), fg.append(f.astype(np.float16)), boxes.append(box), shapes.append(shape)
            offsets.append(offsets[-1] + len(tiles))
            if k % 1000 == 0:
                print(f"{k}/{len(ids)} images", flush=True)
    layout.root.mkdir(parents=True, exist_ok=True)
    np.savez(layout.tiles, ids=ids, xyxy=np.concatenate(xyxy), fg=np.concatenate(fg), offsets=np.array(offsets, np.int64),
             breast_box=np.stack(boxes), png_shape=np.stack(shapes))
    np.save(layout.features, np.concatenate(feats))
    print(len(ids), "images,", offsets[-1], "tiles")
