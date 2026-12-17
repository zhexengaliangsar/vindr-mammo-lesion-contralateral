"""Crop bank for LOCAL and the two grafting variants (development partitions only).

Item kinds, each stored as uint8 crops in one flat binary file with a CSV index:
  neg          320 x 320 px crops centred on cached tiles (foreground >= 0.25) of BI-RADS 1-2 breasts, and of
               BI-RADS 4-5 breasts away from every box (only views that carry a BI-RADS 4-5 box); at most 6 per view.
  pos          square context crop around each BI-RADS 4-5 box (side max(320, 1.2 * box side + 192) px), with all boxes
               of the image in crop coordinates (label 1 = BI-RADS 4-5, 2 = other finding, ignored in the loss).
  graft_own    graft / sham / untouched-recipient triples: the lesion patch of a BI-RADS 4-5 breast is blended into the
               woman's own BI-RADS 1-2 opposite breast (same view, mirrored, at the mirrored normalised position).
  graft_other  graft / sham pairs: the same patch blended into a random BI-RADS 1-2 breast of another woman with the
               same density and view, opposite laterality, from the same CV fold as the donor.
The sham is a healthy patch of the same size from the donor image, blended with the identical procedure.
"""
from __future__ import annotations

import concurrent.futures
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .cohort import DEV_PARTS, finding_boxes
from .io import load_png
from .tiles import chest_wall_left

KINDS = ["neg", "pos", "graft_own", "graft_other"]


# ---------------------------------------------------------------- geometry and blending
def cut(gray: np.ndarray, cx: float, cy: float, h: int, w: int):
    """h x w crop centred at (cx, cy), zero padded outside the image; returns the crop and its top-left corner."""
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    out = np.zeros((h, w), np.uint8)
    H, W = gray.shape
    a, b, c, d = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if c > a and d > b:
        out[b - y0 : d - y0, a - x0 : c - x0] = gray[b:d, a:c]
    return out, x0, y0


def coverage(gray: np.ndarray, x0: int, y0: int, h: int, w: int, fg_grey: int) -> float:
    """Fraction of pixels above fg_grey in the h x w window; 0 if the window leaves the image."""
    if not (x0 >= 0 and y0 >= 0 and x0 + w <= gray.shape[1] and y0 + h <= gray.shape[0]):
        return 0.0
    return float((gray[y0 : y0 + h, x0 : x0 + w] > fg_grey).mean())


def overlaps(rect, boxes: pd.DataFrame | None, pad: float) -> bool:
    """True if rect (x0, y0, x1, y1) intersects any box enlarged by pad px."""
    if boxes is None or len(boxes) == 0:
        return False
    x0, y0, x1, y1 = rect
    return bool(((boxes.x0.to_numpy() - pad < x1) & (boxes.x1.to_numpy() + pad > x0)
                 & (boxes.y0.to_numpy() - pad < y1) & (boxes.y1.to_numpy() + pad > y0)).any())


def feather(h: int, w: int, ramp: float) -> np.ndarray:
    """Weight 1 in the core and a cosine ramp to 0 over `ramp` px towards the patch edge."""
    yy = np.minimum(np.arange(h), np.arange(h)[::-1])[:, None]
    xx = np.minimum(np.arange(w), np.arange(w)[::-1])[None, :]
    t = np.clip(np.minimum(yy, xx).astype(np.float32) / ramp, 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * t)


def plane(img: np.ndarray, m: np.ndarray, full: np.ndarray) -> np.ndarray:
    """Least-squares plane a + b x + c y fitted on pixels m; the mean over `full` if m has fewer than 30 pixels."""
    yy, xx = np.nonzero(m)
    H, W = img.shape
    if len(xx) < 30:
        return np.full((H, W), img[full].mean() if full.any() else 0.0, np.float32)
    A = np.stack([np.ones_like(xx), xx, yy], 1).astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, img[m].astype(np.float64), rcond=None)
    Y, X = np.mgrid[0:H, 0:W]
    return (coef[0] + coef[1] * X + coef[2] * Y).astype(np.float32)


def blend(ctx: np.ndarray, patch: np.ndarray, px: int, py: int, ramp: float, fg_grey: int) -> np.ndarray:
    """Blend `patch` into `ctx` with its top-left corner at (px, py). The background plane of the patch, fitted on its
    feather ring, is replaced by the plane of the recipient region; the patch is then alpha-blended with the cosine
    feather times the smaller of the two Gaussian-softened (sigma 4 px) foreground masks, restricted to recipient
    foreground. Used identically for graft and sham. Returns a new uint8 crop."""
    h, w = patch.shape
    R = ctx[py : py + h, px : px + w].astype(np.float32)
    D = patch.astype(np.float32)
    fd, fr = D > fg_grey, R > fg_grey
    soft = lambda m: cv2.GaussianBlur(m.astype(np.float32), (0, 0), 4)
    wgt = feather(h, w, ramp) * np.minimum(soft(fd), soft(fr)) * fr
    ring = feather(h, w, ramp) < 1
    Dn = D - plane(D, ring & fd, fd) + plane(R, ring & fr, fr)
    out = ctx.copy()
    out[py : py + h, px : px + w] = np.clip((1 - wgt) * R + wgt * Dn + 0.5, 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------- builder
class BankBuilder:
    """Holds the cohort, tile cache and boxes needed by `process_study`."""

    def __init__(self, cohort: pd.DataFrame, tiles_npz, png_dir, dup: dict, cfg: dict):
        self.c = cohort
        self.png_dir = Path(png_dir)
        self.dup = dup
        self.bc = cfg["bank"]
        self.min_fg = cfg["tiles"]["min_foreground"]
        z = np.load(tiles_npz)
        self.tid = {k: i for i, k in enumerate(z["ids"].astype(str))}
        self.xyxy, self.offs, self.fg = z["xyxy"], z["offsets"], z["fg"].astype(np.float32)
        self.bbox, self.shape = z["breast_box"], z["png_shape"]
        bx = finding_boxes(cohort, png_dir)
        bx = bx[bx.partition.isin(DEV_PARTS)].reset_index(drop=True)
        bx["box_id"] = np.arange(len(bx))
        self.by_img = {k: g for k, g in bx.groupby("image_id")}
        dev = cohort[cohort.dev].reset_index().rename(columns={"index": "b"})
        neg = dev[dev.birads <= 2]
        self.pool = {k: g.b.to_numpy() for k, g in neg.groupby(["fold", "density", "laterality"])}
        self.pool_any_density = {k: g.b.to_numpy() for k, g in neg.groupby(["fold", "laterality"])}

    def wall_left(self, img: str) -> bool:
        i = self.tid[img]
        return chest_wall_left(self.bbox[i], self.shape[i])

    def tile_centres(self, img: str) -> np.ndarray:
        i = self.tid[img]
        a, b = self.offs[i], self.offs[i + 1]
        t = self.xyxy[a:b][self.fg[a:b] >= self.min_fg]
        return np.stack([(t[:, 0] + t[:, 2]) / 2, (t[:, 1] + t[:, 3]) / 2], 1)

    def recipient_point(self, don_img, rec_img, cx, cy, rec_gray, ph, pw, need, rng):
        """Top-left corner of the patch in the recipient: the donor patch centre in normalised breast-box coordinates
        (u from the chest wall, v vertical) mapped to the recipient breast box, plus uniform jitter of +-24 px; the
        radius grows by 6 px per attempt after 10 attempts (80 in total) until the patch lies inside the image with
        foreground coverage >= need. Returns (x, y, distance from the mapped point) or None."""
        i, j = self.tid[don_img], self.tid[rec_img]
        x0, y0, x1, y1 = self.bbox[i]
        u = (cx - x0) / max(x1 - x0, 1) if self.wall_left(don_img) else (x1 - cx) / max(x1 - x0, 1)
        v = (cy - y0) / max(y1 - y0, 1)
        X0, Y0, X1, Y1 = self.bbox[j]
        rx = X0 + u * (X1 - X0) if self.wall_left(rec_img) else X1 - u * (X1 - X0)
        ry = Y0 + v * (Y1 - Y0)
        jit, fg_grey = self.bc["graft_jitter"], self.bc["foreground_grey"]
        for att in range(80):
            r = jit if att < 10 else jit + 6 * (att - 9)
            qx, qy = rx + rng.uniform(-r, r), ry + rng.uniform(-r, r)
            tx, ty = int(round(qx - pw / 2)), int(round(qy - ph / 2))
            tx, ty = int(np.clip(tx, 0, rec_gray.shape[1] - pw)), int(np.clip(ty, 0, rec_gray.shape[0] - ph))
            if coverage(rec_gray, tx, ty, ph, pw, fg_grey) >= need:
                return tx, ty, float(np.hypot(tx + pw / 2 - rx, ty + ph / 2 - ry))
        return None

    def sham_patch(self, gray, img, ph, pw, cov_target, lcx, lcy, rng):
        """Healthy patch of the lesion patch size from the donor image: at least 32 px from every box, foreground
        coverage within 0.03 of the lesion patch, and as close to the lesion as possible (search radius from
        0.8 times the patch side, growing by 1% of the side per attempt, 800 attempts). None if not found."""
        g = self.by_img.get(img)
        s0 = max(ph, pw)
        for att in range(800):
            r = s0 * (0.8 + 0.01 * att)
            ang = rng.uniform(0, 2 * np.pi)
            rad = rng.uniform(0.5 * min(r, s0), r)
            cx, cy = lcx + rad * np.cos(ang), lcy + rad * np.sin(ang)
            tx, ty = int(round(cx - pw / 2)), int(round(cy - ph / 2))
            tx, ty = int(np.clip(tx, 0, gray.shape[1] - pw)), int(np.clip(ty, 0, gray.shape[0] - ph))
            if overlaps((tx, ty, tx + pw, ty + ph), g, self.bc["sham_box_margin"]):
                continue
            if abs(coverage(gray, tx, ty, ph, pw, self.bc["foreground_grey"]) - cov_target) <= 0.03:
                return gray[ty : ty + ph, tx : tx + pw].copy()
        return None

    def process_study(self, sid: str):
        """All bank items of one development study. Deterministic: rng = default_rng([seed, first 8 hex digits of
        the study id]). Returns a list of (kind, index row, crops, rects) and skip counts."""
        c, bc = self.c, self.bc
        fg_grey = bc["foreground_grey"]
        rng = np.random.default_rng([bc["seed"], int(sid[:8], 16)])
        rows = c.index[c.study_id == sid]
        own = {}
        study_ids = c.study_id.to_numpy()

        def own_png(img):
            if img not in own:
                own[img] = load_png(self.png_dir, sid, img)
            return own[img]

        out = []
        stats = {"skip_donor_coverage": 0, "skip_place_graft_own": 0, "skip_place_graft_other": 0, "skip_sham": 0,
                 "graft_other_density_fallback": 0}
        for b in rows:
            r = c.loc[b]
            for vi, vk in enumerate(["cc_image_id", "mlo_image_id"]):
                img = r[vk]
                g = self.by_img.get(img)
                h45 = g[g.fb >= 4] if g is not None else None
                if r.birads <= 2:
                    src_ok = True
                elif r.birads >= 4:
                    src_ok = h45 is not None and len(h45) > 0
                else:  # BI-RADS 3 breasts give no crops
                    src_ok = False
                if not src_ok:
                    continue
                gr = own_png(img)
                cen = self.tile_centres(img)
                n = 0
                for k in rng.permutation(len(cen)):
                    cx, cy = cen[k]
                    half = bc["negative_context"] / 2
                    if overlaps((cx - half, cy - half, cx + half, cy + half), g, bc["box_margin_overlap"]):
                        continue
                    crop, _, _ = cut(gr, cx, cy, bc["negative_context"], bc["negative_context"])
                    out.append(("neg", dict(study_id=sid, breast=b, view=vi, image_id=img), [crop], []))
                    n += 1
                    if n >= bc["negatives_per_image"]:
                        break
                if r.birads < 4:
                    continue
                for bx in h45.itertuples():
                    side = max(bx.x1 - bx.x0, bx.y1 - bx.y0)
                    S = int(max(320, 1.2 * side + 192)) // 2 * 2
                    crop, ox, oy = cut(gr, (bx.x0 + bx.x1) / 2, (bx.y0 + bx.y1) / 2, S, S)
                    rects = [(q.x0 - ox, q.y0 - oy, q.x1 - ox, q.y1 - oy, 1 if q.fb >= 4 else 2) for q in g.itertuples()]
                    out.append(("pos", dict(study_id=sid, breast=b, view=vi, image_id=img, box_id=bx.box_id, box_side=bx.side), [crop], rects))
                    ct = r.contra
                    if ct < 0 or c.birads[ct] > 2:  # grafting needs a BI-RADS 1-2 opposite breast
                        continue
                    M = int(max(24, 0.25 * side))  # patch margin around the box = feather width, px
                    lx0, ly0 = max(0, int(np.floor(bx.x0)) - M), max(0, int(np.floor(bx.y0)) - M)
                    lx1, ly1 = min(gr.shape[1], int(np.ceil(bx.x1)) + M), min(gr.shape[0], int(np.ceil(bx.y1)) + M)
                    ph, pw = ly1 - ly0, lx1 - lx0
                    cov_d = coverage(gr, lx0, ly0, ph, pw, fg_grey)
                    if cov_d < bc["min_donor_coverage"]:
                        stats["skip_donor_coverage"] += 1
                        continue
                    need = max(bc["min_donor_coverage"], cov_d - 0.03)
                    lesion = gr[ly0:ly1, lx0:lx1]
                    inner = (bx.x0 - lx0, bx.y0 - ly0, bx.x1 - lx0, bx.y1 - ly0)
                    for kind in ["graft_own", "graft_other"]:
                        for kb in range(bc["bakes_per_box"]):
                            if kind == "graft_own":
                                rb = ct
                            else:
                                excl = list(self.dup.get(sid, set()))
                                cand = self.pool.get((r.fold, r.density, c.laterality[ct]), np.array([], int))
                                cand = cand[(study_ids[cand] != sid) & ~np.isin(study_ids[cand], excl)]
                                if len(cand) < 5:
                                    stats["graft_other_density_fallback"] += 1
                                    cand = self.pool_any_density[(r.fold, c.laterality[ct])]
                                    cand = cand[(study_ids[cand] != sid) & ~np.isin(study_ids[cand], excl)]
                                rb = int(rng.choice(cand))
                            rimg = c.loc[rb, vk]
                            rgray = own_png(rimg) if kind == "graft_own" else load_png(self.png_dir, study_ids[rb], rimg)
                            pl = self.recipient_point(img, rimg, (lx0 + lx1) / 2, (ly0 + ly1) / 2, rgray, ph, pw, need, rng)
                            if pl is None:
                                stats["skip_place_" + kind] += 1
                                continue
                            tx, ty, dist = pl
                            sham = self.sham_patch(gr, img, ph, pw, cov_d, (lx0 + lx1) / 2, (ly0 + ly1) / 2, rng)
                            if sham is None:
                                stats["skip_sham"] += 1
                                continue
                            flip = self.wall_left(img) != self.wall_left(rimg)
                            les, shm = (lesion[:, ::-1], sham[:, ::-1]) if flip else (lesion, sham)
                            ix0, iy0, ix1, iy1 = inner
                            if flip:
                                ix0, ix1 = pw - ix1, pw - ix0
                            S = int(max(320, max(ph, pw) + 128)) // 2 * 2
                            ctx, ox, oy = cut(rgray, tx + pw / 2, ty + ph / 2, S, S)
                            px, py = tx - ox, ty - oy
                            crops = [blend(ctx, les, px, py, float(M), fg_grey), blend(ctx, shm, px, py, float(M), fg_grey)]
                            if kind == "graft_own":
                                crops.append(ctx)
                            meta = dict(study_id=sid, breast=b, view=vi, image_id=img, box_id=bx.box_id, box_side=bx.side,
                                        recipient_study=study_ids[rb], recipient_breast=rb, recipient_image=rimg, bake=kb,
                                        shift=dist, donor_coverage=cov_d, patch_h=ph, patch_w=pw, patch_x=px, patch_y=py)
                            out.append((kind, meta, crops, [(px + ix0, py + iy0, px + ix1, py + iy1, 1)]))
        return out, stats


def build_bank(builder: BankBuilder, out_dir, workers: int = 6, log=print) -> dict:
    """Process every development study and write <kind>.bin, index_<kind>.csv and rects_<kind>.csv to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    studies = builder.c.study_id[builder.c.dev].unique()
    files = {k: open(out_dir / f"{k}.bin.tmp", "wb") for k in KINDS}
    pos = {k: 0 for k in KINDS}
    index = {k: [] for k in KINDS}
    rect_rows = {k: [] for k in KINDS}
    totals: dict = {}
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for si, (out, st) in enumerate(ex.map(builder.process_study, studies)):
            for k, v in st.items():
                totals[k] = totals.get(k, 0) + v
            for kind, meta, crops, rects in out:
                offsets = []
                for cr in crops:
                    cr = np.ascontiguousarray(cr)
                    files[kind].write(cr.tobytes())
                    offsets.append(pos[kind])
                    pos[kind] += cr.size
                ii = len(index[kind])
                meta.update(h=crops[0].shape[0], w=crops[0].shape[1], off0=offsets[0],
                            off1=offsets[1] if len(offsets) > 1 else -1, off2=offsets[2] if len(offsets) > 2 else -1)
                index[kind].append(meta)
                rect_rows[kind].extend((ii,) + tuple(float(x) for x in rr) for rr in rects)
            if si % 200 == 0:
                log(f"{si}/{len(studies)} studies, items " + ", ".join(f"{k} {len(v)}" for k, v in index.items()))
    for k, f in files.items():
        f.close()
        pd.DataFrame(index[k]).to_csv(out_dir / f"index_{k}.csv", index=False, float_format="%.17g")
        pd.DataFrame(rect_rows[k], columns=["item", "x0", "y0", "x1", "y1", "label"]).to_csv(
            out_dir / f"rects_{k}.csv", index=False, float_format="%.17g")
        (out_dir / f"{k}.bin.tmp").replace(out_dir / f"{k}.bin")
    totals.update({k: len(v) for k, v in index.items()})
    return totals


# ---------------------------------------------------------------- reader
class LesionBank:
    """Read access to a built bank. Crops are memory-mapped lazily so that the object can be sent to DataLoader
    worker processes."""

    def __init__(self, bank_dir):
        self.dir = Path(bank_dir)
        self.idx = {k: pd.read_csv(self.dir / f"index_{k}.csv") for k in KINDS}
        self.rects = {}
        for k in ["pos", "graft_own", "graft_other"]:
            r = pd.read_csv(self.dir / f"rects_{k}.csv")
            self.rects[k] = {i: g[["x0", "y0", "x1", "y1", "label"]].to_numpy(np.float32) for i, g in r.groupby("item")}
        self.arr = {k: d[["h", "w", "off0", "off1", "off2"]].to_numpy(np.int64) for k, d in self.idx.items()}
        self.mm = None

    def __getstate__(self):
        d = self.__dict__.copy()
        d["mm"] = None
        return d

    def crop(self, kind: str, i: int, which: int = 0) -> np.ndarray:
        """Crop `which` of item i: 0 = context or graft, 1 = sham, 2 = untouched recipient (graft_own only)."""
        if self.mm is None:
            self.mm = {k: np.memmap(self.dir / f"{k}.bin", np.uint8, "r") for k in KINDS}
        h, w = self.arr[kind][i, :2]
        o = self.arr[kind][i, 2 + which]
        assert o >= 0
        return np.asarray(self.mm[kind][o : o + h * w]).reshape(h, w)
