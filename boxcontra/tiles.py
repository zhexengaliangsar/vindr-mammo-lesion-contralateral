"""Breast foreground, tile grid and tile positions.

Each view is cut into square tiles of `size` px on a regular grid with target stride `stride` inside the breast
bounding box; the last tile of a row or column is aligned to the box edge. A tile is kept when at least
`min_foreground` of its area is breast foreground.
"""
import math

import numpy as np
from PIL import Image
from scipy import ndimage


def foreground(gray: np.ndarray):
    """Breast mask and bounding box. The image is reduced to at most 512 px on its long side; the mask is the largest
    connected component of pixels above 2% of the 99th percentile of non-zero pixels (after binary closing, holes
    filled). The box is enlarged by 2% of its size on each side. Returns (box (x0, y0, x1, y1) in PNG px, mask on the
    reduced grid, reduction factor, success flag)."""
    h, w = gray.shape
    s = min(1.0, 512 / max(h, w))
    small = np.asarray(Image.fromarray(gray).resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.BILINEAR), np.float32)
    fallback = ((0, 0, w, h), np.ones(small.shape, bool), s, False)
    v = small[small > 0]
    if v.size < 16 or v.max() - v.min() < 1:
        return fallback
    lab, n = ndimage.label(ndimage.binary_closing(small > max(1, np.percentile(v, 99) * 0.02), iterations=2))
    if not n:
        return fallback
    count = np.bincount(lab.ravel())
    count[0] = 0
    mask = ndimage.binary_fill_holes(lab == count.argmax())
    if mask.sum() < 0.005 * mask.size:
        return fallback
    yy, xx = np.where(mask)
    x0, x1 = int(xx.min() / s), min(w, int(math.ceil((xx.max() + 1) / s)))
    y0, y1 = int(yy.min() / s), min(h, int(math.ceil((yy.max() + 1) / s)))
    mx, my = max(2, round(0.02 * (x1 - x0))), max(2, round(0.02 * (y1 - y0)))
    return (max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)), mask, s, True


def mask_fraction(mask: np.ndarray, s: float, x0: int, y0: int, x1: int, y1: int) -> float:
    """Foreground fraction of a PNG-pixel rectangle, measured on the reduced mask."""
    a, b = int(y0 * s), max(int(y0 * s) + 1, int(math.ceil(y1 * s)))
    c, d = int(x0 * s), max(int(x0 * s) + 1, int(math.ceil(x1 * s)))
    part = mask[a:b, c:d]
    return float(part.mean()) if part.size else 0.0


def grid_starts(lo: int, hi: int, limit: int, size: int, stride: int) -> list[int]:
    if hi - lo <= size:
        return [max(0, min(lo, limit - size))]
    starts = list(range(lo, hi - size + 1, stride))
    if starts[-1] != hi - size:
        starts.append(hi - size)
    return starts


def make_tiles(gray: np.ndarray, box, mask: np.ndarray, s: float, size: int, stride: int, min_fg: float, max_tiles: int):
    """Tile grid of one view. Keeps tiles with foreground >= min_fg (at least the one with the most foreground) and,
    if more than max_tiles qualify, the max_tiles with the highest foreground in grid order. Tiles at the image edge
    are zero padded at the bottom and right. Returns (tiles [n, size, size] uint8, xyxy [n, 4] int32, fg [n] float32)."""
    h, w = gray.shape
    x0, y0, x1, y1 = box
    coords, fg = [], []
    for ty in grid_starts(y0, y1, h, size, stride):
        for tx in grid_starts(x0, x1, w, size, stride):
            coords.append((tx, ty, min(w, tx + size), min(h, ty + size)))
            fg.append(mask_fraction(mask, s, *coords[-1]))
    coords, fg = np.asarray(coords, np.int32), np.asarray(fg, np.float32)
    keep = np.flatnonzero(fg >= min_fg)
    if keep.size == 0:
        keep = np.array([int(fg.argmax())])
    if keep.size > max_tiles:
        keep = np.sort(keep[np.argsort(-fg[keep], kind="stable")[:max_tiles]])
    tiles = cut_tiles(gray, coords[keep], size)
    return tiles, coords[keep], fg[keep]


def cut_tiles(gray: np.ndarray, xyxy: np.ndarray, size: int) -> np.ndarray:
    """Pixels of the given tiles, zero padded at the bottom and right where a tile leaves the image."""
    out = np.zeros((len(xyxy), size, size), np.uint8)
    for j, (a, b, c, d) in enumerate(xyxy):
        out[j, : d - b, : c - a] = gray[b:d, a:c]
    return out


def chest_wall_left(breast_box, png_shape) -> bool:
    """The chest wall is the image edge closer to the breast box."""
    x0, _, x1, _ = breast_box
    return x0 <= png_shape[1] - x1


def tile_positions(xyxy: np.ndarray, breast_box, png_shape) -> np.ndarray:
    """Normalised tile-centre positions [n, 2]: u = distance from the chest wall and v = vertical position, both in
    units of the breast box. Computed in float32."""
    xyxy = np.asarray(xyxy, np.float32)
    x0, y0, x1, y1 = np.asarray(breast_box, np.float32)
    cx, cy = (xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2
    if chest_wall_left(breast_box, png_shape):
        u = (cx - x0) / max(x1 - x0, 1)
    else:
        u = (x1 - cx) / max(x1 - x0, 1)
    v = (cy - y0) / max(y1 - y0, 1)
    return np.stack([u, v], 1).astype(np.float32)
