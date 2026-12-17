"""File layout of the working directory, PNG reading and atomic writes."""
import io
import os
from pathlib import Path

import numpy as np
from PIL import Image


class Layout:
    """Standard file names below one working directory (all derived data; nothing here is redistributed)."""

    def __init__(self, work_dir: str | Path):
        self.root = Path(work_dir)
        self.cohort = self.root / "cohort.csv"  # one row per breast, partition, QC status
        self.tiles = self.root / "tiles.npz"  # tile coordinates, foreground fractions, breast boxes, PNG shapes
        self.features = self.root / "features_vitb14.npy"  # [n_tiles, 768] float16, rows aligned with tiles.npz
        self.pca = self.root / "pca_vitb14.npz"  # mean [768], components [384, 768]
        self.duplicates = self.root / "duplicate_study_pairs.csv"
        self.bank = self.root / "lesion_bank"
        self.results = self.root / "results"

    def residual(self, name: str) -> Path:
        return self.root / "residuals" / f"{name}.pt"

    def cv_head(self, model: str) -> Path:
        return self.root / "cv" / f"{model}.npy"  # [seeds, breasts] P(BI-RADS >= 4), NaN outside development

    def cv_local(self, variant: str, seed: int, fold: int) -> Path:
        return self.root / "cv" / "local" / f"{variant}_s{seed}_f{fold}.npz"

    def test_head(self, model: str, seed: int) -> Path:
        return self.root / "test" / f"{model}_{seed}.npy"  # [2000] P(BI-RADS >= 4) in cohort test-row order

    def test_local(self, target: str, seed: int) -> Path:
        return self.root / "test" / f"local_{target}_{seed}.npz"


def read_gray_png(payload: bytes) -> np.ndarray:
    """Decode a PNG to uint8 grey levels. 16-bit or float images outside [0, 255] are mapped linearly between the
    0.5th and 99.5th percentiles of their non-zero pixels."""
    with Image.open(io.BytesIO(payload)) as image:
        if image.mode in {"I", "I;16", "I;16L", "I;16B", "F"}:
            gray = np.asarray(image, dtype=np.float32)
            if not np.isfinite(gray).all():
                raise ValueError("non-finite PNG intensities")
            if gray.min() >= 0 and gray.max() <= 255:
                return gray.astype(np.uint8)
            fg = gray[gray > 0]
            if fg.size == 0:
                return np.zeros(gray.shape, np.uint8)
            lo, hi = np.percentile(fg, [0.5, 99.5])
            if hi <= lo:
                return np.zeros(gray.shape, np.uint8)
            return (np.clip((gray - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        return np.asarray(image.convert("L"), dtype=np.uint8)


def load_png(png_dir: str | Path, study_id: str, image_id: str) -> np.ndarray:
    """PNG of one image, stored as <png_dir>/images/<study_id>/<image_id>.png."""
    return read_gray_png((Path(png_dir) / "images" / study_id / f"{image_id}.png").read_bytes())


def save_npz_atomic(path: str | Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def save_npy_atomic(path: str | Path, array: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)
