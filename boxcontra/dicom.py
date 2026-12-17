"""DICOM to 8-bit PNG at a fixed physical pixel size (0.15 mm).

Per image: pixels flagged by Pixel Padding Value (and Pixel Padding Range Limit) are found on the stored values; the
VOI LUT or window stored in the file is applied; MONOCHROME1 images are inverted so that tissue is bright; grey levels
are scaled linearly between the minimum and maximum of the non-padding pixels; padding is set to 0; the image is
resampled with area interpolation by the factor detector pixel spacing / 0.15 mm (downsampling only); the result is
stored as an 8-bit PNG.
"""
import csv
import io
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def pixel_spacing_mm(ds) -> float:
    """Detector pixel spacing in mm (Imager Pixel Spacing, else Pixel Spacing). Raises if missing or not square."""
    for key in ("ImagerPixelSpacing", "PixelSpacing"):
        value = getattr(ds, key, None)
        if value:
            row, col = float(value[0]), float(value[1] if len(value) > 1 else value[0])
            if abs(row - col) > 1e-6 * max(row, col):
                raise ValueError(f"non-square pixels {row} x {col} mm")
            return row
    raise ValueError("no pixel spacing in the DICOM header")


def padding_mask(raw: np.ndarray, ds):
    """Padding pixels per DICOM PS3.3 C.7.5.1.1.2, tested on the stored values before any LUT. None if no pixel or
    every pixel is padding."""
    ppv = getattr(ds, "PixelPaddingValue", None)
    if ppv is None:
        return None
    lim = getattr(ds, "PixelPaddingRangeLimit", None)
    if lim is None:
        mask = raw == ppv
    else:
        a, b = sorted((int(ppv), int(lim)))
        mask = (raw >= a) & (raw <= b)
    if not mask.any() or mask.all():
        return None
    return mask


def dicom_to_gray(data: bytes, target_spacing_mm: float, bit_depth: int = 8):
    """Decoded, normalised and resampled image. Returns (image uint8 or uint16, original height, original width,
    padding fraction)."""
    import cv2
    import pydicom

    try:
        from pydicom.pixels import apply_voi_lut
    except ImportError:
        from pydicom.pixel_data_handlers.util import apply_voi_lut

    ds = pydicom.dcmread(io.BytesIO(data))
    raw = ds.pixel_array
    pad = padding_mask(raw, ds)
    try:
        arr = apply_voi_lut(raw, ds)
    except Exception:
        arr = raw
    arr = arr.astype(np.float32)
    valid = arr if pad is None else arr[~pad]
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = float(valid.max()) - arr
        valid = arr if pad is None else arr[~pad]
    lo, hi = float(valid.min()), float(valid.max())
    arr = np.clip((arr - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    if pad is not None:
        arr[pad] = 0.0
    pad_fraction = 0.0 if pad is None else float(pad.mean())
    h, w = arr.shape[:2]
    s = pixel_spacing_mm(ds) / float(target_spacing_mm)
    if s < 1:
        arr = cv2.resize(arr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    img = (arr * 65535).astype(np.uint16) if bit_depth == 16 else (arr * 255).astype(np.uint8)
    return img, h, w, pad_fraction


def write_png(img: np.ndarray, out_path: str) -> None:
    import cv2

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError("PNG encoding failed")
    tmp = out_path + ".tmp.png"
    with open(tmp, "wb") as f:
        f.write(buf.tobytes())
    os.replace(tmp, out_path)


_zip = None
_cfg: dict = {}


def _init(zip_path, out_dir, spacing, bit_depth):
    global _zip, _cfg
    _zip = zipfile.ZipFile(zip_path)
    _cfg = dict(out_dir=out_dir, spacing=spacing, bit_depth=bit_depth)


def _out_path(name: str, out_dir: str) -> str:
    """.../images/<study_id>/<image_id>.dicom -> <out_dir>/images/<study_id>/<image_id>.png"""
    parts = name.replace("\\", "/").split("/")
    return os.path.join(out_dir, "images", parts[-2], os.path.splitext(parts[-1])[0] + ".png")


def _process(name: str):
    try:
        img, h, w, pf = dicom_to_gray(_zip.read(name), _cfg["spacing"], _cfg["bit_depth"])
        write_png(img, _out_path(name, _cfg["out_dir"]))
        parts = name.replace("\\", "/").split("/")
        return "OK", [parts[-2], os.path.splitext(parts[-1])[0], h, w, img.shape[0], img.shape[1], round(pf, 6)]
    except Exception as e:  # recorded in errors.txt, the run continues
        return "ERROR", name, repr(e)


def convert_archive(zip_path, out_dir, spacing: float, bit_depth: int, workers: int, log=print) -> int:
    """Convert every DICOM in the PhysioNet ZIP. Annotation CSVs are copied; one row per PNG is appended to
    image_sizes.csv (study_id, image_id, orig_height, orig_width, png_height, png_width, padding_fraction).
    Images that already have a PNG and a row are skipped. Returns the number of failures."""
    out_dir = str(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        dicoms = [n for n in names if n.lower().endswith((".dicom", ".dcm"))]
        for n in names:
            if n.lower().endswith((".csv", ".txt")):
                dst = os.path.join(out_dir, os.path.basename(n))
                if not os.path.exists(dst):
                    with zf.open(n) as src, open(dst, "wb") as f:
                        f.write(src.read())
    sizes = Path(out_dir) / "image_sizes.csv"
    recorded = set()
    if sizes.exists():
        with open(sizes, newline="") as fh:
            recorded = {r["image_id"] for r in csv.DictReader(fh)}
    todo = [n for n in dicoms if not os.path.exists(_out_path(n, out_dir)) or os.path.splitext(os.path.basename(n))[0] not in recorded]
    log(f"DICOM files {len(dicoms)}, to convert {len(todo)}")
    new_file = not sizes.exists()
    errors = 0
    with open(sizes, "a", newline="") as fh, open(Path(out_dir) / "errors.txt", "a", encoding="utf-8") as err, \
            ProcessPoolExecutor(workers, initializer=_init, initargs=(str(zip_path), out_dir, spacing, bit_depth)) as ex:
        wr = csv.writer(fh)
        if new_file:
            wr.writerow(["study_id", "image_id", "orig_height", "orig_width", "png_height", "png_width", "padding_fraction"])
        for res in ex.map(_process, todo, chunksize=8):
            if res[0] == "OK":
                wr.writerow(res[1])
                fh.flush()
            else:
                errors += 1
                err.write(f"{res[1]}\t{res[2]}\n")
    return errors
