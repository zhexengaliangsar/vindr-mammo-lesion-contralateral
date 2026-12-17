"""Convert the PhysioNet VinDr-Mammo DICOM archive to 8-bit PNGs at 0.15 mm per pixel (see boxcontra/dicom.py).

usage: python scripts/00_convert_dicom.py --zip vindr-mammo-1.0.0.zip --out data/vindr-mammo-png-0.15mm
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from boxcontra.config import load_config  # noqa: E402
from boxcontra.dicom import convert_archive  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", required=True, help="PhysioNet archive of VinDr-Mammo 1.0.0")
    ap.add_argument("--out", required=True, help="output folder (images/<study_id>/<image_id>.png and the CSV files)")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    cc = load_config(a.config)["conversion"]
    n_err = convert_archive(a.zip, a.out, cc["target_spacing_mm"], cc["bit_depth"], a.workers)
    print("failed conversions:", n_err)
    sys.exit(1 if n_err else 0)
