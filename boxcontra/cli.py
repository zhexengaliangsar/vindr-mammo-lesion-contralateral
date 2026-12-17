"""Common command-line arguments of the scripts in scripts/."""
import argparse
from pathlib import Path

from .config import load_config
from .io import Layout

REPO = Path(__file__).resolve().parents[1]


def parser(description: str, png: bool = False, hub: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default=str(REPO / "config.toml"), help="hyperparameter file")
    ap.add_argument("--work", default="work", help="working directory for all derived files")
    if png:
        ap.add_argument("--png-dir", required=True, help="folder with the 0.15 mm PNGs and the PhysioNet CSV files")
    if hub:
        ap.add_argument("--hub-dir", default=None, help="torch.hub cache for DINOv2 (default: <work>/torch_hub)")
    ap.add_argument("--device", default="cuda")
    return ap


def setup(ap: argparse.ArgumentParser):
    args = ap.parse_args()
    cfg = load_config(args.config)
    layout = Layout(args.work)
    if getattr(args, "hub_dir", "unset") is None:
        args.hub_dir = str(layout.root / "torch_hub")
    return args, cfg, layout
