"""Crop bank for LOCAL and the grafting variants, from the development partitions only (boxcontra/lesion_bank.py).
The bank holds image crops and stays in the working directory (about 14 GB).

usage: python scripts/07_build_lesion_bank.py --png-dir data/vindr-mammo-png-0.15mm --work work
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from boxcontra.cli import parser, setup  # noqa: E402
from boxcontra.cohort import duplicate_partners, load_cohort  # noqa: E402
from boxcontra.lesion_bank import BankBuilder, build_bank  # noqa: E402

if __name__ == "__main__":
    args, cfg, layout = setup(parser(__doc__.splitlines()[0], png=True))
    c = load_cohort(layout.cohort, cfg)
    builder = BankBuilder(c, layout.tiles, args.png_dir, duplicate_partners(layout.duplicates), cfg)
    totals = build_bank(builder, layout.bank)
    (layout.bank / "build_stats.json").write_text(json.dumps({k: int(v) for k, v in totals.items()}, indent=1))
    print(totals)
