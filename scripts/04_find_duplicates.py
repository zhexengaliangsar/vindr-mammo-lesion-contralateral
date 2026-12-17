"""Screen for near-identical studies (copies) (thumbnail RMS, see boxcontra/duplicates.py). The resulting list of study
pairs contains study identifiers and stays in the working directory.

usage: python scripts/04_find_duplicates.py --png-dir data/vindr-mammo-png-0.15mm --work work
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from boxcontra.cli import parser, setup  # noqa: E402
from boxcontra.cohort import load_cohort  # noqa: E402
from boxcontra.duplicates import find_duplicate_studies  # noqa: E402

if __name__ == "__main__":
    args, cfg, layout = setup(parser(__doc__.splitlines()[0], png=True))
    c = load_cohort(layout.cohort, cfg)
    pairs = find_duplicate_studies(c, args.png_dir, cfg)
    pairs.to_csv(layout.duplicates, index=False)
    part = c.groupby("study_id").partition.first()
    kinds = (pairs.study_a.map(part) + "/" + pairs.study_b.map(part)).value_counts()
    print(len(pairs), "study pairs; partitions:", kinds.to_dict())
