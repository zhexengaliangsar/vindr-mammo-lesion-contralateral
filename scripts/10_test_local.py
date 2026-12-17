"""Final LOCAL models: trained on the fit partition, checkpoint (epoch 4, 6 or 8) chosen on the validation partition,
seeds 17, 42 and 2026. Fit studies with a copy in test or validation, and validation studies with a copy in
test, are removed. Initial head weights from the seed, batch stream (seed, key 5). Breast logits of every breast of
the target partition are written to <work>/test/local_<target>_<seed>.npz. No AUROC is computed here.

usage: python scripts/10_test_local.py --png-dir data/vindr-mammo-png-0.15mm --work work --target test
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from boxcontra.cli import parser, setup  # noqa: E402
from boxcontra.cohort import duplicate_partners, load_cohort, test_study_sets  # noqa: E402
from boxcontra.io import save_npz_atomic  # noqa: E402
from boxcontra.lesion_bank import LesionBank  # noqa: E402
from boxcontra.local import Scorer, train_local  # noqa: E402

if __name__ == "__main__":
    ap = parser(__doc__.splitlines()[0], png=True, hub=True)
    ap.add_argument("--target", choices=["test", "calibration"], default="test")
    args, cfg, layout = setup(ap)
    lc = cfg["local"]
    c = load_cohort(layout.cohort, cfg)
    tr, va, tgt = test_study_sets(c, args.target, duplicate_partners(layout.duplicates))
    bank = LesionBank(layout.bank)
    scorer = Scorer(layout.tiles, args.png_dir, cfg, args.device)
    st = c.study_id.to_numpy()
    va_rows = np.flatnonzero(np.isin(st, list(va)))
    tg_rows = np.flatnonzero(np.isin(st, list(tgt)))
    for seed in lc["test_seeds"]:
        out = layout.test_local(args.target, seed)
        if out.exists():
            continue
        model, info = train_local("local", bank, c, tr, va_rows, scorer, init_seed=seed, stream_seed=seed,
                                  stream_key=lc["test_stream_key"], cfg=cfg, hub_dir=args.hub_dir, device=args.device)
        score, views = scorer.score_breasts(model, c, tg_rows)
        save_npz_atomic(out, breast=tg_rows, score=score.astype(np.float64), views=views, meta=json.dumps(info))
        print("saved", out, "best epoch", info["best_epoch"], flush=True)
