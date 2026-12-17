"""Five-fold cross-validation of LOCAL and of the two grafting variants on the development partitions.

Fold f, seed s: training studies = the other folds minus the inner validation studies (inner fold 0 of a seven-fold
study split, seed s); studies with an copy (near-identical study) in the held-out fold are removed from training and inner validation,
and studies with a copy in the inner validation from training. Initial head weights from seed 100 s + f, batch stream
(seed s, key f). The checkpoint (epoch 4, 6 or 8) with the highest inner-validation AUROC scores the held-out
breasts. For graft_own and graft_other, and for local as reference, the held-out graft/sham/untouched audit is stored.
Writes <work>/cv/local/<variant>_s<seed>_f<fold>.npz (existing files are skipped).

usage: python scripts/08_cv_local.py --png-dir data/vindr-mammo-png-0.15mm --work work --variant local --seed 0
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from boxcontra.cli import parser, setup  # noqa: E402
from boxcontra.cohort import cv_study_sets, duplicate_partners, load_cohort  # noqa: E402
from boxcontra.io import save_npz_atomic  # noqa: E402
from boxcontra.lesion_bank import LesionBank  # noqa: E402
from boxcontra.local import VARIANTS, Scorer, sham_audit, train_local  # noqa: E402
from boxcontra.stats import auroc  # noqa: E402

if __name__ == "__main__":
    ap = parser(__doc__.splitlines()[0], png=True, hub=True)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    args, cfg, layout = setup(ap)
    c = load_cohort(layout.cohort, cfg)
    dup = duplicate_partners(layout.duplicates)
    bank = LesionBank(layout.bank)
    scorer = Scorer(layout.tiles, args.png_dir, cfg, args.device)
    y, dev = c.y.to_numpy(), c.dev.to_numpy()
    st = c.study_id.to_numpy()
    for f in args.folds if args.folds is not None else range(cfg["cv"]["folds"]):
        out = layout.cv_local(args.variant, args.seed, f)
        if out.exists():
            print("exists:", out)
            continue
        t0 = time.time()
        held, va, tr = cv_study_sets(c, f, args.seed, dup, cfg)
        va_rows = np.flatnonzero(dev & np.isin(st, list(va)))
        held_rows = np.flatnonzero(dev & np.isin(st, list(held)))
        model, info = train_local(args.variant, bank, c, tr, va_rows, scorer, init_seed=args.seed * 100 + f,
                                  stream_seed=args.seed, stream_key=f, cfg=cfg, hub_dir=args.hub_dir, device=args.device)
        score, views = scorer.score_breasts(model, c, held_rows)
        sel, aud = sham_audit(model, bank, held, scorer, cfg)
        info.update(variant=args.variant, seed=args.seed, fold=f, heldout_auroc=auroc(y[held_rows], score), seconds=time.time() - t0)
        save_npz_atomic(out, breast=held_rows, score=score, views=views, audit_item=sel, audit_graft=aud["g"], audit_sham=aud["s"],
                        audit_untouched=aud["u"], meta=json.dumps(info))
        print(f"{args.variant} seed {args.seed} fold {f}: best epoch {info['best_epoch']}, held-out AUROC {info['heldout_auroc']:.4f}", flush=True)
