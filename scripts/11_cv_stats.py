"""Cross-validation statistics on the development partitions (CPU only, no model is run).

Scores: ABMIL, CONTRA and RANDREF are the mean over their CV seeds of logit P(BI-RADS >= 4); LOCAL is the mean over its
CV seeds of the breast logit (LOCAL_SEED0 = seed 0 alone, the reference of the grafting variants, which have seed 0
only). Every score is standardised within each held-out fold; fusion = mean of two standardised scores. Intervals:
paired study-cluster bootstrap (2,000 replicates, seed 2027), 95% percentile intervals; subgroups (lesion size,
finding category: positives of the subgroup against all negatives) filter the same replicates.
Also: the duplicate sensitivity analysis (development breasts whose study has a copy (near-identical study) elsewhere in the
development data removed, new replicates), and the sham audit of the grafting variants (AUROC of the sham against
the untouched recipient, tile logits of centred held-out graft_own items).
Writes <work>/results/cv_stats.json (aggregate numbers only).

usage: python scripts/11_cv_stats.py --png-dir data/vindr-mammo-png-0.15mm --work work
"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from boxcontra.cli import parser, setup  # noqa: E402
from boxcontra.cohort import DEV_PARTS, duplicate_partners, finding_boxes, load_cohort  # noqa: E402
from boxcontra.stats import auroc, boot_aurocs, cluster_bootstrap, fold_z, fuse, logit, percentile_ci  # noqa: E402

HEADS = {"ABMIL": "abmil", "CONTRA": "contra", "RANDREF": "randref"}


def load_local(layout, variant, seed, c):
    fold, dev = c.fold.to_numpy(), c.dev.to_numpy()
    s = np.full(len(c), np.nan)
    for f in range(5):
        z = np.load(layout.cv_local(variant, seed, f))
        b = z["breast"]
        assert np.all(fold[b] == f) and dev[b].all() and np.isnan(s[b]).all()
        s[b] = z["score"]
    assert np.isfinite(s[dev]).all()
    return s


def complete_seeds(layout, variant, folds):
    d = layout.cv_local(variant, 0, 0).parent
    seeds = sorted({int(m.group(1)) for p in d.glob(f"{variant}_s*_f*.npz") if (m := re.fullmatch(rf"{variant}_s(\d+)_f\d+\.npz", p.name))})
    return [s for s in seeds if all(layout.cv_local(variant, s, f).exists() for f in range(folds))]


def delta(B, R, a, b):
    d = B[a] - B[b]
    return dict(delta=R[a]["auroc"] - R[b]["auroc"], ci=percentile_ci(d), share_gt0=float(np.mean(d > 0)))


if __name__ == "__main__":
    args, cfg, layout = setup(parser(__doc__.splitlines()[0], png=True))
    sc = cfg["stats"]
    c = load_cohort(layout.cohort, cfg)
    dev, y, fold, N = c.dev.to_numpy(), c.y.to_numpy(), c.fold.to_numpy(), len(c)
    studies = c.study_id.to_numpy()

    local_seeds = complete_seeds(layout, "local", cfg["cv"]["folds"])
    L = np.stack([load_local(layout, "local", s, c) for s in local_seeds])
    raw = {"LOCAL_SEED0": L[local_seeds.index(0)], "LOCAL": L.mean(0)}
    n_seeds = {}
    for k, name in HEADS.items():
        p = np.load(layout.cv_head(name))
        assert np.isfinite(p[:, dev]).all() and np.isnan(p[:, ~dev]).all()
        raw[k] = np.nanmean(logit(p), 0)
        n_seeds[k] = int(p.shape[0])
    raw["GRAFT_OWN"] = load_local(layout, "graft_own", cfg["local"]["graft_seed"], c)
    raw["GRAFT_OTHER"] = load_local(layout, "graft_other", cfg["local"]["graft_seed"], c)
    fz = {k: fold_z(v, fold, dev) for k, v in raw.items()}
    for a, b in [("LOCAL", "CONTRA"), ("LOCAL", "ABMIL"), ("LOCAL", "RANDREF"), ("ABMIL", "CONTRA")]:
        fz[f"{a}+{b}"] = fuse(fz[a], fz[b])

    idx = np.flatnonzero(dev)
    BOOT = cluster_bootstrap(studies, idx, sc["n_boot"], sc["boot_seed"])

    def boot(s, keep=None):
        k = np.ones(N, bool) if keep is None else keep
        sel = idx[k[idx]]
        return auroc(y[sel], s[sel]), boot_aurocs(y, s, BOOT, k)

    out = {"n_dev_breasts": int(dev.sum()), "n_dev_pos": int(y[dev].sum()), "n_dev_studies": int(len(np.unique(studies[idx]))),
           "n_boot": sc["n_boot"], "local_seeds": local_seeds, "head_seeds": n_seeds, "raw": {}, "foldz": {}, "delta_raw": {},
           "delta_foldz": {}, "per_seed_local": {}, "per_fold_foldz": {}}
    BR, BZ = {}, {}
    for k, s in raw.items():
        pt, BR[k] = boot(s)
        out["raw"][k] = dict(auroc=pt, ci=percentile_ci(BR[k]))
    for k, s in fz.items():
        pt, BZ[k] = boot(s)
        out["foldz"][k] = dict(auroc=pt, ci=percentile_ci(BZ[k]))
        out["per_fold_foldz"][k] = [auroc(y[fold == f], s[fold == f]) for f in range(5)]
    base = [("LOCAL", "ABMIL"), ("LOCAL", "CONTRA"), ("CONTRA", "ABMIL"), ("RANDREF", "ABMIL"), ("CONTRA", "RANDREF")]
    graft = [("GRAFT_OWN", "LOCAL_SEED0"), ("GRAFT_OTHER", "LOCAL_SEED0"), ("GRAFT_OWN", "GRAFT_OTHER")]
    for a, b in base + graft:
        out["delta_raw"][f"{a} - {b}"] = delta(BR, out["raw"], a, b)
    fusion = [("LOCAL+CONTRA", "CONTRA"), ("LOCAL+CONTRA", "LOCAL"), ("LOCAL+CONTRA", "LOCAL+ABMIL"), ("LOCAL+CONTRA", "LOCAL+RANDREF"),
              ("LOCAL+ABMIL", "LOCAL"), ("LOCAL+RANDREF", "LOCAL"), ("ABMIL+CONTRA", "CONTRA")]
    for a, b in base + fusion + graft:
        out["delta_foldz"][f"{a} - {b}"] = delta(BZ, out["foldz"], a, b)
    for i, s in enumerate(local_seeds):
        zl = fold_z(L[i], fold, dev)
        zf = fuse(zl, fz["CONTRA"])
        pl, bl = boot(zl)
        pf, bf = boot(zf)
        out["per_seed_local"][str(s)] = dict(local_raw=auroc(y[dev], L[i, dev]), local_foldz=pl, fused_foldz=pf,
                                             fused_minus_contra=dict(delta=pf - out["foldz"]["CONTRA"]["auroc"], ci=percentile_ci(bf - BZ["CONTRA"])),
                                             fused_minus_local=dict(delta=pf - pl, ci=percentile_ci(bf - bl)))

    # lesion size = largest BI-RADS 4-5 box side sqrt(w h) in PNG px (0.15 mm); finding category of the 4-5 boxes
    bx = finding_boxes(c, args.png_dir)
    h45 = bx[(bx.fb >= 4) & bx.partition.isin(DEV_PARTS)]
    size = h45.groupby("b").side.max()
    side = np.full(N, np.nan)
    side[size.index.to_numpy()] = size.to_numpy()
    out["n_pos_with_box"] = int(np.isfinite(side[dev & (y == 1)]).sum())
    edges = sc["size_bins_px"] + [np.inf]
    bins = list(zip(edges[:-1], edges[1:]))
    key = lambda lo, hi: f"{lo}-{hi if np.isfinite(hi) else 'inf'}"
    in_bin = lambda lo, hi: dev & ((y == 0) | ((side >= lo) & (side < hi)))

    def in_cat(cat):
        inc = np.zeros(N, bool)
        inc[list(set(h45.b[h45.finding_categories.str.contains(f"'{cat}'", regex=False)]))] = True
        return dev & ((y == 0) | inc)

    models = ["ABMIL", "CONTRA", "RANDREF", "LOCAL", "LOCAL+CONTRA"]
    out["by_size_foldz"], out["by_size_raw"], out["by_category_foldz"], out["subgroup_deltas_foldz"] = {}, {}, {}, {}
    for lo, hi in bins:
        sub = in_bin(lo, hi)
        row = {"n_pos": int((sub & (y == 1)).sum())}
        for k in models:
            pt, bs = boot(fz[k], sub)
            row[k] = dict(auroc=pt, ci=percentile_ci(bs))
        out["by_size_foldz"][key(lo, hi)] = row
        out["by_size_raw"][key(lo, hi)] = {"n_pos": row["n_pos"], **{k: auroc(y[sub], raw[k][sub]) for k in ["ABMIL", "CONTRA", "LOCAL"]}}
    for cat in sc["categories"]:
        sub = in_cat(cat)
        out["by_category_foldz"][cat] = {"n_pos": int((sub & (y == 1)).sum()), **{k: auroc(y[sub], fz[k][sub]) for k in models}}
    for lo, hi in bins:
        sub = in_bin(lo, hi)
        pa, ba = boot(fz["LOCAL"], sub)
        pb, bb = boot(fz["ABMIL"], sub)
        out["subgroup_deltas_foldz"][f"size {key(lo, hi)}: LOCAL - ABMIL"] = dict(delta=pa - pb, ci=percentile_ci(ba - bb), n_pos=int((sub & (y == 1)).sum()))
    for cat in ["Focal Asymmetry", "Asymmetry", "Architectural Distortion"]:
        sub = in_cat(cat)
        pa, ba = boot(fz["CONTRA"], sub)
        pb, bb = boot(fz["LOCAL"], sub)
        out["subgroup_deltas_foldz"][f"cat {cat}: CONTRA - LOCAL"] = dict(delta=pa - pb, ci=percentile_ci(ba - bb), n_pos=int((sub & (y == 1)).sum()))

    # duplicate sensitivity: drop development breasts whose study has a copy in another development study
    dup = duplicate_partners(layout.duplicates)
    dev_studies = set(studies[dev])
    has_copy = np.array([bool(dup.get(s, set()) & (dev_studies - {s})) for s in studies]) & dev
    S = {k: fz[k] for k in ["LOCAL", "CONTRA", "ABMIL", "RANDREF", "LOCAL+CONTRA", "LOCAL+ABMIL", "LOCAL+RANDREF"]}

    def table(keep):
        ii = np.flatnonzero(dev & keep)
        reps = cluster_bootstrap(studies, ii, sc["n_boot"], sc["boot_seed"])
        t = {"n_breasts": int(len(ii)), "n_pos": int(y[ii].sum()), "n_studies": int(len(set(studies[ii]))), "auroc": {}, "delta": {}}
        B = {}
        for k, v in S.items():
            B[k] = boot_aurocs(y, v, reps)
            t["auroc"][k] = dict(point=auroc(y[ii], v[ii]), ci=percentile_ci(B[k]))
        for a, b in [("LOCAL+CONTRA", "CONTRA"), ("LOCAL+CONTRA", "LOCAL")]:
            d = B[a] - B[b]
            t["delta"][f"{a} - {b}"] = dict(point=t["auroc"][a]["point"] - t["auroc"][b]["point"], ci=percentile_ci(d), share_gt0=float((d > 0).mean()))
        return t

    out["duplicate_sensitivity"] = {"all": table(np.ones(N, bool)), "without_dev_copies": table(~has_copy),
                                    "n_breasts_removed": int(has_copy.sum())}

    # sham audit, seed of the grafting variants
    out["sham_audit"] = {}
    for v in ["local", "graft_own", "graft_other"]:
        parts = [np.load(layout.cv_local(v, cfg["local"]["graft_seed"], f)) for f in range(5)]
        sh = np.concatenate([p["audit_sham"] for p in parts])
        un = np.concatenate([p["audit_untouched"] for p in parts])
        out["sham_audit"][v] = dict(n=int(len(sh)), sham_vs_untouched=auroc(np.r_[np.ones(len(sh)), np.zeros(len(un))], np.r_[sh, un]))

    layout.results.mkdir(parents=True, exist_ok=True)
    (layout.results / "cv_stats.json").write_text(json.dumps(out, indent=1, default=float))
    for k, m in out["foldz"].items():
        print(f"{k:14s} {m['auroc']:.4f} ({m['ci'][0]:.4f}-{m['ci'][1]:.4f})")
    print("saved", layout.results / "cv_stats.json")
