"""Test statistics from the stored test predictions (CPU only, no model is run).

Scores: per model the mean over seeds 17, 42 and 2026 on the logit scale (ABMIL, CONTRA, RANDREF: logit of
P(BI-RADS >= 4); LOCAL: breast logit), standardised once over all test breasts (labels are not used); fusion = mean of
two standardised scores. Intervals: paired study-cluster bootstrap (2,000 replicates, seed 2027), 95% percentile
intervals, with the standardisation fixed. The sensitivity analysis drops the test studies that have a copy (near-identical study) in
the development partitions (new replicates). Subgroups: positives of a lesion-size bin or finding category against all
negatives. CONTRA - ABMIL is a post hoc comparison, outside the planned comparisons.
Writes <work>/results/test_stats.json (aggregate numbers only).

usage: python scripts/12_test_stats.py --png-dir data/vindr-mammo-png-0.15mm --work work
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from boxcontra.cli import parser, setup  # noqa: E402
from boxcontra.cohort import duplicate_partners, finding_boxes, load_cohort  # noqa: E402
from boxcontra.stats import auroc, boot_aurocs, cluster_bootstrap, fuse, logit, percentile_ci, zscore  # noqa: E402

PLANNED = [("LOCAL+CONTRA", "CONTRA"), ("LOCAL+CONTRA", "LOCAL"),  # co-primary
           ("LOCAL+CONTRA", "LOCAL+ABMIL"), ("LOCAL+CONTRA", "LOCAL+RANDREF"), ("LOCAL", "ABMIL"), ("LOCAL", "CONTRA")]  # secondary


def test_scores(layout, cfg, test_rows):
    """Seed-wise test scores [3, n_test] on the logit scale, per model."""
    P = {}
    for k, name in [("ABMIL", "abmil"), ("CONTRA", "contra"), ("RANDREF", "randref")]:
        arr = np.stack([np.load(layout.test_head(name, s)) for s in cfg["heads"]["test_seeds"]])
        assert arr.shape == (3, len(test_rows)) and (arr > 0).all() and (arr < 1).all()
        P[k] = logit(arr)
    L = []
    for s in cfg["local"]["test_seeds"]:
        z = np.load(layout.test_local("test", s))
        assert np.array_equal(z["breast"], test_rows)
        L.append(np.asarray(z["score"], float))
    P["LOCAL"] = np.stack(L)
    return P


if __name__ == "__main__":
    args, cfg, layout = setup(parser(__doc__.splitlines()[0], png=True))
    sc = cfg["stats"]
    c = load_cohort(layout.cohort, cfg)
    test = np.flatnonzero((c.partition == "test").to_numpy())
    y = c.y.to_numpy()[test]
    st = c.study_id.to_numpy()[test]
    P = test_scores(layout, cfg, test)
    Z = {k: zscore(v.mean(0)) for k, v in P.items()}
    S = dict(Z)
    for b in ["CONTRA", "ABMIL", "RANDREF"]:
        S[f"LOCAL+{b}"] = fuse(Z["LOCAL"], Z[b])

    dup = duplicate_partners(layout.duplicates)
    dev_studies = set(c.study_id[c.dev])
    copy_in_dev = np.array([bool(dup.get(s, set()) & dev_studies) for s in st])

    def table(keep, comparisons):
        idx = np.flatnonzero(keep)
        reps = cluster_bootstrap(st, idx, sc["n_boot"], sc["boot_seed"])
        t = {"n_breasts": int(len(idx)), "n_pos": int(y[idx].sum()), "n_studies": int(len(set(st[idx]))), "auroc": {}, "delta": {}}
        B = {}
        for k, v in S.items():
            B[k] = boot_aurocs(y, v, reps)
            t["auroc"][k] = dict(point=auroc(y[idx], v[idx]), ci=percentile_ci(B[k]))
        for a, b in comparisons:
            d = B[a] - B[b]
            t["delta"][f"{a} - {b}"] = dict(point=t["auroc"][a]["point"] - t["auroc"][b]["point"], ci=percentile_ci(d), share_gt0=float((d > 0).mean()))
        return t

    res = {"main": table(np.ones(len(test), bool), PLANNED + [("CONTRA", "ABMIL")]),
           "without_studies_with_dev_copy": table(~copy_in_dev, PLANNED),
           "n_test_studies_with_dev_copy": int(len(set(st[copy_in_dev])))}
    res["post_hoc"] = ["CONTRA - ABMIL"]
    res["per_seed"] = {k: [auroc(y, P[k][i]) for i in range(3)] for k in P}
    res["per_seed"]["LOCAL_seed+CONTRA"] = [auroc(y, fuse(zscore(P["LOCAL"][i]), Z["CONTRA"])) for i in range(3)]

    bx = finding_boxes(c, args.png_dir)
    h45 = bx[(bx.fb >= 4) & (bx.partition == "test")]
    pos_of = {b: i for i, b in enumerate(test)}
    side = np.full(len(test), np.nan)
    for b, v in h45.groupby("b").side.max().items():
        side[pos_of[b]] = v
    models = ["LOCAL", "CONTRA", "ABMIL", "RANDREF", "LOCAL+CONTRA"]
    edges = sc["size_bins_px"] + [np.inf]
    res["by_size"] = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        sub = (y == 0) | ((side >= lo) & (side < hi))
        res["by_size"][f"{lo}-{hi if np.isfinite(hi) else 'inf'}"] = {"n_pos": int((sub & (y == 1)).sum()), **{k: auroc(y[sub], S[k][sub]) for k in models}}
    res["by_size"]["positives_without_box"] = int(((y == 1) & np.isnan(side)).sum())
    res["by_category"] = {}
    for cat in sc["categories"]:
        inc = np.zeros(len(test), bool)
        for b in set(h45.b[h45.finding_categories.str.contains(f"'{cat}'", regex=False)]):
            inc[pos_of[b]] = True
        sub = (y == 0) | inc
        res["by_category"][cat] = {"n_pos": int((sub & (y == 1)).sum()), **{k: auroc(y[sub], S[k][sub]) for k in models}}

    layout.results.mkdir(parents=True, exist_ok=True)
    (layout.results / "test_stats.json").write_text(json.dumps(res, indent=1))
    for k, v in res["main"]["auroc"].items():
        print(f"{k:14s} {v['point']:.4f} ({v['ci'][0]:.4f}-{v['ci'][1]:.4f})")
    for k, v in res["main"]["delta"].items():
        print(f"{k:28s} {v['point']:+.4f} ({v['ci'][0]:+.4f} to {v['ci'][1]:+.4f})")
    print("saved", layout.results / "test_stats.json")
