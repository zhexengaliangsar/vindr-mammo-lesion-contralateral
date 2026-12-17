"""Breast-level cohort, partitions, cross-validation folds, duplicate links and finding boxes.

Unit of analysis: the breast (one CC and one MLO image). Label: breast BI-RADS >= 4.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DEV_PARTS = ["fit", "validation", "calibration"]


# ---------------------------------------------------------------- cohort construction from the annotation files
def _parse_birads(value) -> float:
    match = re.fullmatch(r"(?:BI[- _]?RADS\s*)?([0-6])(?:\.0)?", str(value).strip().upper())
    return int(match.group(1)) if match else np.nan


def _parse_density(value) -> str:
    match = re.fullmatch(r"(?:DENSITY\s*)?([ABCD])", str(value).strip().upper())
    return match.group(1) if match else "UNK"


def _read_annotations(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False)
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    frame["study_id"] = frame["study_id"].astype(str).str.strip()
    frame["image_id"] = frame["image_id"].astype(str).str.strip().str.lower()
    frame["laterality"] = frame["laterality"].astype(str).str.upper().str.strip()
    frame["view_position"] = frame["view_position"].astype(str).str.upper().str.strip()
    frame["official_split"] = frame["split"].astype(str).str.lower().str.strip().replace({"train": "training"})
    frame["birads"] = frame["breast_birads"].map(_parse_birads)
    frame["density"] = frame["breast_density"].map(_parse_density)
    return frame


def _split_ids(ids, labels, test_size, seed):
    """Stratified split by study-level BI-RADS; unstratified if a stratum has fewer than two studies."""
    labels = np.asarray(labels)
    counts = pd.Series(labels).value_counts()
    strat = labels if len(counts) > 1 and counts.min() >= 2 else None
    try:
        return train_test_split(ids, test_size=test_size, random_state=seed, stratify=strat)
    except ValueError:
        return train_test_split(ids, test_size=test_size, random_state=seed)


def build_cohort(png_dir: str | Path, cfg: dict) -> pd.DataFrame:
    """One row per breast with QC status and partition.

    Images are excluded when their breast-level fields are invalid or disagree between the two annotation files.
    A breast is included when it has exactly one CC and one MLO image with a PNG in its study folder and one BI-RADS
    value; a study is used only when both breasts are included. Official training studies are split by study into
    fit / validation / calibration, stratified by the highest BI-RADS of the study; official test studies form the
    test partition."""
    root = Path(png_dir)
    png_lookup, png_study = {}, {}
    for path in (root / "images").rglob("*.png"):
        key = path.stem.lower()
        if key in png_lookup:
            raise ValueError(f"repeated PNG image id {key}")
        png_lookup[key], png_study[key] = path, path.parent.name
    raw = _read_annotations(root / "breast-level_annotations.csv")
    fnd = _read_annotations(root / "finding_annotations.csv")
    invalid = (raw.birads.isna() | ~raw.birads.between(1, 5) | ~raw.laterality.isin(["L", "R"]) | ~raw.view_position.isin(["CC", "MLO"])
               | ~raw.official_split.isin(["training", "test"]) | ~(raw.height > 0) | ~(raw.width > 0))
    identity = ["study_id", "laterality", "view_position", "birads", "density", "official_split"]
    raw["signature"] = raw[identity].astype(str).agg("|".join, axis=1)
    conflicts = raw.groupby("image_id").signature.nunique()
    bad = set(conflicts[conflicts > 1].index)
    check_cols = identity + ["height", "width"]
    both = fnd[["image_id", *check_cols]].merge(raw.drop_duplicates("image_id")[["image_id", *check_cols]], on="image_id", how="left",
                                                suffixes=("", "_image"), indicator=True)
    differs = np.zeros(len(both), bool)
    for col in check_cols:
        differs |= (both[col].astype(str) != both[f"{col}_image"].astype(str)).to_numpy()
    bad |= set(both.loc[differs & (both._merge == "both").to_numpy(), "image_id"])
    ann = raw[~raw.image_id.isin(bad) & ~invalid].drop_duplicates("image_id")[["image_id", *identity]].copy()
    ann["birads"] = ann.birads.astype(int)
    if (raw.groupby("study_id").official_split.nunique() > 1).any():
        raise ValueError("a study occurs in both official splits")
    ann["has_png"] = ann.image_id.isin(png_lookup)
    ann["png_folder_ok"] = [png_study.get(i, s) == s for i, s in zip(ann.image_id, ann.study_id)]

    rows = []
    for (sid, side), g in ann.groupby(["study_id", "laterality"], sort=True):
        reason = []
        cc, mlo = g[g.view_position == "CC"], g[g.view_position == "MLO"]
        if g.birads.nunique() != 1:
            reason.append("conflicting_birads")
        if len(cc) != 1:
            reason.append("missing_or_repeated_CC")
        if len(mlo) != 1:
            reason.append("missing_or_repeated_MLO")
        if not g.has_png.all():
            reason.append("missing_png")
        if not g.png_folder_ok.all():
            reason.append("png_folder_differs_from_study_id")
        rows.append({"study_id": str(sid), "breast_id": f"{sid}_{side}", "laterality": side,
                     "birads": int(g.birads.iloc[0]) if g.birads.nunique() == 1 else np.nan,
                     "density": str(g.density.iloc[0]) if g.density.nunique() == 1 else "CONFLICT",
                     "official_split": g.official_split.iloc[0],
                     "cc_image_id": cc.image_id.iloc[0] if len(cc) == 1 else "", "mlo_image_id": mlo.image_id.iloc[0] if len(mlo) == 1 else "",
                     "qc_status": "included" if not reason else "excluded", "qc_reason": ";".join(sorted(set(reason)))})
    cohort = pd.DataFrame(rows)
    eligible = cohort[cohort.qc_status == "included"]
    complete = eligible.groupby("study_id").size()
    eligible = eligible[eligible.study_id.isin(complete[complete == 2].index)]
    lost = (cohort.qc_status == "included") & ~cohort.breast_id.isin(eligible.breast_id)
    cohort.loc[lost, ["qc_status", "qc_reason"]] = ["excluded", "other_breast_of_study_excluded"]

    c = cfg["cohort"]
    profile = eligible[eligible.official_split == "training"].groupby("study_id").birads.max().reset_index(name="study_birads")
    lab = profile.set_index("study_id").study_birads
    fit_ids, rest_ids = _split_ids(profile.study_id.to_numpy(), profile.study_birads.to_numpy(), 1 - c["fit_fraction"], c["split_seed"])
    val_share = c["calibration_fraction"] / (c["validation_fraction"] + c["calibration_fraction"])
    val_ids, cal_ids = _split_ids(rest_ids, lab.loc[rest_ids].to_numpy(), val_share, c["split_seed"] + 1)
    pmap = {**{s: "fit" for s in fit_ids}, **{s: "validation" for s in val_ids}, **{s: "calibration" for s in cal_ids},
            **{s: "test" for s in eligible.loc[eligible.official_split == "test", "study_id"].unique()}}
    cohort["partition"] = cohort.study_id.map(pmap).fillna("not_used")
    return cohort


# ---------------------------------------------------------------- cohort as used by all experiments
def study_folds(cohort: pd.DataFrame, parts: list[str], k: int, seed: int) -> pd.Series:
    """k study-level folds, stratified by the highest BI-RADS of the study: within each stratum the studies are
    shuffled and dealt to folds in turn. NaN for studies outside `parts`."""
    sub = cohort[cohort.partition.isin(parts)]
    st = sub.groupby("study_id").birads.max()
    rng = np.random.default_rng(seed)
    fold = {}
    for _, g in st.groupby(st):
        s = g.index.to_numpy().copy()
        rng.shuffle(s)
        for j, sid in enumerate(s):
            fold[sid] = j % k
    return cohort.study_id.map(fold)


def load_cohort(path: str | Path, cfg: dict) -> pd.DataFrame:
    """Included breasts in file order with label y = 1[BI-RADS >= 4], index of the contralateral breast (-1 if
    absent), development flag and cross-validation fold (NaN outside the development partitions)."""
    c = pd.read_csv(path)
    c = c[c.qc_status == "included"].reset_index(drop=True)
    c["y"] = (c.birads >= 4).astype(int)
    bid = {b: i for i, b in enumerate(c.breast_id)}
    other = c.study_id + "_" + c.laterality.map({"L": "R", "R": "L"})
    c["contra"] = other.map(bid).fillna(-1).astype(int)
    c["fold"] = study_folds(c, DEV_PARTS, k=cfg["cv"]["folds"], seed=cfg["cv"]["fold_seed"])
    c["dev"] = c.partition.isin(DEV_PARTS)
    return c


def duplicate_partners(pairs_csv: str | Path) -> dict[str, set[str]]:
    """study_id -> studies with near-identical images (copies) (columns study_a, study_b of the duplicate finder)."""
    d = pd.read_csv(pairs_csv)
    out: dict[str, set[str]] = {}
    for a, b in zip(d.study_a, d.study_b):
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return out


def _copies(dup: dict, studies: set) -> set:
    return set().union(*[dup.get(s, set()) for s in studies]) if studies else set()


def cv_study_sets(c: pd.DataFrame, fold: int, seed: int, dup: dict, cfg: dict) -> tuple[set, set, set]:
    """Held-out, inner-validation and training studies of one CV fold for LOCAL and the grafting variants.
    Inner validation = inner fold 0 of a k=7 study split of the training folds (seed = run seed). Studies with an
    copy (near-identical study) in the held-out fold are removed from training and inner validation; studies with a copy in the inner
    validation are removed from training."""
    f_arr, dev = c.fold.to_numpy(), c.dev.to_numpy()
    held = set(c.study_id[f_arr == fold])
    tr_all = np.flatnonzero(dev & (f_arr != fold))
    inner = study_folds(c.iloc[tr_all], DEV_PARTS, k=cfg["cv"]["inner_folds"], seed=seed).to_numpy()
    va = set(c.study_id.iloc[tr_all[inner == 0]])
    tr = set(c.study_id.iloc[tr_all[inner != 0]])
    va -= _copies(dup, held)
    tr -= _copies(dup, held) | _copies(dup, va)
    assert not (tr & held) and not (va & held) and not (tr & va)
    assert not (_copies(dup, tr) & held) and not (_copies(dup, tr) & va)
    return held, va, tr


def test_study_sets(c: pd.DataFrame, target: str, dup: dict) -> tuple[set, set, set]:
    """Training (fit), validation and target studies for the final LOCAL models. Fit studies with a copy in test,
    validation or the target, and validation studies with a copy in test or the target, are removed."""
    part = c.partition.to_numpy()
    S = {p: set(c.study_id[part == p]) for p in ["fit", "validation", "calibration", "test"]}
    tgt = S[target]
    va = S["validation"] - _copies(dup, S["test"]) - _copies(dup, tgt)
    tr = S["fit"] - _copies(dup, S["test"]) - _copies(dup, S["validation"]) - _copies(dup, tgt)
    assert not (tr & S["test"]) and not (va & S["test"])
    assert not (_copies(dup, S["test"]) & (tr | va))
    assert not (_copies(dup, va) & tr)
    assert not (tr & va) and not (tgt & (tr | va)) and not (_copies(dup, tgt) & (tr | va))
    return tr, va, tgt


def finding_boxes(c: pd.DataFrame, png_dir: str | Path) -> pd.DataFrame:
    """All finding boxes of included images in PNG pixels (scaled by PNG size / DICOM size per axis), with finding
    BI-RADS `fb`, the breast row `b`, the view (0 = CC, 1 = MLO) and the box side sqrt(width * height) in PNG px."""
    root = Path(png_dir)
    fa = pd.read_csv(root / "finding_annotations.csv")
    sz = pd.read_csv(root / "image_sizes.csv").set_index("image_id")
    fa["fb"] = fa.finding_birads.astype(str).str.extract(r"(\d)").astype(float)
    fa = fa[fa.xmin.notna()].copy()
    long = pd.concat([c[["study_id", "breast_id", "birads", "partition"]].assign(image_id=c[k], view=v, b=np.arange(len(c)))
                      for k, v in [("cc_image_id", 0), ("mlo_image_id", 1)]])
    m = fa.merge(long, on="image_id", suffixes=("_f", ""))
    sx = sz.loc[m.image_id]
    kx = (sx.png_width / sx.orig_width).to_numpy()
    ky = (sx.png_height / sx.orig_height).to_numpy()
    m["x0"], m["x1"] = m.xmin.to_numpy() * kx, m.xmax.to_numpy() * kx
    m["y0"], m["y1"] = m.ymin.to_numpy() * ky, m.ymax.to_numpy() * ky
    m["side"] = np.sqrt((m.x1 - m.x0) * (m.y1 - m.y0))
    return m.reset_index(drop=True)
