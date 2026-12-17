"""AUROC, score standardisation, fusion and the paired study-cluster bootstrap."""
import numpy as np
from scipy.stats import rankdata


def auroc(y, s) -> float:
    """Area under the ROC curve by the rank-sum formula, ties receiving average ranks. NaN if a class is empty.
    Scores are ranked in their own precision (float32 tile logits are not converted)."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s)
    if not np.isfinite(s).all():
        raise ValueError("non-finite score")
    r = rankdata(s)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def logit(p, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def zscore(s) -> np.ndarray:
    """(s - mean) / standard deviation over the given breasts (population standard deviation, ddof = 0)."""
    s = np.asarray(s, float)
    if not np.isfinite(s).all():
        raise ValueError("non-finite score")
    return (s - s.mean()) / s.std()


def fold_z(s, fold, mask) -> np.ndarray:
    """z-score within each cross-validation fold over the held-out breasts of that fold; NaN outside mask."""
    out = np.full(len(s), np.nan)
    for f in np.unique(fold[mask]):
        m = mask & (fold == f)
        out[m] = zscore(s[m])
    return out


def fuse(z_a, z_b) -> np.ndarray:
    """Equal-weight fusion of two standardised scores: s_F = (z_a + z_b) / 2."""
    return (np.asarray(z_a) + np.asarray(z_b)) / 2


def cluster_bootstrap(studies: np.ndarray, idx: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    """Bootstrap replicates that resample studies with replacement; each replicate lists the row indices (into the
    full arrays) of all breasts of the drawn studies, so both breasts of a study stay together."""
    st = studies[idx]
    us, inv = np.unique(st, return_inverse=True)
    members = [idx[inv == k] for k in range(len(us))]
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[k] for k in rng.integers(0, len(us), len(us))]) for _ in range(n_boot)]


def percentile_ci(values) -> list[float]:
    """95% percentile interval."""
    return [float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))]


def boot_aurocs(y, s, replicates, keep=None) -> np.ndarray:
    """AUROC of score s on every replicate, restricted to rows with keep[row] (all rows if keep is None)."""
    if keep is None:
        return np.array([auroc(y[b], s[b]) for b in replicates])
    return np.array([auroc(y[b[keep[b]]], s[b[keep[b]]]) for b in replicates])
