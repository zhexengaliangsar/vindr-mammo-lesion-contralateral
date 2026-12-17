"""Tile bags of frozen features and the attention heads ABMIL, CONTRA and RANDREF.

Every breast is a bag of at most `max_tiles` tiles per view (CC, MLO). A head maps each tile to 256 dimensions,
pools the tiles of each view with gated attention, adds a learned view embedding, averages the two views and gives
four cumulative logits g_b + theta_k of an ordinal model of the five BI-RADS categories,
P(Y_b > k) = sigmoid(g_b + theta_k), k = 1..4. The breast score is P(Y_b > 3) = P(BI-RADS >= 4).
CONTRA and RANDREF additionally receive the residual z of a feature predictor, as [f, z, |z|], and a learned
encoding of the tile position.
"""
import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from .features import project
from .tiles import tile_positions

D_FEAT = 384  # frozen ViT-B/14 tile feature after PCA


class TileBags:
    """Padded tile bags of all included breasts on the GPU.

    X [B, 2, T, 384] float16 PCA-projected tile features, P [B, 2, T, 2] normalised positions (u from the chest wall,
    v vertical), M [B, 2, T] validity mask, y5 [B] BI-RADS - 1, contra [B] row of the contralateral breast (the breast
    itself if absent), has_contra [B]. Tiles with foreground below min_foreground are dropped; views with more than
    T = max_tiles tiles keep T evenly spaced tiles in tile order. The tile cache already holds at most 128 tiles per
    view (highest foreground first), so with T = 128 the even spacing never applies."""

    def __init__(self, cohort: pd.DataFrame, tiles_npz, features_npy, pca_npz, cfg: dict, device: str = "cuda"):
        z = np.load(tiles_npz)
        ids = z["ids"].astype(str)
        idx = {k: i for i, k in enumerate(ids)}
        off = z["offsets"]
        pz = np.load(pca_npz)
        raw = np.load(features_npy, mmap_mode="r")
        feat = project(raw, pz["mean"], pz["comp"], cfg["features"]["pca_chunk"])
        xyxy = z["xyxy"].astype(np.float32)
        fg = z["fg"].astype(np.float32)
        bbox = z["breast_box"].astype(np.float32)
        shape = z["png_shape"]
        min_fg, T = cfg["tiles"]["min_foreground"], cfg["heads"]["max_tiles"]
        per_image = {}

        def image(img):
            if img not in per_image:
                i = idx[img]
                a, b = off[i], off[i + 1]
                keep = fg[a:b] >= min_fg
                per_image[img] = (feat[a:b][keep], tile_positions(xyxy[a:b][keep], bbox[i], shape[i]))
            return per_image[img]

        B = len(cohort)
        X = np.zeros((B, 2, T, D_FEAT), np.float16)
        P = np.zeros((B, 2, T, 2), np.float32)
        M = np.zeros((B, 2, T), bool)
        for b, r in enumerate(cohort.itertuples()):
            for v, img in enumerate([r.cc_image_id, r.mlo_image_id]):
                f, p = image(img)
                if len(f) > T:
                    sel = np.linspace(0, len(f) - 1, T).round().astype(int)
                    f, p = f[sel], p[sel]
                X[b, v, : len(f)] = f
                P[b, v, : len(f)] = p
                M[b, v, : len(f)] = True
        self.cohort = cohort
        self.X = torch.as_tensor(X, device=device)
        self.P = torch.as_tensor(P, device=device)
        self.M = torch.as_tensor(M, device=device)
        self.y5 = torch.as_tensor(cohort.birads.to_numpy() - 1, device=device)
        contra = cohort.contra.to_numpy().copy()
        self.has_contra = torch.as_tensor(contra >= 0, device=device)
        contra[contra < 0] = np.arange(B)[contra < 0]
        self.contra = torch.as_tensor(contra, device=device)
        self.device = device


class GatedPool(nn.Module):
    """Gated attention pooling over tiles (Ilse et al., 2018): a = softmax(w^T (tanh(V h) * sigmoid(U h)))."""

    def __init__(self, h: int, a: int):
        super().__init__()
        self.V, self.U, self.w = nn.Linear(h, a), nn.Linear(h, a), nn.Linear(a, 1)

    def forward(self, h, m):
        s = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        s = s.masked_fill(~m, -1e4)
        a = torch.softmax(s, -1)
        return (a.unsqueeze(-1) * h).sum(-2), a


class OrdinalOut(nn.Module):
    """Cumulative logits g_b + theta_k, k = 1..4, from one linear projection and four learned cut-points."""

    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(d, 1)
        self.cut = nn.Parameter(torch.tensor([1.5, 0.5, -0.5, -1.5]))

    def forward(self, h):
        return self.lin(h) + self.cut


class AbmilHead(nn.Module):
    """ABMIL: tile feature -> Linear(384, 256) + GELU + dropout, gated attention per view, learned view embedding,
    mean over the two views, LayerNorm + dropout + ordinal output."""

    def __init__(self, hidden: int = 256, attention_hidden: int = 128, dropout: float = 0.25):
        super().__init__()
        self.inst = nn.Sequential(nn.Linear(D_FEAT, hidden), nn.GELU(), nn.Dropout(dropout))
        self.pool = GatedPool(hidden, attention_hidden)
        self.view = nn.Parameter(torch.zeros(2, hidden))
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), OrdinalOut(hidden))

    def instances(self, bags: TileBags, ii, m):
        return self.inst(bags.X[ii].float())

    def forward(self, bags: TileBags, ii, m):
        z, _ = self.pool(self.instances(bags, ii, m), m)
        return self.out((z + self.view).mean(1))


class ResidualHead(AbmilHead):
    """CONTRA (residual from the contralateral predictor) and RANDREF (residual from the random-reference predictor).
    Tile input [f, z * valid, |z * valid|] (3 x 384) -> Linear(1152, 256) + GELU + dropout, plus a position encoding
    MLP(2 -> 32 -> 256) of (u, v). The base layers are created first and the input layer is then replaced, so that a
    given seed yields the same initial weights as the reported runs."""

    def __init__(self, residual: tuple[torch.Tensor, torch.Tensor], hidden: int = 256, attention_hidden: int = 128, dropout: float = 0.25):
        super().__init__(hidden, attention_hidden, dropout)
        self.inst = nn.Sequential(nn.Linear(3 * D_FEAT, hidden), nn.GELU(), nn.Dropout(dropout))
        self.pos = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, hidden))
        self.Z, self.V = residual  # [B, 2, T, 384] float16 and [B, 2, T] bool, on the bags' device

    def instances(self, bags: TileBags, ii, m):
        z = self.Z[ii].float() * self.V[ii].unsqueeze(-1).float()
        return self.inst(torch.cat([bags.X[ii].float(), z, z.abs()], -1)) + self.pos(bags.P[ii])


def load_residual(path, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    d = torch.load(path)
    return d["Z"].to(device), d["V"].to(device)


def make_head(name: str, bags: TileBags, layout, cfg: dict):
    """Constructor of a fresh head: abmil, contra (cross-fitted contralateral residuals) or randref (residuals of the
    random-reference predictor). Residuals are loaded once and shared by all models."""
    h = cfg["heads"]
    kw = dict(hidden=h["hidden"], attention_hidden=h["attention_hidden"], dropout=h["dropout"])
    if name == "abmil":
        return lambda: AbmilHead(**kw)
    residual = load_residual(layout.residual(name), bags.device)
    return lambda: ResidualHead(residual, **kw)


# ---------------------------------------------------------------- ordinal likelihood and training
def class_probs(logits):
    """Five class probabilities from four cumulative logits, floored at 1e-7."""
    p_gt = torch.sigmoid(logits)
    p_gt = torch.cat([torch.ones_like(p_gt[:, :1]), p_gt, torch.zeros_like(p_gt[:, :1])], 1)
    return (p_gt[:, :-1] - p_gt[:, 1:]).clamp_min(1e-7)


def ordinal_loss(logits, y, w):
    """Class-weighted negative log-likelihood of the ordinal model, sum_b w_{y_b} (-log P(Y_b = y_b)) / sum_b w_{y_b}."""
    t = F.one_hot(y, 5).float()
    return -(w[y] * (t * class_probs(logits).log()).sum(1)).sum() / w[y].sum()


def ordinal_nll(logits, y, w):
    return -(w[y] * class_probs(logits).gather(1, y[:, None]).squeeze(1).log()).sum() / w[y].sum()


def score_ge4(logits):
    return torch.sigmoid(logits[:, 2])  # P(Y > 3) = P(BI-RADS >= 4)


@torch.no_grad()
def evaluate_loss(model, bags, idx, w) -> float:
    model.eval()
    tot, n = 0.0, 0
    for s in range(0, len(idx), 256):
        ii = torch.as_tensor(idx[s : s + 256], device=bags.device)
        tot += float(ordinal_nll(model(bags, ii, bags.M[ii]), bags.y5[ii], w)) * len(ii)
        n += len(ii)
    return tot / n


@torch.no_grad()
def predict(model, bags, idx) -> np.ndarray:
    """P(BI-RADS >= 4) of the given breasts."""
    model.eval()
    out = []
    for s in range(0, len(idx), 256):
        ii = torch.as_tensor(idx[s : s + 256], device=bags.device)
        out.append(score_ge4(model(bags, ii, bags.M[ii])).float().cpu().numpy())
    return np.concatenate(out)


def train_head(make_model, bags: TileBags, train_idx, val_idx, test_idx, seed: int, cfg: dict):
    """AdamW, batches of breasts in random order, tile dropout (each valid tile dropped with probability
    tile_dropout; a view that would lose all tiles keeps them), gradient clipping, class weights
    w_k = (N / N_k)^0.5 normalised to mean one over the training breasts. Early stopping on the weighted ordinal
    NLL of the validation breasts (patience in epochs); the best epoch is kept. Returns (P(BI-RADS >= 4) of
    test_idx, model)."""
    h = cfg["heads"]
    dev = bags.device
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=h["lr"], weight_decay=h["weight_decay"])
    y = bags.y5
    tr_t = torch.as_tensor(train_idx, device=dev)
    counts = torch.bincount(y[tr_t], minlength=5).float()
    w = (counts.sum() / counts.clamp_min(1)) ** 0.5
    w = w / w[y[tr_t]].mean()
    best, best_state, stale = math.inf, None, 0
    rng = np.random.default_rng(seed)
    for _ in range(h["max_epochs"]):
        model.train()
        order = rng.permutation(train_idx)
        for s in range(0, len(order), h["batch"]):
            ii = torch.as_tensor(order[s : s + h["batch"]], device=dev)
            m = bags.M[ii]
            if h["tile_dropout"] > 0:
                keep = m & (torch.rand(m.shape, device=dev) >= h["tile_dropout"])
                m = torch.where(keep.any(-1, keepdim=True), keep, m)
            loss = ordinal_loss(model(bags, ii, m), y[ii], w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), h["grad_clip"])
            opt.step()
        vl = evaluate_loss(model, bags, val_idx, w)
        if vl < best - 1e-5:
            best, stale = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= h["patience"]:
                break
    model.load_state_dict(best_state)
    return predict(model, bags, test_idx), model


def cv_heads(make_model, bags: TileBags, seeds, cfg: dict, folds=None) -> np.ndarray:
    """Out-of-fold P(BI-RADS >= 4), [len(seeds), B] (NaN outside the development folds). For fold f and seed s
    the model is trained on the other folds minus inner fold 0 (k = 7 study split, seed s), stopped on inner fold 0,
    with training seed 100 s + f."""
    from .cohort import DEV_PARTS, study_folds

    c = bags.cohort
    fold = c.fold.to_numpy()
    dev = ~np.isnan(fold)
    preds = np.full((len(seeds), len(c)), np.nan)
    for si, seed in enumerate(seeds):
        for f in range(cfg["cv"]["folds"]) if folds is None else folds:
            te = np.flatnonzero(fold == f)
            tr_all = np.flatnonzero(dev & (fold != f))
            inner = study_folds(c.iloc[tr_all], DEV_PARTS, k=cfg["cv"]["inner_folds"], seed=seed).to_numpy()
            va, tr = tr_all[inner == 0], tr_all[inner != 0]
            preds[si, te], _ = train_head(make_model, bags, tr, va, te, seed=seed * 100 + f, cfg=cfg)
    return preds
