"""Contralateral feature predictor, residuals and cross-fitting.

For tile t of breast b (view v) the predictor estimates the standardised feature f~_t = (f_t - mu) / sd from the
tiles of the reference breast in the same view. Queries are Fourier encodings of the tile position (u, v); keys and
values are the reference tiles (feature embedding + Fourier position embedding + a learned context embedding). Two
pre-norm cross-attention layers (width 256, four heads), each followed by a residual MLP, and an output layer give
g^_t. Loss 1 - cos(g^_t, f~_t), no labels. Residual z_t = f~_t - ||f~_t|| g^_t / ||g^_t||, clipped to [-20, 20].
CONTRA uses the woman's own opposite breast as reference; RANDREF the opposite breast of a randomly chosen breast.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .mil import D_FEAT, TileBags


def fourier(p: torch.Tensor, n: int = 8) -> torch.Tensor:
    """[..., 2] positions -> [..., 4n]: sin and cos of k * pi * p for k = 1..n, per coordinate."""
    f = torch.arange(1, n + 1, device=p.device).float() * np.pi
    x = p.unsqueeze(-1) * f
    return torch.cat([torch.sin(x), torch.cos(x)], -1).flatten(-2)


class ContraPredictor(nn.Module):
    def __init__(self, width: int = 256, heads: int = 4, layers: int = 2, n_freq: int = 8):
        super().__init__()
        self.heads, self.n_freq = heads, n_freq
        self.inp = nn.Linear(D_FEAT, width)
        self.pe = nn.Sequential(nn.Linear(4 * n_freq, width), nn.GELU(), nn.Linear(width, width))
        self.qpe = nn.Sequential(nn.Linear(4 * n_freq, width), nn.GELU(), nn.Linear(width, width))
        self.ctx_embed = nn.Parameter(torch.zeros(1, width))  # learned embedding added to every reference tile
        self.attn = nn.ModuleList([nn.MultiheadAttention(width, heads, batch_first=True) for _ in range(layers)])
        self.ff = nn.ModuleList([nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)) for _ in range(layers)])
        self.ln = nn.ModuleList([nn.LayerNorm(width) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, D_FEAT))

    def forward(self, p_t, kv_f, kv_p, allow):
        """p_t [N, T, 2] query positions; kv_f [N, S, 384] standardised reference features; kv_p [N, S, 2];
        allow [N, T, S] attention mask. Returns (g^ [N, T, 384], queries without any reference tile [N, T])."""
        # the embedding is gathered per reference tile (not broadcast) so that its gradient is accumulated in the
        # same order as in the reported runs
        idx = torch.zeros(kv_f.shape[1], dtype=torch.long, device=kv_f.device)
        kv = self.inp(kv_f) + self.pe(fourier(kv_p, self.n_freq)) + self.ctx_embed[idx]
        q = self.qpe(fourier(p_t, self.n_freq))
        none = ~allow.any(-1, keepdim=True)
        allow = allow | none
        mask = (~allow).repeat_interleave(self.heads, 0)
        for a, ff, ln in zip(self.attn, self.ff, self.ln):
            q = q + a(ln(q), kv, kv, attn_mask=mask)[0]
            q = q + ff(q)
        return self.out(q), none.squeeze(-1)


def residual(z: torch.Tensor, o: torch.Tensor, clamp: float) -> torch.Tensor:
    """z - ||z|| o / ||o|| (the prediction rescaled to the norm of the standardised feature), clipped to [-clamp, clamp].
    The norm of o is floored at 1e-6."""
    pred = o * (z.norm(dim=-1, keepdim=True) / o.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    return (z - pred).clamp(-clamp, clamp)


def _context(bags: TileBags, ii, ref):
    """Queries of breasts ii and the tiles of their reference breasts ref[ii], flattened over views."""
    jj = ref[ii]
    B = len(ii)
    f, p, m = bags.X[ii].float(), bags.P[ii], bags.M[ii]
    T = f.shape[2]
    g, pg, mg = bags.X[jj].float(), bags.P[jj], bags.M[jj]
    hc = bags.has_contra[ii].view(B, 1, 1).expand(B, 2, 1).reshape(B * 2, 1)
    mg = mg.reshape(B * 2, -1) & hc
    allow = mg.unsqueeze(1).expand(B * 2, T, -1)
    return p.reshape(B * 2, T, 2), g.reshape(B * 2, -1, D_FEAT), pg.reshape(B * 2, -1, 2), allow, f.reshape(B * 2, T, D_FEAT), m.reshape(B * 2, T)


def train_predictor(bags: TileBags, cfg: dict, exclude_fold: int | None = None, random_reference: bool = False, log=print):
    """Train one predictor on development breasts that have a contralateral breast (all BI-RADS, no labels), minus
    CV fold `exclude_fold` if given. 400 of these breasts are held back; the epoch with the lowest held-back loss is
    kept. With random_reference, breast i is predicted from the reference ref[perm[i]], perm a fixed random
    permutation of all cohort rows. Returns residuals Z [B, 2, T, 384] float16 and validity V [B, 2, T] for all rows."""
    pc = cfg["predictor"]
    dev_dev = bags.device
    torch.manual_seed(pc["seed"])
    c = bags.cohort
    ref = bags.contra
    if random_reference:
        g = torch.Generator(device="cpu").manual_seed(pc["randref_permutation_seed"])
        ref = ref[torch.randperm(len(c), generator=g).to(dev_dev)]
    dev = np.array(c.partition.isin(cfg["data"]["dev_partitions"]).to_numpy())
    dev &= c.contra.to_numpy() >= 0
    if exclude_fold is not None:
        dev &= c.fold.to_numpy() != int(exclude_fold)
    rows = np.flatnonzero(dev)
    rng = np.random.default_rng(pc["seed"])
    rng.shuffle(rows)
    hold, train = rows[: pc["holdout_breasts"]], rows[pc["holdout_breasts"] :]
    tr_t = torch.as_tensor(train, device=dev_dev)
    allf = bags.X[tr_t].float()[bags.M[tr_t]]
    mu, sd = allf.mean(0), allf.std(0).clamp_min(1e-3)
    del allf
    model = ContraPredictor(pc["width"], pc["heads"], pc["layers"], pc["fourier_frequencies"]).to(dev_dev)
    opt = torch.optim.AdamW(model.parameters(), lr=pc["lr"], weight_decay=pc["weight_decay"])

    def forward(ii):
        pt, kf, kp, allow, f, mq = _context(bags, ii, ref)
        o, none = model(pt, (kf - mu) / sd, kp, allow)
        return o, f, mq & ~none

    def batch_loss(ii):
        o, f, mq = forward(torch.as_tensor(ii, device=dev_dev))
        err = 1 - F.cosine_similarity(o, (f - mu) / sd, dim=-1)
        return (err * mq).sum() / mq.sum()

    t0 = time.time()
    best, best_state = 1e9, None
    for ep in range(pc["epochs"]):
        model.train()
        order = rng.permutation(train)
        for s in range(0, len(order), pc["batch"]):
            loss = batch_loss(order[s : s + pc["batch"]])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            hl = np.mean([float(batch_loss(hold[s : s + 64])) for s in range(0, len(hold), 64)])
        if hl < best:
            best = hl
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        log(f"epoch {ep + 1} held-back loss {hl:.4f} ({time.time() - t0:.0f}s)")
    model.load_state_dict(best_state)
    model.eval()
    Z = torch.zeros_like(bags.X)
    V = torch.zeros(bags.M.shape, dtype=torch.bool, device=dev_dev)
    with torch.no_grad():
        for s in range(0, len(c), 64):
            ii = torch.arange(s, min(s + 64, len(c)), device=dev_dev)
            o, f, mq = forward(ii)
            B = len(ii)
            Z[ii] = residual((f - mu) / sd, o, pc["clamp"]).reshape(B, 2, -1, D_FEAT).half()
            V[ii] = mq.reshape(B, 2, -1)
    return Z.cpu(), V.cpu(), best


def crossfit(fold_residuals: list[tuple[torch.Tensor, torch.Tensor]], fold: np.ndarray):
    """Cross-fitted residuals: a development breast of fold j takes the residual of the predictor trained without
    fold j; every other breast (test) takes the mean of the residuals of all predictors (float32 mean, stored as
    float16). Validity of non-development breasts is taken from the last predictor."""
    dev = ~np.isnan(fold)
    dev_t = torch.as_tensor(dev)
    Z = V = acc = None
    for j, (Zj, Vj) in enumerate(fold_residuals):
        if Z is None:
            Z, V = torch.zeros_like(Zj), Vj.clone()
            acc = torch.zeros(Zj[~dev_t].shape, dtype=torch.float32)
        rows = torch.as_tensor(np.flatnonzero(fold == j))
        Z[rows] = Zj[rows]
        V[rows] = Vj[rows]
        acc += Zj[~dev_t].float() / len(fold_residuals)
    Z[~dev_t] = acc.half()
    return Z, V
