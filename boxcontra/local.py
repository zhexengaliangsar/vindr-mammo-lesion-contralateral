"""LOCAL: box-supervised token-level fine-tuning of DINOv2 ViT-S/14, and the two grafting variants.

Variants (paper names):
  local        lesion crops and negative crops only
  graft_own    adds graft/sham pairs whose recipient is the woman's own opposite breast
  graft_other  adds graft/sham pairs whose recipient is a breast of another woman
Every 224 px input gets a 16 x 16 map of token labels (1 lesion, 0 background, -1 ignored). The tile logit is the mean
of the 5 highest token logits. Loss = token BCE + tile BCE (+ for pairs softplus(-(s_graft - s_sham))). Breast score
at inference = mean over CC and MLO of the mean of the 3 highest tile logits; boxes are never used for scoring.
"""
from __future__ import annotations

import concurrent.futures
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .features import IMAGENET_MEAN, IMAGENET_STD, load_dinov2
from .io import load_png
from .lesion_bank import LesionBank
from .stats import auroc

T = 224
VARIANTS = ("local", "graft_own", "graft_other")


# ---------------------------------------------------------------- model
class LocalNet(torch.nn.Module):
    """DINOv2 ViT-S/14 (all layers trained) with a linear head giving one lesion logit per patch token."""

    def __init__(self, cfg: dict, hub_dir):
        super().__init__()
        f = cfg["features"]
        self.enc = load_dinov2(f["local_backbone"], f["hub_commit"], hub_dir, device="cpu")
        self.head = torch.nn.Linear(self.enc.embed_dim, 1)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x_uint8: torch.Tensor) -> torch.Tensor:
        """[B, 224, 224] uint8 -> token logits [B, 256]."""
        x = x_uint8.float().div(255).unsqueeze(1).expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        return self.head(self.enc.forward_features(x)["x_norm_patchtokens"]).squeeze(-1)


def tile_logit(tok: torch.Tensor, k: int = 5) -> torch.Tensor:
    """Mean of the k highest token logits, [..., 256] -> [...]."""
    return tok.float().topk(k, dim=-1).values.mean(-1)


def param_groups(model: LocalNet, cfg: dict) -> list[dict]:
    """Layer-wise learning-rate decay: transformer block i (1..12) gets top_lr * decay^(13 - i), the final LayerNorm
    top_lr, patch embedding and tokens top_lr * decay^13, the token head head_lr. No weight decay on biases, norm
    weights, position embedding and class/mask tokens."""
    lc = cfg["local"]
    enc = model.enc
    nb = len(enc.blocks)
    groups: dict = {}

    def add(p, name, layer_lr):
        no_wd = p.ndim == 1 or name.endswith("pos_embed") or "cls_token" in name or "mask_token" in name or "register" in name
        groups.setdefault((layer_lr, no_wd), []).append(p)

    for name, p in enc.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("blocks."):
            layer = int(name.split(".")[1]) + 1
        elif name.startswith("norm"):
            layer = nb + 1
        else:
            layer = 0
        add(p, name, lc["top_lr"] * lc["layer_decay"] ** (nb + 1 - layer))
    for name, p in model.head.named_parameters():
        add(p, name, lc["head_lr"])
    return [{"params": ps, "lr": l, "base_lr": l, "weight_decay": 0.0 if nw else lc["weight_decay"]} for (l, nw), ps in groups.items()]


def lr_factor(step: int, total: int, warm: int) -> float:
    """Linear warm-up over `warm` steps, then cosine decay to 0."""
    if step < warm:
        return (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return 0.5 * (1 + math.cos(math.pi * p))


# ---------------------------------------------------------------- training inputs
def label_map(h: int, w: int, rects) -> np.ndarray:
    """Pixel labels of a crop: 2 inside boxes of other findings (ignored), 1 inside BI-RADS 4-5 boxes (drawn last)."""
    lab = np.zeros((h, w), np.uint8)
    if rects is None:
        return lab
    for lv in (2, 1):
        for x0, y0, x1, y1, l in rects:
            if l == lv:
                lab[max(0, int(math.floor(y0))) : max(0, int(math.ceil(y1))), max(0, int(math.floor(x0))) : max(0, int(math.ceil(x1)))] = lv
    return lab


def draw_aug(rng: np.random.Generator, aug: bool, lc: dict) -> dict:
    """Random horizontal flip, rotation, scale, gamma, contrast and brightness (drawn in this order)."""
    if not aug:
        return dict(flip=False, rot=0.0, scale=1.0, gamma=1.0, contrast=1.0, bright=0.0)
    return dict(flip=bool(rng.random() < lc["flip_probability"]), rot=float(rng.uniform(-lc["rotation_deg"], lc["rotation_deg"])),
                scale=float(rng.uniform(*lc["scale_range"])), gamma=float(rng.uniform(*lc["gamma_range"])),
                contrast=float(rng.uniform(*lc["contrast_range"])), bright=float(rng.uniform(*lc["brightness_range"])))


def make_view(ctx: np.ndarray, lab: np.ndarray, cx: float, cy: float, a: dict, lc: dict):
    """224 x 224 input centred at (cx, cy) of the crop, with the geometric transform applied about the centre
    (bilinear for grey levels, nearest for labels, zero outside the crop) and the intensity transform
    x' = clip(x^gamma * contrast + brightness * 1[x > grey 5]) on [0, 1]. Token labels on the 16 x 16 grid of 14 px
    cells: 1 if >= 90% of the cell lies in a lesion box; otherwise, if a lesion is present but no cell reaches 90%,
    the most covered cell(s) are 1; other cells touching a lesion box or an ignored box are -1. Returns
    (image uint8 [224, 224], token labels int8 [256], tile label int8)."""
    th = math.radians(a["rot"])
    s = a["scale"]
    fx = -1.0 if a["flip"] else 1.0
    # destination (u, v) -> source p = c + s * R(th) * diag(fx, 1) * ((u, v) - 112)
    A = s * np.array([[math.cos(th) * fx, -math.sin(th)], [math.sin(th) * fx, math.cos(th)]])
    t = np.array([cx, cy]) - A @ np.array([T / 2, T / 2])
    Mx = np.concatenate([A, t[:, None]], 1).astype(np.float32)
    img = cv2.warpAffine(ctx, Mx, (T, T), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    lb = cv2.warpAffine(lab, Mx, (T, T), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if a["gamma"] != 1.0 or a["contrast"] != 1.0 or a["bright"] != 0.0:
        x = img.astype(np.float32) / 255
        fg = img > lc["foreground_grey"]
        x = np.clip(x, 0, 1) ** a["gamma"] * a["contrast"] + a["bright"] * fg
        img = (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
    blk = lb.reshape(16, 14, 16, 14)
    fpos = (blk == 1).mean((1, 3)).ravel()
    fign = (blk == 2).mean((1, 3)).ravel()
    tok = np.zeros(256, np.int8)
    tok[(fpos > 0) | (fign > 0)] = -1
    tok[fpos >= lc["token_positive_fraction"]] = 1
    if fpos.max() > 0 and not (tok == 1).any():
        tok[fpos == fpos.max()] = 1
    return img, tok, np.int8(1 if (tok == 1).any() else 0)


def target_rect(rects: np.ndarray, h: int, w: int) -> np.ndarray:
    """The lesion box (label 1) closest to the crop centre."""
    r = rects[rects[:, 4] == 1]
    cxy = np.stack([(r[:, 0] + r[:, 2]) / 2, (r[:, 1] + r[:, 3]) / 2], 1)
    return r[np.argmin(((cxy - [w / 2, h / 2]) ** 2).sum(1))]


def lesion_centre(rect, rng: np.random.Generator, aug: bool, max_jitter: float = 80.0) -> list[float]:
    """Input centre near the lesion: box centre plus uniform jitter of +-j px per axis, j = clip(max((224 - side) / 2
    - 16, 0.4 (side - 224)), 0, 80), so that small lesions stay inside the input and large ones are sampled in parts."""
    x0, y0, x1, y1 = rect[:4]
    out = []
    for lo, hi in ((x0, x1), (y0, y1)):
        side = hi - lo
        j = float(np.clip(max((T - side) / 2 - 16, 0.4 * (side - T)), 0, max_jitter)) if aug else 0.0
        out.append((lo + hi) / 2 + rng.uniform(-j, j))
    return out


class BatchStream(torch.utils.data.Dataset):
    """Item i is training batch i, generated from rng = default_rng([seed, key, i, 7]) so that every batch is
    reproducible independently of the number of loader workers. Order inside a batch: lesion inputs, negative
    inputs, grafts, shams (kinds 0, 1, 2, 3)."""

    def __init__(self, bank: LesionBank, variant: str, eligible: dict, steps: int, seed: int, key: int, cfg: dict):
        self.bank, self.variant, self.elig, self.steps, self.seed, self.key = bank, variant, eligible, steps, seed, key
        lc = cfg["local"]
        self.lc = lc
        self.layout = lc["layout_local"] if variant == "local" else lc["layout_graft"]

    def __len__(self):
        return self.steps

    def __getitem__(self, i):
        cv2.setNumThreads(1)
        lc, B = self.lc, self.bank
        rng = np.random.default_rng([self.seed, self.key, i, 7])
        npos, nneg, npair = self.layout
        imgs, toks, tiles, kinds, items = [], [], [], [], []
        for _ in range(npos):
            k = int(rng.choice(self.elig["pos"]))
            ctx = B.crop("pos", k)
            rects = B.rects["pos"][k]
            a = draw_aug(rng, True, lc)
            cx, cy = lesion_centre(target_rect(rects, *ctx.shape), rng, True, lc["lesion_jitter_max"])
            v = make_view(ctx, label_map(*ctx.shape, rects), cx, cy, a, lc)
            imgs.append(v[0]), toks.append(v[1]), tiles.append(v[2]), kinds.append(0), items.append(k)
        for _ in range(nneg):
            k = int(rng.choice(self.elig["neg"]))
            ctx = B.crop("neg", k)
            a = draw_aug(rng, True, lc)
            h, w = ctx.shape
            j = lc["negative_jitter"]
            v = make_view(ctx, np.zeros_like(ctx), w / 2 + rng.uniform(-j, j), h / 2 + rng.uniform(-j, j), a, lc)
            imgs.append(v[0]), toks.append(v[1]), tiles.append(v[2]), kinds.append(1), items.append(k)
        pg, ps = [], []
        for _ in range(npair):
            kind = self.variant
            k = int(rng.choice(self.elig[kind]))
            g, s = B.crop(kind, k, 0), B.crop(kind, k, 1)
            rects = B.rects[kind][k]
            a = draw_aug(rng, True, lc)
            cx, cy = lesion_centre(rects[0], rng, True, lc["lesion_jitter_max"])
            pg.append((make_view(g, label_map(*g.shape, rects), cx, cy, a, lc), k))
            ps.append((make_view(s, np.zeros_like(s), cx, cy, a, lc), k))  # same transform; the sham is all background
        for lst, kd in ((pg, 2), (ps, 3)):
            for v, k in lst:
                imgs.append(v[0]), toks.append(v[1]), tiles.append(v[2]), kinds.append(kd), items.append(k)
        return (torch.from_numpy(np.stack(imgs)), torch.from_numpy(np.stack(toks)), torch.from_numpy(np.array(tiles)),
                torch.tensor(kinds), torch.tensor(items))


def eligible_items(bank: LesionBank, studies: set) -> dict:
    """Bank items usable for training on `studies`: crops of these studies; graft items need donor and recipient
    in the set."""
    e = {k: np.flatnonzero(bank.idx[k].study_id.isin(studies).to_numpy()) for k in ["neg", "pos"]}
    for k in ["graft_own", "graft_other"]:
        d = bank.idx[k]
        e[k] = np.flatnonzero(d.study_id.isin(studies).to_numpy() & d.recipient_study.isin(studies).to_numpy())
    return e


def studies_used(bank: LesionBank, e: dict, variant: str) -> set:
    used = set(bank.idx["neg"].study_id.iloc[e["neg"]]) | set(bank.idx["pos"].study_id.iloc[e["pos"]])
    if variant != "local":
        used |= set(bank.idx[variant].study_id.iloc[e[variant]]) | set(bank.idx[variant].recipient_study.iloc[e[variant]])
    return used


# ---------------------------------------------------------------- scoring (no boxes are used)
class Scorer:
    """Breast scores from all cached tiles with foreground >= min_foreground."""

    def __init__(self, tiles_npz, png_dir, cfg: dict, device: str = "cuda"):
        z = np.load(tiles_npz)
        self.ids = z["ids"].astype(str)
        self.idx = {k: i for i, k in enumerate(self.ids)}
        self.xyxy, self.offs, self.fg = z["xyxy"].astype(int), z["offsets"], z["fg"].astype(np.float32)
        self.png_dir = Path(png_dir)
        self.min_fg = cfg["tiles"]["min_foreground"]
        self.top_tiles, self.top_tokens = cfg["local"]["top_tiles"], cfg["local"]["top_tokens"]
        self.device = device

    def image_tiles(self, job) -> np.ndarray:
        sid, img = job
        i = self.idx[img]
        a, b = self.offs[i], self.offs[i + 1]
        co = self.xyxy[a:b][self.fg[a:b] >= self.min_fg]
        gray = load_png(self.png_dir, sid, img)
        out = np.zeros((len(co), T, T), np.uint8)
        for j, (x0, y0, x1, y1) in enumerate(co):  # tiles at the image border are zero padded on the bottom/right
            out[j, : y1 - y0, : x1 - x0] = gray[y0:y1, x0:x1]
        return out

    @torch.inference_mode()
    def tile_scores(self, model, x_uint8: np.ndarray, bs: int = 256) -> np.ndarray:
        out = []
        for s in range(0, len(x_uint8), bs):
            x = torch.as_tensor(x_uint8[s : s + bs]).to(self.device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(tile_logit(model(x), self.top_tokens).float().cpu())
        return torch.cat(out).numpy() if out else np.zeros(0, np.float32)

    def view_score(self, tl: np.ndarray) -> float:
        return float(np.sort(tl)[-self.top_tiles :].mean()) if len(tl) else 0.0

    def score_breasts(self, model, c: pd.DataFrame, rows) -> tuple[np.ndarray, np.ndarray]:
        """Breast logits [n] and view scores [n, 2] (CC, MLO) of cohort rows."""
        model.eval()
        jobs = []
        for b in rows:
            jobs += [(c.study_id[b], c.cc_image_id[b]), (c.study_id[b], c.mlo_image_id[b])]
        vs = []
        with concurrent.futures.ThreadPoolExecutor(8) as ex:
            for tl in ex.map(self.image_tiles, jobs):
                vs.append(self.view_score(self.tile_scores(model, tl)))
        vs = np.array(vs).reshape(-1, 2)
        return vs.mean(1), vs


@torch.inference_mode()
def sham_audit(model, bank: LesionBank, held: set, scorer: Scorer, cfg: dict):
    """Tile logits of the centred graft, sham and untouched-recipient inputs of graft_own items whose donor and
    recipient are both in the held-out studies (no augmentation)."""
    model.eval()
    lc = cfg["local"]
    d = bank.idx["graft_own"]
    sel = np.flatnonzero(d.study_id.isin(held).to_numpy() & d.recipient_study.isin(held).to_numpy())
    rng = np.random.default_rng(0)
    a0 = draw_aug(rng, False, lc)
    out = {"g": [], "s": [], "u": []}
    for st in range(0, len(sel), 64):
        V = {"g": [], "s": [], "u": []}
        for k in sel[st : st + 64]:
            rects = bank.rects["graft_own"][k]
            g = bank.crop("graft_own", k, 0)
            cx, cy = lesion_centre(rects[0], rng, False)
            for key, w in (("g", 0), ("s", 1), ("u", 2)):
                V[key].append(make_view(bank.crop("graft_own", k, w), np.zeros_like(g), cx, cy, a0, lc)[0])
        for key in V:
            out[key].append(scorer.tile_scores(model, np.stack(V[key])))
    return sel, {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}


# ---------------------------------------------------------------- training
def train_local(variant: str, bank: LesionBank, c: pd.DataFrame, train_studies: set, val_rows: np.ndarray, scorer: Scorer,
                init_seed: int, stream_seed: int, stream_key: int, cfg: dict, hub_dir, device: str = "cuda",
                max_steps: int | None = None, log=print):
    """Train one model. torch.manual_seed(init_seed) before the head is created; batches from
    BatchStream(stream_seed, stream_key). AdamW (betas 0.9, 0.999), warm-up then cosine schedule, bf16 autocast,
    gradient clipping. The checkpoint of epochs 4, 6 and 8 with the highest AUROC on val_rows is returned.
    With max_steps, training stops after that many steps and the per-step (token, tile, ranking) losses are returned
    instead."""
    lc = cfg["local"]
    e = eligible_items(bank, train_studies)
    assert studies_used(bank, e, variant) <= train_studies
    torch.manual_seed(init_seed)
    model = LocalNet(cfg, hub_dir).to(device)
    opt = torch.optim.AdamW(param_groups(model, cfg), betas=(0.9, 0.999))
    spe = lc["steps_per_epoch"]
    total = spe * lc["epochs"]
    warm = max(1, int(lc["warmup_fraction"] * total))
    ds = BatchStream(bank, variant, e, total, stream_seed, stream_key, cfg)
    dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=lc["workers"], prefetch_factor=4, pin_memory=True)
    y = c.y.to_numpy()
    best, best_state, best_ep, val_auc, losses = -1.0, None, -1, {}, []
    model.train()
    for step, (x, tok, tile, kind, _) in enumerate(dl):
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_factor(step, total, warm)
        x, tok, tile, kind = x.to(device, non_blocking=True), tok.to(device).long(), tile.to(device).float(), kind.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lt = model(x)
        lt = lt.float()
        m = tok >= 0
        l_tok = F.binary_cross_entropy_with_logits(lt[m], tok[m].float())
        st = tile_logit(lt, lc["top_tokens"])
        l_tile = F.binary_cross_entropy_with_logits(st, tile)
        loss = l_tok + l_tile
        l_rank = torch.zeros((), device=device)
        if (kind == 2).any():  # ranking term: graft above its sham
            l_rank = F.softplus(-(st[kind == 2] - st[kind == 3])).mean()
            loss = loss + l_rank
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), lc["grad_clip"])
        opt.step()
        if max_steps is not None:
            losses.append((float(l_tok), float(l_tile), float(l_rank)))
            if step + 1 >= max_steps:
                return losses
            continue
        if (step + 1) % 200 == 0:
            log(f"  step {step + 1}/{total} loss {float(loss):.4f}")
        ep = (step + 1) / spe
        if ep == int(ep) and int(ep) in lc["checkpoint_epochs"]:
            s_va, _ = scorer.score_breasts(model, c, val_rows)
            val_auc[int(ep)] = auroc(y[val_rows], s_va)
            log(f"  epoch {int(ep)} validation AUROC {val_auc[int(ep)]:.4f}")
            if val_auc[int(ep)] > best:
                best, best_ep = val_auc[int(ep)], int(ep)
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            model.train()
    model.load_state_dict(best_state)
    return model, dict(best_epoch=best_ep, validation_auroc=val_auc, items={k: int(len(v)) for k, v in e.items()})
