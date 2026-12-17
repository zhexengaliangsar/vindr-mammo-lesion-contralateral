"""DINOv2 encoders and the PCA of the frozen tile features."""
from pathlib import Path

import numpy as np
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_dinov2(name: str, commit: str, hub_dir: str | Path, device: str = "cuda") -> torch.nn.Module:
    """DINOv2 backbone from torch.hub at a fixed commit of facebookresearch/dinov2 (weights cached in hub_dir).
    A local copy of the repository at <hub_dir>/facebookresearch_dinov2_<commit> is used when present."""
    hub_dir = Path(hub_dir)
    torch.hub.set_dir(str(hub_dir))
    local = hub_dir / f"facebookresearch_dinov2_{commit}"
    if local.is_dir():
        model = torch.hub.load(str(local), name, source="local", trust_repo=True)
    else:
        model = torch.hub.load(f"facebookresearch/dinov2:{commit}", name, trust_repo=True, source="github")
    return model.to(device)


@torch.inference_mode()
def encode_tiles(encoder: torch.nn.Module, tiles: np.ndarray, device: str = "cuda") -> np.ndarray:
    """Tile feature = mean of the layer-normalised patch tokens (16 x 16 = 256 tokens for 224 px tiles).
    Input uint8 [n, 224, 224]; grey replicated to three channels, scaled to [0, 1] and normalised with the ImageNet
    mean and standard deviation; float16 autocast. Returns float32 [n, embed_dim]."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    x = torch.as_tensor(tiles).to(device).float().div_(255).unsqueeze(1).expand(-1, 3, -1, -1)
    x = (x - mean) / std
    with torch.autocast("cuda", dtype=torch.float16):
        return encoder.forward_features(x)["x_norm_patchtokens"].float().mean(1).cpu().numpy()


def fit_pca(features: np.ndarray, rows: np.ndarray, dims: int) -> tuple[np.ndarray, np.ndarray]:
    """PCA by SVD of the centred float64 rows. Returns (mean [D] float32, components [dims, D] float32)."""
    X = np.asarray(features[rows], dtype=np.float64)
    mean = X.mean(0)
    _, _, vt = np.linalg.svd(X - mean, full_matrices=False)
    return mean.astype(np.float32), vt[:dims].astype(np.float32)


def project(features: np.ndarray, mean: np.ndarray, comp: np.ndarray, chunk: int) -> np.ndarray:
    """(x - mean) @ comp.T in float32, computed in row chunks."""
    return np.concatenate([((features[s : s + chunk].astype(np.float32) - mean) @ comp.T) for s in range(0, len(features), chunk)]).astype(np.float32)
