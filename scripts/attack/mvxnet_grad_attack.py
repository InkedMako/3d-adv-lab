"""True-gradient (and query-based) adversarial attacks against MVXNet.

Why this module exists
---------------------
The earlier platform attacks ("FGSM" / "PGD" inside ``backend/app.py``) built the
perturbation from ``numpy.random``: no forward/backward pass through the detector
was ever involved, so the reported "confidence drop" was a formula, not a
measurement.

This module attacks the *real* detector through ``torch.autograd``:

* image branch  -> gradients flow from the detection head back to the pixels
                   (ResNet -> FPN -> PointFusion -> SECOND -> Anchor3DHead),
                   so FGSM / PGD here are genuine gradient attacks;
* point branch  -> mmdet3d voxelises points with a scatter op, which breaks the
                   autograd graph, so gradient attacks on raw coordinates are not
                   meaningful. The point branch therefore uses SPSA, a query-based
                   (gradient-free) estimator that only needs forward passes.

Both branches are evaluated with the same score function: the maximum sigmoid
classification score produced by ``Anchor3DHead``.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch

POINT_CLOUD_RANGE = np.array([0.0, -40.0, -3.0, 70.4, 40.0, 1.0], dtype=np.float32)
CLASS_NAMES = ("Pedestrian", "Cyclist", "Car")


# --------------------------------------------------------------------------- #
# model loading
# --------------------------------------------------------------------------- #
def load_detector(
    config: str | Path,
    checkpoints: Sequence[str | Path] = (),
    device: str = "cuda:0",
):
    """Build the MVXNet detector, trying each checkpoint until one loads."""
    from mmdet3d.apis import init_model

    tried: List[str] = []
    for ckpt in checkpoints:
        ckpt = str(ckpt)
        if not Path(ckpt).exists():
            tried.append(f"{ckpt}: missing")
            continue
        try:
            model = init_model(str(config), ckpt, device=device)
            model.eval()
            return model, ckpt
        except Exception as exc:  # noqa: BLE001 - report and try the next one
            tried.append(f"{ckpt}: {type(exc).__name__}: {exc}")

    if not checkpoints:
        model = init_model(str(config), None, device=device)
        model.eval()
        return model, None

    raise RuntimeError("no checkpoint could be loaded:\n" + "\n".join(tried))


# --------------------------------------------------------------------------- #
# scorer
# --------------------------------------------------------------------------- #
@dataclass
class ScoreResult:
    top1: float
    mean_topk: float
    grad_norm: float = 0.0


class MVXNetScorer:
    """Differentiable wrapper that turns the detector into a scalar score.

    ``inputs`` handed to :meth:`scores` must already be the output of
    ``model.data_preprocessor`` (so voxelisation happens once), plus an ``imgs``
    tensor that keeps its autograd graph.
    """

    def __init__(
        self,
        config: str | Path,
        checkpoints: Sequence[str | Path] = (),
        device: str = "cuda:0",
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model, self.checkpoint = load_detector(config, checkpoints, str(self.device))
        for param in self.model.parameters():
            param.requires_grad_(False)

        pre = self.model.data_preprocessor
        mean = getattr(pre, "mean", None)
        std = getattr(pre, "std", None)
        self._mean = None if mean is None else mean.detach().clone().view(1, 3, 1, 1)
        self._std = None if std is None else std.detach().clone().view(1, 3, 1, 1)
        self.num_classes = len(CLASS_NAMES)

    # -- tensor plumbing ---------------------------------------------------- #
    @property
    def pixel_bounds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Valid range of the *normalised* image tensor (maps back to [0, 255])."""
        if self._mean is None:
            lo = torch.zeros(1, 3, 1, 1, device=self.device)
            hi = torch.full((1, 3, 1, 1), 255.0, device=self.device)
            return lo, hi
        std = self._std if self._std is not None else torch.ones_like(self._mean)
        lo = (0.0 - self._mean) / std
        hi = (255.0 - self._mean) / std
        return lo, hi

    def prepare(
        self,
        points: np.ndarray,
        image_hwc: np.ndarray,
        lidar2img: np.ndarray,
        box_mode_3d: int = 1,
    ) -> dict:
        """Pack one sample and run ``data_preprocessor`` (voxelisation included)."""
        from mmdet3d.structures import Det3DDataSample, LiDARInstance3DBoxes

        image_hwc = np.ascontiguousarray(image_hwc)
        img = torch.as_tensor(image_hwc, dtype=torch.float32).permute(2, 0, 1).contiguous()
        pts = torch.as_tensor(np.asarray(points, dtype=np.float32))

        h, w = image_hwc.shape[:2]
        meta = dict(
            img_path="grad_attack",
            ori_shape=(h, w),
            img_shape=(h, w),
            pad_shape=(h, w),
            scale_factor=np.array([1.0, 1.0], dtype=np.float32),
            flip=False,
            box_mode_3d=box_mode_3d,
            box_type_3d=LiDARInstance3DBoxes,
            lidar2img=np.asarray(lidar2img, dtype=np.float32),
            num_pts_feats=4,
        )
        sample = Det3DDataSample()
        sample.set_metainfo(meta)
        packed = dict(inputs=dict(points=[pts], img=[img]), data_samples=[sample])
        return self.model.data_preprocessor(packed, training=False)

    # -- forward ----------------------------------------------------------- #
    def scores(self, batch: dict, keep_graph: bool = True) -> torch.Tensor:
        """Return the max sigmoid score per sample, shape ``(B,)``."""
        inputs = batch["inputs"]
        metas = [ds.metainfo for ds in batch["data_samples"]]
        with torch.set_grad_enabled(keep_graph):
            _, pts_feats = self.model.extract_feat(inputs, metas)
            head_out = self.model.pts_bbox_head(pts_feats)
        cls_scores = head_out[0] if isinstance(head_out, (tuple, list)) else head_out["cls_scores"]
        if isinstance(cls_scores, torch.Tensor):
            cls_scores = [cls_scores]

        conf = [torch.sigmoid(s.float()) for s in cls_scores]
        flat = torch.cat([c.reshape(c.shape[0], -1) for c in conf], dim=1)
        return flat.amax(dim=1)

    def top1(self, batch: dict) -> float:
        with torch.no_grad():
            return float(self.scores(batch, keep_graph=False)[0])

    # -- attacks ----------------------------------------------------------- #
    def attack_image_fgsm(
        self,
        batch: dict,
        eps_pixel: float = 8.0,
        targeted_down: bool = True,
    ) -> Tuple[torch.Tensor, float]:
        """Single-step L∞ gradient attack on the image branch."""
        clean = batch["inputs"]["imgs"].detach().clone()
        adv = clean.clone().requires_grad_(True)

        step = dict(inputs={**batch["inputs"], "imgs": adv}, data_samples=batch["data_samples"])
        score = self.scores(step)
        grad = torch.autograd.grad(score.sum(), adv)[0]

        grad_norm = float(grad.norm())
        sign = grad.sign()
        if targeted_down:
            adv = clean - (eps_pixel / max(self._std_scale(), 1e-8)) * sign
        else:
            adv = clean + (eps_pixel / max(self._std_scale(), 1e-8)) * sign
        adv = self._project(adv.detach(), clean, eps_pixel)
        return adv, grad_norm

    def attack_image_pgd(
        self,
        batch: dict,
        eps_pixel: float = 8.0,
        alpha_pixel: float = 2.0,
        steps: int = 10,
        random_start: bool = True,
    ) -> Tuple[torch.Tensor, float]:
        """Projected gradient descent (L∞) on the image branch, minimising the score."""
        clean = batch["inputs"]["imgs"].detach().clone()
        if random_start:
            noise = torch.empty_like(clean).uniform_(-1.0, 1.0)
            adv = self._project(clean + noise * (eps_pixel / max(self._std_scale(), 1e-8)), clean, eps_pixel)
        else:
            adv = clean.clone()

        grad_norm = 0.0
        for _ in range(steps):
            adv = adv.detach().clone().requires_grad_(True)
            step = dict(inputs={**batch["inputs"], "imgs": adv}, data_samples=batch["data_samples"])
            score = self.scores(step)
            grad = torch.autograd.grad(score.sum(), adv)[0]
            grad_norm = float(grad.norm())
            adv = adv.detach() - (alpha_pixel / max(self._std_scale(), 1e-8)) * grad.sign()
            adv = self._project(adv, clean, eps_pixel)
        return adv.detach(), grad_norm

    def _std_scale(self) -> float:
        return 1.0 if self._std is None else float(self._std.mean())

    def _project(self, adv: torch.Tensor, clean: torch.Tensor, eps_pixel: float) -> torch.Tensor:
        lo, hi = self.pixel_bounds
        scale = self._std_scale()
        eps = eps_pixel / max(scale, 1e-8)
        adv = torch.max(torch.min(adv, clean + eps), clean - eps)
        return torch.max(torch.min(adv, hi), lo)

    # -- query-based point attack ------------------------------------------ #
    def attack_points_spsa(
        self,
        factory: Callable[[np.ndarray], dict],
        points: np.ndarray,
        eps_meter: float = 0.2,
        perturb_ratio: float = 0.2,
        iterations: int = 8,
        delta: float = 0.05,
        seed: int = 42,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """SPSA-style black-box attack (forward passes only, no autograd).

        ``factory(points)`` must rebuild a preprocessed batch for new coordinates.
        """
        rng = np.random.default_rng(seed)
        n = len(points)
        k = max(1, int(n * perturb_ratio))
        idx = rng.choice(n, k, replace=False)

        adv = points.copy()
        base = self.top1(factory(points))
        best, best_score = adv.copy(), base
        history = [base]

        for _ in range(iterations):
            u = rng.choice([-1.0, 1.0], size=(k, 3))
            plus, minus = adv.copy(), adv.copy()
            plus[idx, :3] += delta * u
            minus[idx, :3] -= delta * u
            s_plus = self.top1(factory(plus))
            s_minus = self.top1(factory(minus))
            # SPSA gradient estimate, then take a signed step that lowers the score
            g_hat = (s_plus - s_minus) / (2.0 * delta) * u
            adv[idx, :3] -= eps_meter * np.sign(g_hat)
            adv[:, :3] = np.clip(adv[:, :3], POINT_CLOUD_RANGE[None, :3], POINT_CLOUD_RANGE[None, 3:])
            score = self.top1(factory(adv))
            history.append(score)
            if score < best_score:
                best, best_score = adv.copy(), score

        return best, {"clean": base, "best": best_score, "history": history}


# --------------------------------------------------------------------------- #
# synthetic self-test (no KITTI needed)
# --------------------------------------------------------------------------- #
def synthetic_sample(n_points: int = 12000, seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """KITTI-like synthetic sample so the camera branch is actually exercised."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(5.0, 50.0, n_points)
    y = rng.uniform(-10.0, 10.0, n_points)
    z = rng.uniform(-1.8, 0.5, n_points)
    pts = np.stack([x, y, z], axis=1).astype(np.float32)
    intensity = rng.uniform(0, 1, size=(n_points, 1)).astype(np.float32)
    points = np.concatenate([pts, intensity], axis=1)

    image = rng.integers(0, 256, size=(384, 1280, 3), dtype=np.uint8)
    # u = fx * (-y / x) + cx ; v = fy * (-z / x) + cy  (KITTI: x fwd, y left, z up)
    fx = fy = 700.0
    cx, cy = 640.0, 190.0
    lidar2img = np.array(
        [
            [cx, -fx, 0.0, 0.0],
            [cy, 0.0, -fy, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return points, image, lidar2img


def self_test(config: str, checkpoints: Sequence[str], device: str, eps: float = 8.0, steps: int = 10) -> dict:
    t0 = time.time()
    scorer = MVXNetScorer(config, checkpoints, device=device)
    points, image, lidar2img = synthetic_sample()
    batch = scorer.prepare(points, image, lidar2img)

    clean = scorer.top1(batch)
    adv_img, grad_norm = scorer.attack_image_fgsm(batch, eps_pixel=eps)
    fgsm = float(scorer.scores(dict(inputs={**batch["inputs"], "imgs": adv_img}, data_samples=batch["data_samples"]), keep_graph=False)[0])

    adv_pgd, grad_norm_pgd = scorer.attack_image_pgd(batch, eps_pixel=eps, alpha_pixel=max(eps / steps, 0.5), steps=steps)
    pgd = float(scorer.scores(dict(inputs={**batch["inputs"], "imgs": adv_pgd}, data_samples=batch["data_samples"]), keep_graph=False)[0])

    factory = lambda p: scorer.prepare(p, image, lidar2img)
    adv_pts, spsa = scorer.attack_points_spsa(factory, points, iterations=6)

    return {
        "config": str(config),
        "checkpoint": scorer.checkpoint,
        "device": str(scorer.device),
        "synthetic_points": len(points),
        "clean_top1": round(clean, 6),
        "fgsm_top1": round(fgsm, 6),
        "pgd_top1": round(pgd, 6),
        "spsa_top1": round(spsa["best"], 6),
        "fgsm_drop": round(clean - fgsm, 6),
        "pgd_drop": round(clean - pgd, 6),
        "spsa_drop": round(clean - spsa["best"], 6),
        "image_grad_norm": round(grad_norm, 6),
        "image_grad_norm_pgd": round(grad_norm_pgd, 6),
        "gradient_is_real": bool(grad_norm > 0),
        "seconds": round(time.time() - t0, 2),
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="MVXNet gradient/query attack self-test")
    parser.add_argument("--config", default="configs/multimodal/mvxnet_kitti_3class.py")
    parser.add_argument("--checkpoint", action="append", default=None,
                        help="checkpoint(s); defaults to the project's checkpoints/ folder")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--eps", type=float, default=8.0, help="L∞ budget in 0-255 pixel units")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--out", default=None, help="optional JSON output path")
    args = parser.parse_args()

    ckpts = args.checkpoint or [
        "checkpoints/mvxnet_fixed.pth",
        "checkpoints/mvxnet_correct.pth",
        "checkpoints/mvxnet.pth",
    ]
    result = self_test(args.config, ckpts, args.device, eps=args.eps, steps=args.steps)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    _cli()
