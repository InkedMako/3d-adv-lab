#!/usr/bin/env python3
"""Run a *real* (autograd) adversarial attack experiment on one KITTI sample.

This is the executable counterpart of ``mvxnet_grad_attack.py``: it loads one
KITTI frame, attacks the actual MVXNet detector through ``torch.autograd``
(image) and SPSA (points), then runs the input-side defences and reports the
measured detector confidence for every stage.

Why a separate script
--------------------
``backend/app.py`` calls its random-noise helpers "FGSM"/"PGD", so numbers
produced there cannot be traced back to a gradient. Everything written here is
measured, and every stage records the quantities that prove it:

* ``image_grad_norm`` — non-zero means a real backward pass reached the pixels;
* ``spsa_history``    — monotone-ish decrease of the *observed* head score;
* ``detector_confidence`` — top-1 score from ``model.test_step`` (post-NMS),
  which is the number the reports quote.

Usage
-----
    python scripts/attack/run_grad_attack_experiment.py \
        --sample 000013 --out outputs/grad_attack_000013

Run it with the project's CUDA venv, e.g. inside WSL:
    /mnt/d/ed-adv/venv/bin/python scripts/attack/run_grad_attack_experiment.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.attack.mvxnet_grad_attack import MVXNetScorer  # noqa: E402

DEFAULT_CONFIG = "configs/multimodal/mvxnet_kitti_3class.py"
DEFAULT_CHECKPOINTS = (
    "checkpoints/mvxnet_correct.pth",
    "checkpoints/mvxnet_fixed.pth",
    "checkpoints/mvxnet_fpn_dv_second_secfpn_8xb2-80e_kitti-3d-3class-8963258a.pth",
)
CLASS_NAMES = ("Pedestrian", "Cyclist", "Car")


# --------------------------------------------------------------------------- #
# KITTI io
# --------------------------------------------------------------------------- #
def load_points(path: str | Path) -> np.ndarray:
    pts = np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)
    return pts[:, :4].copy()


def load_image(path: str | Path) -> np.ndarray:
    from PIL import Image

    return np.array(Image.open(str(path)).convert("RGB"), dtype=np.uint8)


def load_lidar2img(calib_path: str | Path, image_hw: tuple[int, int]) -> np.ndarray:
    """Build the 4x4 velodyne->image projection, then scale it to the loaded image.

    KITTI calib assumes the canonical 375x1242 image; if the file on disk has a
    different size the projection has to be scaled or PointFusion will sample the
    wrong pixels.
    """
    vals: dict[str, np.ndarray] = {}
    with open(str(calib_path), "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            key, value = line.split(":", 1)
            vals[key] = np.array([float(x) for x in value.split()], dtype=np.float64)

    p2 = vals["P2"].reshape(3, 4)
    r0 = np.eye(4)
    r0[:3, :3] = vals["R0_rect"].reshape(3, 3)
    tr = np.eye(4)
    tr[:3, :] = vals["Tr_velo_to_cam"].reshape(3, 4)
    lidar2img = p2 @ r0 @ tr

    h, w = image_hw
    sx, sy = w / 1242.0, h / 375.0
    if abs(sx - 1.0) > 1e-6 or abs(sy - 1.0) > 1e-6:
        scale = np.eye(4)
        scale[0, 0], scale[1, 1] = sx, sy
        lidar2img = scale @ lidar2img
    return lidar2img.astype(np.float32)


def load_gt(path: str | Path) -> list[str]:
    classes = []
    with open(str(path), "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if parts:
                classes.append(parts[0])
    return classes


# --------------------------------------------------------------------------- #
# defences (input-side, identical math to backend/app.py)
# --------------------------------------------------------------------------- #
def sor_indices(points: np.ndarray, k: int = 20, std_ratio: float = 2.0) -> np.ndarray:
    """Keep-mask of Statistical Outlier Removal; returns bool mask."""
    from scipy.spatial import cKDTree

    xyz = points[:, :3]
    tree = cKDTree(xyz)
    kk = min(k + 1, len(xyz))
    dists, _ = tree.query(xyz, k=kk)
    mean_d = dists[:, 1:].mean(axis=1)
    thr = mean_d.mean() + std_ratio * mean_d.std()
    return mean_d <= thr


def radius_indices(points: np.ndarray, radius: float = 0.5, min_neighbors: int = 5) -> np.ndarray:
    from scipy.spatial import cKDTree

    xyz = points[:, :3]
    tree = cKDTree(xyz)
    counts = np.array([len(n) - 1 for n in tree.query_ball_point(xyz, radius)])
    return counts >= min_neighbors


def gaussian_blur(image: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    import cv2

    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)


# --------------------------------------------------------------------------- #
# measurement
# --------------------------------------------------------------------------- #
def detector_top1(scorer: MVXNetScorer, points: np.ndarray, image: np.ndarray, lidar2img: np.ndarray) -> tuple[str, float]:
    """Post-NMS top-1 via the real ``test_step`` — the number reports quote."""
    raw = scorer.prepare(points, image, lidar2img, preprocess=False)
    with torch.no_grad():
        results = scorer.model.test_step(raw)
    inst = getattr(results[0], "pred_instances_3d", None)
    if inst is None or len(inst.get("scores_3d")) == 0:
        return "Unknown", 0.0
    scores = inst["scores_3d"].detach().cpu().numpy()
    labels = inst["labels_3d"].detach().cpu().numpy()
    i = int(np.argmax(scores))
    label = int(labels[i])
    name = CLASS_NAMES[label] if label < len(CLASS_NAMES) else f"Unknown_{label}"
    return name, float(scores[i])


def head_score(scorer: MVXNetScorer, points: np.ndarray, image: np.ndarray, lidar2img: np.ndarray) -> float:
    batch = scorer.prepare(points, image, lidar2img)
    return scorer.top1(batch)


# --------------------------------------------------------------------------- #
# experiment
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", default="000013", help="KITTI sample id")
    ap.add_argument("--data-root", default="data/kitti/training")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--checkpoint", action="append", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="outputs/grad_attack_000013")
    ap.add_argument("--img-eps", type=float, default=8.0, help="Linf budget in 0-255 pixel units")
    ap.add_argument("--img-steps", type=int, default=10)
    ap.add_argument("--img-alpha", type=float, default=2.0)
    ap.add_argument("--pc-eps", type=float, default=0.2, help="point offset budget in metres")
    ap.add_argument("--pc-ratio", type=float, default=0.2, help="fraction of points perturbed")
    ap.add_argument("--pc-iters", type=int, default=8)
    ap.add_argument("--stages", default="clean,image_fgsm,image_pgd,point_spsa,joint",
                    help="comma separated subset of stages to run")
    args = ap.parse_args()

    root = Path(args.data_root)
    sample = args.sample.zfill(6)
    pc_path = root / "velodyne" / f"{sample}.bin"
    img_path = root / "image_2" / f"{sample}.png"
    calib_path = root / "calib" / f"{sample}.txt"
    label_path = root / "label_2" / f"{sample}.txt"
    for p in (pc_path, img_path, calib_path):
        if not p.exists():
            print(f"ERROR missing {p}", file=sys.stderr)
            return 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    ckpts = args.checkpoint or [str(PROJECT_ROOT / c) for c in DEFAULT_CHECKPOINTS]

    points = load_points(pc_path)
    image = load_image(img_path)
    lidar2img = load_lidar2img(calib_path, image.shape[:2])
    gt = load_gt(label_path) if label_path.exists() else []

    print(f"sample      : {sample}")
    print(f"points      : {points.shape}  image: {image.shape}")
    print(f"gt classes  : {gt}")
    print(f"device      : {args.device}")

    t0 = time.time()
    scorer = MVXNetScorer(str(PROJECT_ROOT / args.config), ckpts, device=args.device)
    load_s = time.time() - t0
    print(f"model       : {scorer.checkpoint} loaded in {load_s:.1f}s on {scorer.device}")

    record: dict = {
        "sample_id": sample,
        "model": "MVXNet (multimodal) - real MMDetection3D",
        "checkpoint": str(scorer.checkpoint),
        "device": str(scorer.device),
        "config": args.config,
        "gt_classes": gt,
        "point_count": int(len(points)),
        "image_shape": list(image.shape),
        "attack": {
            "image": {"method": "FGSM+PGD(autograd)", "eps_pixel": args.img_eps,
                      "steps": args.img_steps, "alpha_pixel": args.img_alpha},
            "pointcloud": {"method": "SPSA(query)", "eps_meter": args.pc_eps,
                           "perturb_ratio": args.pc_ratio, "iterations": args.pc_iters},
        },
        "stages": {},
        "timing": {"model_init": round(load_s, 2)},
        "provenance": {
            "attack_module": "scripts/attack/mvxnet_grad_attack.py",
            "gradient_source": "torch.autograd on the image branch",
            "point_branch": "SPSA, forward passes only (voxelisation breaks the graph)",
        },
    }

    def measure(tag: str, pts: np.ndarray, img: np.ndarray, extra: dict | None = None) -> dict:
        ts = time.time()
        pred, conf = detector_top1(scorer, pts, img, lidar2img)
        hs = head_score(scorer, pts, img, lidar2img)
        entry = {
            "prediction": pred,
            "detector_confidence": round(conf, 6),
            "head_score": round(hs, 6),
            "point_count": int(len(pts)),
            "seconds": round(time.time() - ts, 2),
        }
        if extra:
            entry.update(extra)
        record["stages"][tag] = entry
        print(f"[{tag:12s}] pred={pred:10s} conf={conf:.4f} head={hs:.4f} pts={len(pts)}")
        return entry

    # ---- clean ---------------------------------------------------------- #
    measure("clean", points, image)

    adv_img = image
    adv_pts = points
    img_attacked = False
    pts_attacked = False

    # ---- image attacks --------------------------------------------------- #
    batch = scorer.prepare(points, image, lidar2img)
    if "image_fgsm" in stages:
        ts = time.time()
        adv_img_fgsm, gnorm = scorer.attack_image_fgsm(batch, eps_pixel=args.img_eps)
        fgsm_np = _to_uint8_image(scorer, adv_img_fgsm)
        measure("image_fgsm", points, fgsm_np,
                {"image_grad_norm": round(float(gnorm), 6), "gradient_is_real": bool(gnorm > 0),
                 "attack_seconds": round(time.time() - ts, 2)})
        _save_image(out_dir / "attacked_image_fgsm.png", fgsm_np)
        adv_img = fgsm_np
        img_attacked = True

    if "image_pgd" in stages:
        ts = time.time()
        adv_img_pgd, gnorm = scorer.attack_image_pgd(
            batch, eps_pixel=args.img_eps, alpha_pixel=args.img_alpha, steps=args.img_steps)
        pgd_np = _to_uint8_image(scorer, adv_img_pgd)
        measure("image_pgd", points, pgd_np,
                {"image_grad_norm": round(float(gnorm), 6), "gradient_is_real": bool(gnorm > 0),
                 "attack_seconds": round(time.time() - ts, 2)})
        _save_image(out_dir / "attacked_image_pgd.png", pgd_np)
        adv_img = pgd_np
        img_attacked = True

    # ---- point attack ---------------------------------------------------- #
    if "point_spsa" in stages:
        ts = time.time()
        factory = lambda p: scorer.prepare(p, image, lidar2img)  # noqa: E731
        adv_pts_spsa, info = scorer.attack_points_spsa(
            factory, points, eps_meter=args.pc_eps, perturb_ratio=args.pc_ratio,
            iterations=args.pc_iters)
        delta = np.abs(adv_pts_spsa[:, :3] - points[:, :3])
        moved = int((delta.sum(axis=1) > 0).sum())
        measure("point_spsa", adv_pts_spsa,
                {"spsa_history": [round(v, 6) for v in info["history"]],
                 "points_moved": moved,
                 "mean_offset_m": round(float(delta.sum(axis=1).mean()), 6),
                 "max_offset_m": round(float(delta.max()), 6),
                 "attack_seconds": round(time.time() - ts, 2)})
        adv_pts = adv_pts_spsa
        pts_attacked = True

    # ---- joint ----------------------------------------------------------- #
    if "joint" in stages and img_attacked and pts_attacked:
        measure("joint", adv_pts, adv_img)

    adv_img_final, adv_pts_final = adv_img, adv_pts

    # ---- defences -------------------------------------------------------- #
    if img_attacked or pts_attacked:
        ts = time.time()
        def_img = gaussian_blur(adv_img_final, 5, 1.0) if img_attacked else adv_img_final
        keep = np.ones(len(adv_pts_final), dtype=bool)
        if pts_attacked:
            keep = sor_indices(adv_pts_final, 20, 2.0) & radius_indices(adv_pts_final, 0.5, 5)
        def_pts = adv_pts_final[keep]
        removed = int((~keep).sum())
        measure("defended", def_pts, def_img,
                {"points_removed": removed,
                 "removed_ratio": round(removed / max(len(adv_pts_final), 1), 6),
                 "defense_seconds": round(time.time() - ts, 2)})

    # ---- metrics --------------------------------------------------------- #
    s = record["stages"]
    clean_conf = s.get("clean", {}).get("detector_confidence", 0.0)
    worst_tag = None
    worst_conf = clean_conf
    for tag in ("joint", "point_spsa", "image_pgd", "image_fgsm"):
        if tag in s and s[tag]["detector_confidence"] < worst_conf:
            worst_conf, worst_tag = s[tag]["detector_confidence"], tag
    def_conf = s.get("defended", {}).get("detector_confidence", worst_conf)

    record["metrics"] = {
        "strongest_attack": worst_tag,
        "clean_confidence": round(clean_conf, 6),
        "attacked_confidence": round(worst_conf, 6),
        "confidence_drop": round(clean_conf - worst_conf, 6),
        "confidence_drop_ratio": round((clean_conf - worst_conf) / clean_conf * 100, 4) if clean_conf else None,
        "defended_confidence": round(def_conf, 6),
        "defense_recovery_of_original": round(def_conf / clean_conf * 100, 4) if clean_conf else None,
        "clean_prediction": s.get("clean", {}).get("prediction"),
        "attacked_prediction": s.get(worst_tag, {}).get("prediction") if worst_tag else None,
        "class_flipped": s.get(worst_tag, {}).get("prediction") != s.get("clean", {}).get("prediction") if worst_tag else None,
    }
    record["timing"]["total"] = round(time.time() - t0, 2)

    # ---- artifacts ------------------------------------------------------- #
    np.save(out_dir / "points_clean.npy", points.astype(np.float32))
    if pts_attacked:
        np.save(out_dir / "points_adversarial.npy", adv_pts_final.astype(np.float32))
    _save_image(out_dir / "original_image.png", image)
    if img_attacked:
        _save_image(out_dir / "attacked_image.png", adv_img_final)
    if "defended" in s:
        _save_image(out_dir / "defended_image.png", gaussian_blur(adv_img_final, 5, 1.0) if img_attacked else adv_img_final)
        np.save(out_dir / "points_defended.npy", def_pts.astype(np.float32))

    (out_dir / "result.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out_dir / 'result.json'}")
    print(json.dumps(record["metrics"], indent=2, ensure_ascii=False))
    return 0


def _to_uint8_image(scorer: MVXNetScorer, tensor: torch.Tensor) -> np.ndarray:
    """Undo mean/std so the attacked tensor can be written as a PNG."""
    x = tensor.detach().clone()
    if scorer._std is not None:
        x = x * scorer._std
    if scorer._mean is not None:
        x = x + scorer._mean
    x = x.clamp(0, 255)[0].permute(1, 2, 0).cpu().numpy()
    return x.astype(np.uint8)


def _save_image(path: Path, image: np.ndarray) -> None:
    from PIL import Image

    Image.fromarray(image).save(str(path))


if __name__ == "__main__":
    raise SystemExit(main())
