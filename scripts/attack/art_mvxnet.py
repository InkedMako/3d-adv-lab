"""ART (Adversarial Robustness Toolbox) integration for MVXNet.

The platform's original "FGSM/PGD" perturbed pixels/points with ``numpy.random``
and never touched the detector.  This module attacks the real MMDetection3D
MVXNet detector with **ART's** gradient attack:

* the detector is wrapped as an ART ``PyTorchClassifier`` whose 3 logits are the
  per-class maximum ``Anchor3DHead`` sigmoid scores;
* the image branch is attacked with ART's ``ProjectedGradientDescent`` (L-inf),
  because gradients flow ResNet -> FPN -> PointFusion -> SECOND -> head;
* the point branch is kept on the platform's documented random perturbation
  (``experiment_core.fgsm_pointcloud``): mmdet3d voxelises points with a scatter
  op, so coordinate gradients are not meaningful, and ART has no point-cloud
  attack.  The joint setting therefore combines ART-image + random-points.

Coordinate system note: ``model.data_preprocessor`` already resizes the image to
384x1248 and subtracts the KITTI BGR mean, so ART works directly in that
normalised space.  ``clip_values`` are the per-channel pixel bounds expressed in
that space, which keeps the perturbation a 0..255-pixel box constraint.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import _mm_bootstrap  # noqa: F401  (must be imported before mmcv/mmdet3d)

MEAN_BGR = np.array([102.9801, 115.9465, 122.7717], dtype=np.float32)
CLASS_NAMES = ("Pedestrian", "Cyclist", "Car")


# --------------------------------------------------------------------------- #
# KITTI loading
# --------------------------------------------------------------------------- #
def _parse_calib(path: Path) -> Dict[str, List[float]]:
    values: Dict[str, List[float]] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = re.match(r"^(\w+):\s*(.*)$", line.strip())
        if match:
            values[match.group(1)] = [float(v) for v in match.group(2).split()]
    return values


def lidar2img_matrix(calib_path: Path, image_shape: Tuple[int, int]) -> np.ndarray:
    values = _parse_calib(calib_path)
    p2 = np.array(values["P2"], dtype=np.float32).reshape(3, 4)
    r0 = np.eye(4, dtype=np.float32)
    r0[:3, :3] = np.array(values["R0_rect"], dtype=np.float32).reshape(3, 3)
    tr = np.eye(4, dtype=np.float32)
    tr[:3, :] = np.array(values["Tr_velo_to_cam"], dtype=np.float32).reshape(3, 4)
    h, w = image_shape
    scale = np.array(
        [[w / 1242.0, 0.0, 0.0], [0.0, h / 375.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return scale @ (p2 @ r0 @ tr)


def load_gt(gt_dir: Path, sample_id: str) -> List[str]:
    path = gt_dir / f"{sample_id}.txt"
    if not path.exists():
        return []
    classes = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if parts and parts[0] != "DontCare":
            classes.append(parts[0])
    return classes


def load_sample(kitti_dir: Path, sample_id: str) -> dict:
    import cv2

    training = kitti_dir / "training"
    points = np.fromfile(training / "velodyne" / f"{sample_id}.bin", dtype=np.float32).reshape(-1, 4)
    image_bgr = cv2.imread(str(training / "image_2" / f"{sample_id}.png"))
    if image_bgr is None:
        raise FileNotFoundError(f"image not found: {training / 'image_2' / f'{sample_id}.png'}")
    h, w = image_bgr.shape[:2]
    calib = training / "calib" / f"{sample_id}.txt"
    l2i = lidar2img_matrix(calib, (h, w)) if calib.exists() else np.eye(3, 4, dtype=np.float32)
    return {
        "sample_id": sample_id,
        "points": points,
        "image_bgr": image_bgr,
        "lidar2img": l2i,
        "gt_classes": load_gt(training / "label_2", sample_id),
    }


# --------------------------------------------------------------------------- #
# detector plumbing
# --------------------------------------------------------------------------- #
def prepare_batch(scorer, points: np.ndarray, image_bgr: np.ndarray, lidar2img: np.ndarray) -> dict:
    """Pack a sample and run ``data_preprocessor`` (resize + normalise + voxelise)."""
    return scorer.prepare(points, image_bgr, lidar2img)


def class_scores(model, batch: dict, imgs: Optional[torch.Tensor] = None) -> Tuple[np.ndarray, torch.Tensor]:
    """Return ``(per-class max sigmoid scores, per-class logits)`` for batch size 1."""
    inputs = dict(batch["inputs"])
    if imgs is not None:
        inputs["imgs"] = imgs
    metas = [ds.metainfo for ds in batch["data_samples"]]
    _, feats = model.extract_feat(inputs, metas)
    head_out = model.pts_bbox_head(feats)
    cls_scores = head_out[0] if isinstance(head_out, (tuple, list)) else head_out["cls_scores"]
    if isinstance(cls_scores, torch.Tensor):
        cls_scores = [cls_scores]
    num_classes = len(CLASS_NAMES)
    logits = torch.cat(
        [s.float().permute(0, 2, 3, 1).reshape(s.shape[0], -1, num_classes) for s in cls_scores],
        dim=1,
    )
    conf = torch.sigmoid(logits).amax(dim=1)
    return conf.detach().cpu().numpy()[0], logits


class ArtImageClassifier(torch.nn.Module):
    """ART-compatible module: normalised image tensor -> 3 class logits."""

    def __init__(self, model, batch: dict) -> None:
        super().__init__()
        self.model = model
        self.base_inputs = dict(batch["inputs"])
        self.data_samples = batch["data_samples"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inputs = dict(self.base_inputs)
        inputs["imgs"] = x
        metas = [ds.metainfo for ds in self.data_samples]
        _, feats = self.model.extract_feat(inputs, metas)
        head_out = self.model.pts_bbox_head(feats)
        cls_scores = head_out[0] if isinstance(head_out, (tuple, list)) else head_out["cls_scores"]
        if isinstance(cls_scores, torch.Tensor):
            cls_scores = [cls_scores]
        num_classes = len(CLASS_NAMES)
        logits = torch.cat(
            [s.permute(0, 2, 3, 1).reshape(s.shape[0], -1, num_classes) for s in cls_scores], dim=1
        )
        conf = torch.sigmoid(logits).amax(dim=1)
        eps = 1e-6
        p = conf.clamp(eps, 1.0 - eps)
        return torch.log(p) - torch.log1p(-p)  # logit of the max score

    def image_grad_norm(self, x: torch.Tensor, y: int) -> float:
        x = x.detach().clone().requires_grad_(True)
        logits = self.forward(x)
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([y], device=logits.device))
        grad = torch.autograd.grad(loss, x)[0]
        return float(grad.norm())


# --------------------------------------------------------------------------- #
# ART attack
# --------------------------------------------------------------------------- #
def pixel_bounds() -> Tuple[np.ndarray, np.ndarray]:
    lo = (-MEAN_BGR).reshape(1, 3, 1, 1)
    hi = (255.0 - MEAN_BGR).reshape(1, 3, 1, 1)
    return lo, hi


def art_image_pgd(
    scorer,
    batch: dict,
    target_class: int,
    eps_pixel: float = 12.75,
    step_pixel: float = 2.55,
    steps: int = 10,
) -> Tuple[np.ndarray, float]:
    """ART ``ProjectedGradientDescent`` (L-inf) on the image branch.

    Returns the adversarial image in *model space* (normalised, 384x1248) and the
    gradient norm measured at the clean point.
    """
    from art.attacks.evasion import ProjectedGradientDescent
    from art.estimators.classification import PyTorchClassifier

    model = ArtImageClassifier(scorer.model, batch)
    x0 = batch["inputs"]["imgs"].detach().cpu().numpy().astype(np.float32)
    grad_norm = model.image_grad_norm(torch.from_numpy(x0).to(next(scorer.model.parameters()).device), target_class)

    lo, hi = pixel_bounds()
    estimator = PyTorchClassifier(
        model=model,
        loss=torch.nn.CrossEntropyLoss(),
        optimizer=torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-3),
        input_shape=(3, int(x0.shape[2]), int(x0.shape[3])),
        nb_classes=len(CLASS_NAMES),
        clip_values=(lo, hi),
        channels_first=True,
    )
    attack = ProjectedGradientDescent(
        estimator=estimator,
        norm=np.inf,
        eps=float(eps_pixel),
        eps_step=float(step_pixel),
        max_iter=int(steps),
        batch_size=1,
        verbose=False,
    )
    adv = attack.generate(x=x0, y=np.array([target_class]))
    return adv[0].astype(np.float32), grad_norm


def denormalise(adv_model_space: np.ndarray, original_shape: Tuple[int, int]) -> np.ndarray:
    """Model-space (normalised, resized) -> BGR uint8 image at the original size."""
    import cv2

    hwc = adv_model_space.transpose(1, 2, 0) + MEAN_BGR
    hwc = np.clip(hwc, 0, 255).astype(np.uint8)
    h, w = original_shape
    if hwc.shape[:2] != (h, w):
        hwc = cv2.resize(hwc, (w, h), interpolation=cv2.INTER_LINEAR)
    return hwc


def timer():
    return time.perf_counter()


def save_pointcloud_3d(
    clean: np.ndarray,
    adversarial: np.ndarray,
    defended: np.ndarray,
    out_path: Path,
    title: str,
    max_points: int = 25000,
) -> None:
    """Three-panel 3D projection of the original / attacked / defended point cloud."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    rng = np.random.default_rng(0)
    panels = (("原始点云", clean), ("攻击后", adversarial), ("防御后", defended))
    fig = plt.figure(figsize=(16.5, 5.4), dpi=110)
    for index, (name, cloud) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 3, index, projection="3d")
        take = min(max_points, len(cloud))
        sample = cloud[rng.choice(len(cloud), size=take, replace=False)]
        ax.scatter(sample[:, 0], sample[:, 1], sample[:, 2], c=sample[:, 2], s=0.35,
                   cmap="viridis", linewidths=0, alpha=0.8)
        ax.set_xlim(0.0, 70.4)
        ax.set_ylim(-40.0, 40.0)
        ax.set_zlim(-3.0, 1.0)
        ax.set_xlabel("X 前向 / m", fontsize=8)
        ax.set_ylabel("Y 左向 / m", fontsize=8)
        ax.set_zlabel("Z 高 / m", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title(f"{name}（{len(cloud):,} 点 / 显示 {take:,}）", fontsize=11)
        ax.view_init(elev=26, azim=-62)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- #
# real detection results (post-processed 3D boxes)
# --------------------------------------------------------------------------- #
DET_COLORS = {"Pedestrian": (0, 200, 255), "Cyclist": (0, 220, 0), "Car": (255, 80, 80)}


def detect_boxes(model, batch: dict, imgs: Optional[torch.Tensor] = None, max_boxes: int = 20, *, predictions=None, stage=None) -> List[dict]:
    """Run the detector's full test-time post-processing (NMS + bbox decoding).

    ``class_scores`` above only reads the head's class logits; this function goes
    through ``predict`` (``pred_instances_3d``) so the numbers come from the real
    detection pipeline, not from the raw head activations.
    """
    inputs = dict(batch["inputs"])
    if imgs is not None:
        inputs["imgs"] = imgs
    with torch.no_grad():
        results = model(inputs, batch["data_samples"], mode="predict")
    inst = getattr(results[0], "pred_instances_3d", None)
    if predictions is not None:
        if inst is None:
            raise RuntimeError("Detector did not return pred_instances_3d")
        predictions[stage] = {key: getattr(inst, key).cpu() for key in
                              ("bboxes_3d", "scores_3d", "labels_3d")}
    boxes: List[dict] = []
    if inst is None or len(inst) == 0:
        return boxes
    tensor = inst.bboxes_3d.tensor.detach().cpu().numpy()
    corners = inst.bboxes_3d.corners.detach().cpu().numpy()
    labels = inst.labels_3d.detach().cpu().numpy()
    scores = inst.scores_3d.detach().cpu().numpy()
    for index in np.argsort(-scores)[:max_boxes]:
        boxes.append(
            {
                "class": CLASS_NAMES[int(labels[index])] if int(labels[index]) < len(CLASS_NAMES) else str(int(labels[index])),
                "score": round(float(scores[index]), 6),
                "center_xyz": [round(float(v), 3) for v in tensor[index, :3]],
                "size_lwh": [round(float(v), 3) for v in tensor[index, 3:6]],
                "yaw": round(float(tensor[index, 6]), 4),
                "corners": np.round(corners[index], 3).tolist(),
            }
        )
    return boxes


def draw_boxes(
    image_bgr: np.ndarray,
    lidar2img: np.ndarray,
    boxes: List[dict],
    out_path: Path,
    title: str = "",
    min_score: float = 0.3,
) -> None:
    """Draw the projected 3D boxes of ``detect_boxes`` on the camera image.

    Only boxes with ``score >= min_score`` are drawn (all of them stay in the
    JSON); low-score anchor-head boxes pile up around the ego vehicle and make
    the picture unreadable.
    """
    import cv2

    canvas = image_bgr.copy()
    shown = [box for box in boxes if box["score"] >= min_score]
    edges = (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    for box in shown:
        color = DET_COLORS.get(box["class"], (200, 200, 200))
        pts = []
        for corner in box["corners"]:
            p = lidar2img @ np.array([corner[0], corner[1], corner[2], 1.0], dtype=np.float32)
            if p[2] <= 1e-3:
                pts.append(None)
                continue
            pts.append((float(p[0] / p[2]), float(p[1] / p[2])))
        for a, b in edges:
            if pts[a] is None or pts[b] is None:
                continue
            pa = (int(round(pts[a][0])), int(round(pts[a][1])))
            pb = (int(round(pts[b][0])), int(round(pts[b][1])))
            cv2.line(canvas, pa, pb, color, 2, cv2.LINE_AA)
        visible = [p for p in pts if p is not None]
        if visible:
            anchor = min(visible, key=lambda p: p[1])
            label = f"{box['class']} {box['score']:.3f}"
            cv2.putText(canvas, label, (int(anchor[0]), max(18, int(anchor[1]) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    if title:
        cv2.putText(canvas, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(canvas, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
