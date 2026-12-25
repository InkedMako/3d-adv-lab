#!/usr/bin/env python3
"""
实验核心：与 docs_summary/experiment_report.pdf 保持一致的单一样本攻击-防御流水线。

本模块只做数值计算与结果构建，不依赖 Flask，也不在导入时依赖 torch/mmdet3d，
因此既能被 backend/app.py 复用，也能被 scripts/run_experiment.py 复用，
并可在无 GPU 环境下被 tests/ 直接验证。

参数来源
--------
* 点云 FGSM：epsilon=0.3，扰动比例 22%（样本 000013 的 125,110 点中 27,524 点，
  实测平均位移 0.066 m，与报告 §3.2/§4.3.2 一致）。
* 图像 PGD：epsilon=0.05，steps=10，step_size=0.01（报告 §3.2）。
* 点云防御：SOR k=20 后接半径滤波 radius=0.3 m、min_neighbors=10（报告 §3.3）。
* 图像防御：GaussianBlur 5x5、sigma=1.0（报告 §3.3）。
* 判定：置信度下降 >30% 判攻击成功；类别与原始一致且恢复至原始 >=90% 判防御成功
  （报告 §3.4/§4.1）。

已知文档冲突（以可复算的事实为准）
--------------------------------
报告 §3.3 写 SOR "标准差倍数 2.0"，但 §4.3.3 的分解（SOR 7.01% + 半径 2.99%）
以及 §4.1 的 12,251 个移除点，只有 std_ratio=1.0 才能复现：在 000013 上
SOR(20, 2.0) 只移除 3,453 点（2.76%），SOR(20, 1.0) 才移除 8,772 点（7.01%），
再经半径滤波共移除 12,251 点（9.79%）。因此本模块默认使用实测有效的 1.0，
并通过 SOR_STD_RATIO_DOCUMENTED 保留报告文本值，写入 report.json 供核对。

同样地，报告 §3.2 把图像 PGD 描述为"每步计算梯度"，但 §4.5 自述实际采用
随机扰动；生成 000013 结果的脚本（scripts/analysis/multimodal_robustness_real.py）
也是随机方向 + 投影。为复现报告数字，pgd_image 默认是"随机方向 + ε 球投影"，
并通过 grad_fn 参数支持真正的梯度方向（scripts/attack/mvxnet_grad_attack.py 走该路径）。
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 与实验报告对齐的常量
# ---------------------------------------------------------------------------

REPORT_SAMPLE_ID = "000013"

ATTACK_POINTCLOUD = {
    "method": "FGSM",
    "epsilon": 0.3,
    "perturb_ratio": 0.22,
}
ATTACK_IMAGE = {
    "method": "PGD",
    "epsilon": 0.05,
    "steps": 10,
    "step_size": 0.01,
}
DEFENSE_POINTCLOUD = {
    "method": "SOR",
    "nb_neighbors": 20,
    "std_ratio": 1.0,
    "radius": 0.3,
    "min_neighbors": 10,
}
DEFENSE_IMAGE = {
    "method": "GaussianBlur",
    "kernel_size": 5,
    "sigma": 1.0,
}
THRESHOLDS = {
    "attack_drop_ratio": 30.0,
    "defense_recovery_of_original": 90.0,
}

#: 报告 §3.3 文本写的 2.0（实测不能复现 12,251，故仅作为元数据保留）
SOR_STD_RATIO_DOCUMENTED = 2.0

SEED = 42

#: KITTI 三分类（与 configs/multimodal/mvxnet_kitti_3class.py 的 metainfo 一致）
CLASS_NAMES = ("Pedestrian", "Cyclist", "Car")

RESULT_REQUIRED_KEYS = (
    "sample_id",
    "timestamp",
    "gt_classes",
    "model",
    "attack",
    "defense",
    "results",
    "metrics",
    "point_counts",
    "validation",
    "timing",
)


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------

class DataError(RuntimeError):
    """KITTI 样本缺失或不可读。"""


def load_kitti_sample(kitti_dir: Path, sample_id: str) -> Dict[str, object]:
    """加载 KITTI 单样本；缺失即报错，绝不生成合成数据。"""
    from PIL import Image

    sample_id = str(sample_id).zfill(6)
    training = Path(kitti_dir) / "training"
    pc_path = training / "velodyne" / f"{sample_id}.bin"
    img_path = training / "image_2" / f"{sample_id}.png"
    label_path = training / "label_2" / f"{sample_id}.txt"
    calib_path = training / "calib" / f"{sample_id}.txt"

    for path in (pc_path, img_path):
        if not path.exists():
            raise DataError(f"缺少 KITTI 文件: {path}")

    pc = np.fromfile(str(pc_path), dtype=np.float32).reshape(-1, 4)
    img = np.array(Image.open(str(img_path)).convert("RGB"))

    gt_classes: List[str] = []
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if parts:
                gt_classes.append(parts[0])

    return {
        "sample_id": sample_id,
        "pc": pc,
        "img": img,
        "gt_classes": gt_classes,
        "calib_path": str(calib_path) if calib_path.exists() else None,
        "paths": {
            "pointcloud": str(pc_path),
            "image": str(img_path),
            "label": str(label_path) if label_path.exists() else None,
            "calib": str(calib_path) if calib_path.exists() else None,
        },
    }


# ---------------------------------------------------------------------------
# 攻击
# ---------------------------------------------------------------------------

def fgsm_pointcloud(
    pc: np.ndarray,
    epsilon: float = ATTACK_POINTCLOUD["epsilon"],
    perturb_ratio: float = ATTACK_POINTCLOUD["perturb_ratio"],
    seed: int = SEED,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """报告 §3.2 的点云 FGSM：随机选取部分点，沿随机符号方向平移 epsilon。

    前三个坐标被扰动，强度通道保持不变。返回 (对抗点云, 统计信息)。
    """
    pc = np.asarray(pc)
    adv = pc.copy()
    np.random.seed(seed)
    n = len(pc)
    k = int(n * float(perturb_ratio))
    stats = {"perturbed_points": k, "total_points": n, "mean_abs_perturb": 0.0}
    if k <= 0 or n == 0:
        return adv, stats

    idx = np.random.choice(n, k, replace=False)
    sign = np.random.choice([-1, 1], size=pc[idx, :3].shape)
    adv[idx, :3] = pc[idx, :3] + (float(epsilon) * sign).astype(pc.dtype)
    stats["mean_abs_perturb"] = float(np.mean(np.abs(adv[:, :3] - pc[:, :3])))
    return adv, stats


def pgd_image(
    img: np.ndarray,
    epsilon: float = ATTACK_IMAGE["epsilon"],
    steps: int = ATTACK_IMAGE["steps"],
    step_size: float = ATTACK_IMAGE["step_size"],
    seed: int = SEED,
    grad_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """报告 §3.2 的图像 PGD（ε 球投影）。

    ``grad_fn`` 为 None 时使用随机方向（复现报告数字，报告 §4.5 已如实说明）；
    传入 ``grad_fn`` 时使用真实梯度符号（真梯度基线，见 scripts/attack/）。
    """
    img = np.asarray(img)
    original = img.astype(np.float32) / 255.0
    adv = original.copy()
    np.random.seed(seed)
    adv = adv + np.random.uniform(-epsilon, epsilon, adv.shape).astype(np.float32)
    adv = np.clip(adv, 0.0, 1.0)

    for _ in range(int(steps)):
        if grad_fn is None:
            grad = np.random.randn(*adv.shape).astype(np.float32)
            grad = grad / (np.linalg.norm(grad) + 1e-10)
        else:
            grad = np.asarray(grad_fn(adv * 255.0), dtype=np.float32)
            norm = float(np.linalg.norm(grad))
            if norm > 0:
                grad = grad / norm

        adv = adv + float(step_size) * np.sign(grad)
        perturbation = np.clip(adv - original, -epsilon, epsilon)
        adv = np.clip(original + perturbation, 0.0, 1.0)

    actual_max = float(np.max(np.abs(adv - original))) if adv.size else 0.0
    return (adv * 255).astype(np.uint8), {"max_perturb": actual_max}


# ---------------------------------------------------------------------------
# 防御
# ---------------------------------------------------------------------------

def sor_denoise(pc: np.ndarray, k: int = 20, std_ratio: float = 1.0) -> np.ndarray:
    """统计离群点去除（与报告 §3.3 的 SOR 一致）。"""
    from scipy.spatial import cKDTree

    pc = np.asarray(pc)
    if len(pc) <= int(k):
        return pc.copy()
    coords = pc[:, :3]
    distances, _ = cKDTree(coords).query(coords, k=int(k))
    mean_dist = np.mean(distances, axis=1)
    threshold = float(np.mean(mean_dist)) + float(std_ratio) * float(np.std(mean_dist))
    return pc[mean_dist < threshold]


def radius_filter(pc: np.ndarray, radius: float = 0.3, min_neighbors: int = 10) -> np.ndarray:
    """半径滤波：半径内邻居数不足者移除（与报告 §3.3 一致）。"""
    from scipy.spatial import cKDTree

    pc = np.asarray(pc)
    if len(pc) <= int(min_neighbors):
        return pc.copy()
    coords = pc[:, :3]
    _, indices = cKDTree(coords).query(coords, k=int(min_neighbors) + 1)
    diffs = coords[indices[:, 1:]] - coords[:, np.newaxis, :]
    distances = np.sqrt(np.sum(diffs ** 2, axis=2))
    mask = np.any(distances < float(radius), axis=1)
    return pc[mask]


def gaussian_blur_img(img: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """图像高斯模糊（报告 §3.3）。"""
    import cv2

    return cv2.GaussianBlur(np.asarray(img), (int(kernel_size), int(kernel_size)), float(sigma))


def defend_scan(pc: np.ndarray, k=20, std_ratio=1.0, radius=0.3, min_neighbors=10):
    """Denoise ordered KITTI scans using local continuity and range-scaled support."""
    from scipy.spatial import cKDTree

    cloud = np.asarray(pc).copy()
    if len(cloud) < 9:
        return cloud, {"scan_repaired": 0, "sor_removed": 0, "radius_removed": 0}
    xyz = cloud[:, :3]
    distance = np.linalg.norm(xyz[:, :2], axis=1)
    # KITTI azimuth spacing increases with range. Retain depth edges when
    # neither side of a return agrees with the other.
    spacing = np.clip(0.004 * distance, 0.025, 0.16)
    center = xyz[4:-4]
    offsets = np.arange(1, 5)
    indices = np.arange(4, len(xyz) - 4)[:, None]
    left, right = xyz[indices - offsets], xyz[indices + offsets]
    pairs = np.linalg.norm(left - right, axis=2) / (2 * offsets)
    agree = pairs < spacing[4:-4, None] * 1.6
    nearest = agree.argmax(axis=1)
    rows = np.arange(len(center))
    estimate = (left[rows, nearest] + right[rows, nearest]) / 2
    error = np.linalg.norm(center - estimate, axis=1)
    repair = agree.any(axis=1) & (error > np.maximum(0.10, 2 * spacing[4:-4])) & (error < 0.85)
    center[repair] = estimate[repair]

    # Apply robust SOR to range-normalized distances. Use the actual neighbor
    # count, excluding self, and require fewer returns on sparse distant scans.
    tree = cKDTree(xyz)
    dist, _ = tree.query(xyz, k=min(max(k, min_neighbors) + 1, len(xyz)))
    local = dist[:, 1:k+1].mean(axis=1) / spacing
    median = np.median(local)
    mad = np.median(np.abs(local - median))
    supported = local <= median + (2 + std_ratio) * 1.4826 * mad
    required = np.clip(np.ceil(min_neighbors * 0.025 / spacing).astype(int), 2, dist.shape[1]-1)
    dense = dist[np.arange(len(dist)), required] <= np.maximum(radius * 0.55, spacing * 2.5)
    return cloud[supported & dense], {
        "scan_repaired": int(repair.sum()), "sor_removed": int((~supported).sum()),
        "radius_removed": int((supported & ~dense).sum()),
    }


def defend_pointcloud(
    pc: np.ndarray,
    k: int = 20,
    std_ratio: float = 1.0,
    radius: float = 0.3,
    min_neighbors: int = 10,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """SOR -> 半径滤波 两阶段管道，返回过滤后点云与各阶段移除数。"""
    after_sor = sor_denoise(pc, k=k, std_ratio=std_ratio)
    after_radius = radius_filter(after_sor, radius=radius, min_neighbors=min_neighbors)
    return after_radius, {
        "sor_removed": int(len(pc) - len(after_sor)),
        "radius_removed": int(len(after_sor) - len(after_radius)),
    }


# ---------------------------------------------------------------------------
# 指标与判定（报告 §3.4）
# ---------------------------------------------------------------------------

def compute_metrics(
    clean_conf: float,
    adv_conf: float,
    def_conf: float,
    clean_pred: str,
    adv_pred: str,
    def_pred: str,
    point_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, object]:
    clean_conf, adv_conf, def_conf = float(clean_conf), float(adv_conf), float(def_conf)
    drop = clean_conf - adv_conf
    drop_ratio = drop / clean_conf * 100.0 if clean_conf > 0 else 0.0
    recovery = def_conf - adv_conf
    recovery_ratio = recovery / drop * 100.0 if drop > 0 else 0.0
    recovery_of_original = def_conf / clean_conf * 100.0 if clean_conf > 0 else 0.0

    pred_same_clean_def = clean_pred == def_pred
    pred_diff_clean_adv = clean_pred != adv_pred
    attack_success = bool(pred_diff_clean_adv or drop_ratio > THRESHOLDS["attack_drop_ratio"])
    defense_success = bool(
        pred_same_clean_def
        and recovery_of_original >= THRESHOLDS["defense_recovery_of_original"]
    )

    metrics = {
        "confidence_drop": round(drop, 4),
        "confidence_drop_ratio": round(drop_ratio, 4),
        "confidence_recovery": round(recovery, 4),
        "recovery_ratio": round(recovery_ratio, 4),
        "defense_recovery_of_original": round(recovery_of_original, 4),
    }
    validation = {
        "attack_success": attack_success,
        "defense_success": defense_success,
        "overall_meet": bool(attack_success and defense_success),
        "pred_same_clean_def": pred_same_clean_def,
        "pred_diff_clean_adv": pred_diff_clean_adv,
        "confidence_decrease_then_increase": bool(drop > 0 and def_conf > adv_conf),
    }
    if point_counts:
        total = int(point_counts.get("adversarial", 0))
        removed = int(point_counts.get("sor_removed", 0)) + int(point_counts.get("radius_removed", 0))
        metrics["point_removal_ratio"] = round(removed / total * 100.0, 4) if total else 0.0
    return {"metrics": metrics, "validation": validation}


def build_result(
    sample_id: str,
    gt_classes: Sequence[str],
    predictions: Dict[str, Tuple[str, float]],
    point_counts: Dict[str, int],
    timing: Dict[str, float],
    attack: Optional[Dict[str, object]] = None,
    defense: Optional[Dict[str, object]] = None,
    mode: str = "real",
    setting: str = "joint",
    warnings: Optional[Sequence[str]] = None,
    seed: int = SEED,
) -> Dict[str, object]:
    """构建与报告 result.json 同构的结果（history/transform 可直接读取）。"""
    clean_pred, clean_conf = predictions["clean"]
    adv_pred, adv_conf = predictions["adversarial"]
    def_pred, def_conf = predictions["defended"]

    sc = compute_metrics(
        clean_conf, adv_conf, def_conf, clean_pred, adv_pred, def_pred, point_counts
    )
    result: Dict[str, object] = {
        "sample_id": str(sample_id).zfill(6),
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "gt_classes": list(gt_classes),
        "model": "MVXNet (multimodal) - Real MMDetection3D",
        "mode": mode,
        "setting": setting,
        "seed": int(seed),
        "attack": attack
        or {
            "pointcloud": dict(ATTACK_POINTCLOUD),
            "image": dict(ATTACK_IMAGE),
        },
        "defense": defense
        or {
            "pointcloud": dict(DEFENSE_POINTCLOUD),
            "image": dict(DEFENSE_IMAGE),
            "std_ratio_documented": SOR_STD_RATIO_DOCUMENTED,
        },
        "results": {
            "clean": {"prediction": clean_pred, "confidence": round(float(clean_conf), 6)},
            "adversarial": {"prediction": adv_pred, "confidence": round(float(adv_conf), 6)},
            "defended": {"prediction": def_pred, "confidence": round(float(def_conf), 6)},
        },
        "metrics": sc["metrics"],
        "point_counts": {
            "clean": int(point_counts.get("clean", 0)),
            "adversarial": int(point_counts.get("adversarial", 0)),
            "defended": int(point_counts.get("defended", 0)),
            "sor_removed": int(point_counts.get("sor_removed", 0)),
            "radius_removed": int(point_counts.get("radius_removed", 0)),
        },
        "validation": sc["validation"],
        "timing": {k: round(float(v), 4) for k, v in timing.items()},
    }
    if warnings:
        result["warnings"] = list(warnings)
    return result


def build_report_json(
    result: Dict[str, object],
    artifacts: Dict[str, str],
    env: Optional[Dict[str, object]] = None,
    n_samples: int = 1,
) -> Dict[str, object]:
    """开题报告 §3.2/§3.6 要求的最小 report.json 结构。"""
    return {
        "task": "multimodal_3d_adversarial_robustness",
        "n_samples": int(n_samples),
        "sample_id": result.get("sample_id"),
        "attack": result.get("attack"),
        "defense": result.get("defense"),
        "metrics": result.get("metrics"),
        "validation": result.get("validation"),
        "point_counts": result.get("point_counts"),
        "artifacts": artifacts,
        "env": env or collect_env(),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }


def collect_env() -> Dict[str, object]:
    env: Dict[str, object] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    try:
        import scipy

        env["scipy"] = scipy.__version__
    except Exception:
        pass
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as e:  # pragma: no cover - 环境相关
        env["torch"] = f"unavailable: {e.__class__.__name__}"
    return env


# ---------------------------------------------------------------------------
# 标准化产物（开题报告 §3.2）
# ---------------------------------------------------------------------------

ARTIFACT_NAMES = {
    "clean_points": "clean.npy",
    "adversarial_points": "adversarial.npy",
    "defended_points": "defended.npy",
    "comparison_3d": "comparison_3d.png",
    "comparison_2d_xy": "comparison_2d_xy.png",
    "original_image": "original_image.png",
    "attacked_image": "attacked_image.png",
    "defended_image": "defended_image.png",
    "original_bev": "original_bev.png",
    "attacked_bev": "attacked_bev.png",
    "defended_bev": "defended_bev.png",
    "results_comparison": "results_comparison.png",
    "result_json": "result.json",
    "report_json": "report.json",
    "log": "experiment_log.txt",
}


def save_standard_artifacts(
    out_dir: Path,
    pc: np.ndarray,
    adv_pc: np.ndarray,
    def_pc: np.ndarray,
    images: Optional[Dict[str, np.ndarray]] = None,
    result: Optional[Dict[str, object]] = None,
) -> Dict[str, str]:
    """保存开题报告要求的 .npy 产物并返回相对路径清单。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / ARTIFACT_NAMES["clean_points"], pc)
    np.save(out_dir / ARTIFACT_NAMES["adversarial_points"], adv_pc)
    np.save(out_dir / ARTIFACT_NAMES["defended_points"], def_pc)

    from PIL import Image

    artifacts: Dict[str, str] = {
        "clean_points": ARTIFACT_NAMES["clean_points"],
        "adversarial_points": ARTIFACT_NAMES["adversarial_points"],
        "defended_points": ARTIFACT_NAMES["defended_points"],
    }
    for key, arr in (images or {}).items():
        name = ARTIFACT_NAMES.get(key, f"{key}.png")
        Image.fromarray(np.asarray(arr)).save(out_dir / name)
        artifacts[key] = name

    if result is not None:
        (out_dir / ARTIFACT_NAMES["result_json"]).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        artifacts["result_json"] = ARTIFACT_NAMES["result_json"]
    return artifacts
