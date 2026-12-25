#!/usr/bin/env python3
"""
统一实验入口（开题报告 §3.2 / 实验报告 §3.1）。

一次运行完成"原始推理 -> 攻击 -> 攻击后推理 -> 防御 -> 防御后推理"，
并落盘开题报告要求的最小产物集：

    outputs/<sample>_report_<timestamp>/
        clean.npy  adversarial.npy  defended.npy
        original_image.png  attacked_image.png  defended_image.png
        original_bev.png  attacked_bev.png  defended_bev.png
        comparison_3d.png  comparison_2d_xy.png  results_comparison.png
        result.json  report.json  experiment_log.txt

用法（需要安装了 mmcv/mmdet3d 的环境）::

    python scripts/run_experiment.py --sample 000013
    python scripts/run_experiment.py --sample 000013 --config configs/multimodal/mvxnet_kitti_3class.py \\
        --checkpoint checkpoints/mvxnet_fixed.pth
    python scripts/run_experiment.py --sample 000013 --check    # 不加载模型，仅校验数据/攻防/指标

默认参数与 docs_summary/experiment_report.pdf 一致（见 backend/experiment_core.py）。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

import experiment_core as core  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "multimodal" / "mvxnet_kitti_3class.py"
CHECKPOINT_CANDIDATES = (
    "mvxnet_fixed.pth",
    "mvxnet_correct.pth",
    "mvxnet_fpn_dv_second_secfpn_8xb2-80e_kitti-3d-3class_20240101_000000-8963258a.pth",
    "mvxnet.pth",
)


# ---------------------------------------------------------------------------
# 可视化（仅依赖 numpy + PIL；matplotlib 可选）
# ---------------------------------------------------------------------------

def points_to_bev(pc: np.ndarray, width: int = 800, height: int = 440) -> np.ndarray:
    """俯视图（x 前向 [-5, 75] m，y 左向 [-40, 40] m），返回 RGB uint8。"""
    xlim, ylim = (-5.0, 75.0), (-40.0, 40.0)
    pts = np.asarray(pc)
    mask = (
        (pts[:, 0] >= xlim[0])
        & (pts[:, 0] < xlim[1])
        & (pts[:, 1] >= ylim[0])
        & (pts[:, 1] < ylim[1])
    )
    pts = pts[mask]
    hist, _, _ = np.histogram2d(
        pts[:, 0], pts[:, 1], bins=[int(width), int(height)], range=[xlim, ylim]
    )
    img = np.log1p(hist)
    peak = float(img.max()) or 1.0
    img = (img / peak * 255.0).astype(np.uint8)
    img = np.flipud(img.T)  # (height, width)，y 轴向上
    return np.stack([img, img, img], axis=-1)


def _save_images(out_dir: Path, images: dict) -> None:
    from PIL import Image

    for name, arr in images.items():
        Image.fromarray(np.asarray(arr)).save(out_dir / f"{name}.png")


def _make_plots(out_dir: Path, pc, adv_pc, def_pc, confidences: dict, log) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - 环境相关
        log(f"[warn] matplotlib 不可用，跳过 3D/2D 对比图: {exc}")
        return

    rng = np.random.default_rng(core.SEED)
    states = [("Clean", pc), ("Adversarial", adv_pc), ("Defended", def_pc)]

    def _subsample(arr, n=6000):
        if len(arr) <= n:
            return arr
        return arr[rng.choice(len(arr), n, replace=False)]

    try:
        fig = plt.figure(figsize=(15, 5))
        for i, (title, arr) in enumerate(states, 1):
            ax = fig.add_subplot(1, 3, i, projection="3d")
            s = _subsample(arr)
            ax.scatter(s[:, 0], s[:, 1], s[:, 2], s=0.4, c=s[:, 2], cmap="viridis", linewidths=0)
            ax.set_title(f"{title} ({len(arr):,} pts)")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.set_zlabel("z (m)")
            ax.set_xlim(-5, 75)
            ax.set_ylim(-40, 40)
        fig.tight_layout()
        fig.savefig(out_dir / core.ARTIFACT_NAMES["comparison_3d"], dpi=110)
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for ax, (title, arr) in zip(axes, states):
            s = _subsample(arr, 20000)
            ax.scatter(s[:, 0], s[:, 1], s=0.25, c="#2c7fb8", linewidths=0)
            ax.set_title(f"{title} ({len(arr):,} pts)")
            ax.set_xlim(-5, 75)
            ax.set_ylim(-40, 40)
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.set_aspect("equal", adjustable="box")
        fig.tight_layout()
        fig.savefig(out_dir / core.ARTIFACT_NAMES["comparison_2d_xy"], dpi=110)
        plt.close(fig)

        labels = ["Clean", "Adversarial", "Defended"]
        values = [confidences["clean"], confidences["adversarial"], confidences["defended"]]
        fig, ax = plt.subplots(figsize=(6, 4.5))
        bars = ax.bar(labels, values, color=["#4daf4a", "#e41a1c", "#377eb8"])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.4f}",
                    ha="center", fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Confidence")
        ax.set_title("Confidence: clean -> attacked -> defended")
        fig.tight_layout()
        fig.savefig(out_dir / core.ARTIFACT_NAMES["results_comparison"], dpi=110)
        plt.close(fig)
    except Exception as exc:  # pragma: no cover - 环境相关
        log(f"[warn] 绘图失败: {exc}")


# ---------------------------------------------------------------------------
# 模型推理
# ---------------------------------------------------------------------------

def resolve_checkpoint(explicit: str | None) -> str | None:
    if explicit:
        path = Path(explicit)
        return str(path if path.is_absolute() else (ROOT / explicit))
    for name in CHECKPOINT_CANDIDATES:
        candidate = ROOT / "checkpoints" / name
        if candidate.exists() and candidate.stat().st_size > 1024 * 1024:
            return str(candidate)
    return None


def load_model(config: str, checkpoint: str | None, device: str, log):
    from mmdet3d_model import MMDetection3DModel

    config_path = str(Path(config) if Path(config).is_absolute() else ROOT / config)
    log(f"[info] 加载模型 config={config_path}")
    log(f"[info] checkpoint={checkpoint or '(config 内置 load_from)'} device={device}")
    model = MMDetection3DModel(config_path, checkpoint_path=checkpoint, device=device)
    return model


def predict(model, pc: np.ndarray, img: np.ndarray, calib_path: str | None,
            tmp_dir: Path, tag: str):
    from PIL import Image

    bin_path = tmp_dir / f"{tag}.bin"
    png_path = tmp_dir / f"{tag}.png"
    np.ascontiguousarray(pc, dtype=np.float32).tofile(str(bin_path))
    Image.fromarray(np.asarray(img)).save(png_path)
    return model.get_top_prediction(str(bin_path), str(png_path), calib_path)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def run(args) -> int:
    started = time.time()
    kitti_dir = Path(args.kitti).resolve() if args.kitti else ROOT / "data" / "kitti"
    settings = ("pointcloud", "image", "joint") if args.setting == "all" else (args.setting,)
    if args.setting == "all":
        print("[warn] --setting all 尚未实现，按 joint 执行")
    setting = settings[-1]

    out_dir = Path(args.out).resolve() / f"{args.sample.zfill(6)}_report_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / core.ARTIFACT_NAMES["log"]
    lines: list[str] = []

    def log(message: str) -> None:
        lines.append(message)
        print(message)

    env = core.collect_env()
    log(f"[info] python={env.get('python')} numpy={env.get('numpy')} torch={env.get('torch')}")
    log(f"[info] sample={args.sample} setting={setting} seed={args.seed} out={out_dir}")

    t0 = time.time()
    try:
        sample = core.load_kitti_sample(kitti_dir, args.sample)
    except core.DataError as exc:
        log(f"[error] {exc}")
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 2
    t_data = time.time() - t0

    pc: np.ndarray = sample["pc"]  # type: ignore[assignment]
    img: np.ndarray = sample["img"]  # type: ignore[assignment]
    calib_path = sample["calib_path"]
    warnings: list[str] = []
    if not calib_path:
        warnings.append("缺少 calib 文件，多模态对齐将退化为单模态")
        log("[warn] " + warnings[-1])
    if not sample["gt_classes"]:
        warnings.append("缺少 label_2 标注，gt_classes 为空")

    # ---- 攻击 ----
    t0 = time.time()
    adv_pc, pc_stats = core.fgsm_pointcloud(pc, seed=args.seed)
    adv_img, img_stats = core.pgd_image(img, seed=args.seed)
    t_attack = time.time() - t0
    log(f"[info] pointcloud FGSM: {pc_stats['perturbed_points']}/{pc_stats['total_points']} pts, "
        f"mean|d|={pc_stats['mean_abs_perturb']:.6f}")
    log(f"[info] image PGD: max|d|={img_stats['max_perturb']:.6f} (eps={core.ATTACK_IMAGE['epsilon']})")

    # ---- 防御 ----
    t0 = time.time()
    def_pc, removal = core.defend_pointcloud(adv_pc, std_ratio=args.sor_std)
    def_img = core.gaussian_blur_img(adv_img)
    t_defense = time.time() - t0
    log(f"[info] SOR removed={removal['sor_removed']} radius removed={removal['radius_removed']} "
        f"-> defended {len(def_pc)} pts")

    if args.check:
        metrics = core.compute_metrics(
            0.9046, 0.5780, 0.8165, "Car", "Car", "Car",
            {"adversarial": len(adv_pc), "sor_removed": removal["sor_removed"],
             "radius_removed": removal["radius_removed"]},
        )
        log("[check] 用报告置信度校验指标公式: " + json.dumps(metrics, ensure_ascii=False))
        log("[check] 报告 §4.3.3 参考值：sor_removed=8772, radius_removed=3479, total 12251(9.79%)")
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[check] 数据与攻防复算完成，用时 {time.time() - started:.1f}s")
        return 0

    # ---- 推理（三态）----
    tmp_dir = out_dir / "tmp"
    tmp_dir.mkdir(exist_ok=True)
    t0 = time.time()
    try:
        model = load_model(args.config, resolve_checkpoint(args.checkpoint), args.device, log)
    except Exception as exc:
        log(f"[error] 模型初始化失败: {exc.__class__.__name__}: {exc}")
        log("[hint] 本仓库不提供伪造置信度：请在安装 mmcv/mmdet3d 且具备 GPU 的环境中重跑。")
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 3
    t_model_init = time.time() - t0

    t0 = time.time()
    preds: dict[str, tuple[str, float]] = {}
    preds["clean"] = predict(model, pc, img, calib_path, tmp_dir, "clean")
    preds["adversarial"] = predict(model, adv_pc, adv_img, calib_path, tmp_dir, "adversarial")
    preds["defended"] = predict(model, def_pc, def_img, calib_path, tmp_dir, "defended")
    t_inference = time.time() - t0
    for key, (label, score) in preds.items():
        log(f"[info] {key}: {label} {score:.6f}")

    # ---- 可视化与产物 ----
    t0 = time.time()
    _save_images(out_dir, {
        "original_image": img,
        "attacked_image": adv_img,
        "defended_image": def_img,
        "original_bev": points_to_bev(pc),
        "attacked_bev": points_to_bev(adv_pc),
        "defended_bev": points_to_bev(def_pc),
    })
    _make_plots(out_dir, pc, adv_pc, def_pc,
                {k: v[1] for k, v in preds.items()}, log)
    t_viz = time.time() - t0

    timing = {
        "data_load": t_data,
        "model_init": t_model_init,
        "attack": t_attack,
        "defense": t_defense,
        "inference": t_inference,
        "visualization": t_viz,
        "total": time.time() - started,
    }
    point_counts = {
        "clean": int(len(pc)),
        "adversarial": int(len(adv_pc)),
        "defended": int(len(def_pc)),
        "sor_removed": removal["sor_removed"],
        "radius_removed": removal["radius_removed"],
    }
    result = core.build_result(
        sample_id=sample["sample_id"],
        gt_classes=sample["gt_classes"],
        predictions=preds,
        point_counts=point_counts,
        timing=timing,
        mode="real",
        setting=setting,
        warnings=warnings,
        seed=args.seed,
    )
    artifacts = core.save_standard_artifacts(out_dir, pc, adv_pc, def_pc, result=result)
    artifacts.update({
        "images": ",".join(k for k in ("original_image", "attacked_image", "defended_image")),
        "bevs": ",".join(k for k in ("original_bev", "attacked_bev", "defended_bev")),
        "comparison_3d": core.ARTIFACT_NAMES["comparison_3d"],
        "comparison_2d_xy": core.ARTIFACT_NAMES["comparison_2d_xy"],
        "results_comparison": core.ARTIFACT_NAMES["results_comparison"],
        "log": core.ARTIFACT_NAMES["log"],
    })
    report = core.build_report_json(result, artifacts, env=env, n_samples=1)
    (out_dir / core.ARTIFACT_NAMES["report_json"]).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"[info] attack_success={result['validation']['attack_success']} "
        f"defense_success={result['validation']['defense_success']}")
    log(f"[info] drop_ratio={result['metrics']['confidence_drop_ratio']:.2f}% "
        f"recovery_of_original={result['metrics']['defense_recovery_of_original']:.2f}%")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[done] 结果目录: {out_dir}")
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="统一实验入口（报告复现）")
    parser.add_argument("--sample", default=core.REPORT_SAMPLE_ID, help="KITTI 样本号，默认 000013")
    parser.add_argument("--setting", default="joint", choices=["joint", "pointcloud", "image", "all"])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", default=None, help="默认自动选择 checkpoints/ 下可用权重")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kitti", default=None, help="KITTI 根目录，默认 data/kitti")
    parser.add_argument("--out", default=str(ROOT / "outputs"))
    parser.add_argument("--seed", type=int, default=core.SEED)
    parser.add_argument("--sor-std", type=float, default=core.DEFENSE_POINTCLOUD["std_ratio"],
                        help="SOR 标准差倍数；报告 §4 的数字对应 1.0")
    parser.add_argument("--check", action="store_true", help="不加载模型，仅校验数据/攻防/指标")
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
