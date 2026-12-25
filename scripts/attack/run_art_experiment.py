"""Run an ART-based attack experiment on the first N KITTI samples.

Pipeline per sample (all on the real MMDetection3D MVXNet detector):

1. clean inference (3-class Anchor3DHead scores, no NMS);
2. ART ``ProjectedGradientDescent`` on the camera branch (L-inf, eps=0.05*255);
3. random FGSM-style perturbation on 22% of the LiDAR points (documented
   platform protocol, see ``backend/experiment_core.py``);
4. joint = 2 + 3;
5. defence: SOR(k=20, std=1.0) + radius(0.3 m, 10) on points, Gaussian(5x5,
   sigma=1.0) on the image;
6. metrics follow the report: attack success if the class changes or the
   confidence drops by more than 30%, defence success if the class returns to
   the clean one and at least 90% of the original confidence is recovered.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import _mm_bootstrap  # noqa: F401
import numpy as np

import art_mvxnet as artmod
from scripts.attack.mvxnet_grad_attack import MVXNetScorer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import backend.experiment_core as core  # noqa: E402


def sample_ids(kitti_dir: Path, limit: int) -> list[str]:
    files = sorted((kitti_dir / "training" / "velodyne").glob("*.bin"))
    return [p.stem for p in files[:limit]]


def evaluate(scorer, sample: dict, args, out_dir: Path, predictions) -> dict:
    import cv2

    sid = sample["sample_id"]
    points = sample["points"]
    image_bgr = sample["image_bgr"]
    l2i = sample["lidar2img"]

    t_start = time.perf_counter()
    batch = artmod.prepare_batch(scorer, points, image_bgr, l2i)
    clean_conf, _ = artmod.class_scores(scorer.model, batch)
    clean_cls = int(clean_conf.argmax())
    clean_boxes = artmod.detect_boxes(scorer.model, batch, predictions=predictions, stage="clean")

    t_art = time.perf_counter()
    adv_modelspace, grad_norm = artmod.art_image_pgd(
        scorer,
        batch,
        target_class=clean_cls,
        eps_pixel=args.eps_pixel,
        step_pixel=args.step_pixel,
        steps=args.steps,
    )
    t_art = time.perf_counter() - t_art
    adv_image = artmod.denormalise(adv_modelspace, image_bgr.shape[:2])

    adv_points, pc_stats = core.fgsm_pointcloud(points, args.pc_eps, args.pc_ratio, args.seed)

    batch_adv = artmod.prepare_batch(scorer, adv_points, adv_image, l2i)
    adv_conf, _ = artmod.class_scores(scorer.model, batch_adv)
    adv_cls = int(adv_conf.argmax())
    adv_boxes = artmod.detect_boxes(scorer.model, batch_adv, predictions=predictions, stage="adversarial")

    params = dict(k=args.sor_k, std_ratio=args.sor_std, radius=args.radius, min_neighbors=args.min_neighbors)
    base_points, base_stats = core.defend_pointcloud(adv_points, **params)
    def_image = core.gaussian_blur_img(adv_image, kernel_size=args.kernel_size, sigma=args.sigma)
    batch_base = artmod.prepare_batch(scorer, base_points, def_image, l2i)
    base_conf, _ = artmod.class_scores(scorer.model, batch_base)
    base_cls = int(base_conf.argmax())
    artmod.detect_boxes(scorer.model, batch_base, predictions=predictions, stage="baseline")
    def_points, def_stats = core.defend_scan(adv_points, **params)
    batch_def = artmod.prepare_batch(scorer, def_points, def_image, l2i)
    def_conf, _ = artmod.class_scores(scorer.model, batch_def)
    def_cls = int(def_conf.argmax())
    def_boxes = artmod.detect_boxes(scorer.model, batch_def, predictions=predictions, stage="defended")

    sc = core.compute_metrics(
        clean_conf=float(clean_conf[clean_cls]),
        adv_conf=float(adv_conf[adv_cls]),
        def_conf=float(def_conf[def_cls]),
        clean_pred=artmod.CLASS_NAMES[clean_cls],
        adv_pred=artmod.CLASS_NAMES[adv_cls],
        def_pred=artmod.CLASS_NAMES[def_cls],
        point_counts={
            "clean": int(len(points)),
            "adversarial": int(len(adv_points)),
            "defended": int(len(def_points)),
            "sor_removed": int(def_stats["sor_removed"]),
            "radius_removed": int(def_stats["radius_removed"]),
        },
    )
    metrics, validation = sc["metrics"], sc["validation"]
    elapsed = time.perf_counter() - t_start

    sample_dir = out_dir / sid
    sample_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name, img in (("original_image", image_bgr), ("adversarial_image", adv_image), ("defended_image", def_image)):
        path = sample_dir / f"{name}.png"
        cv2.imwrite(str(path), img)
        artifacts[name] = str(path.relative_to(out_dir.parent))

    # Use a fixed KITTI extent so the three views are directly comparable.
    for name, cloud in (("original", points), ("adversarial", adv_points), ("defended", def_points)):
        x, y = cloud[:, 0], cloud[:, 1]
        valid = (x >= 0) & (x < 70.4) & (y >= -40) & (y < 40)
        canvas = np.full((704, 800, 3), (26, 10, 10), dtype=np.uint8)
        rows = 703 - (x[valid] * 10).astype(int).clip(0, 703)
        cols = 799 - ((y[valid] + 40) * 10).astype(int).clip(0, 799)
        canvas[rows, cols] = (255, 217, 0)
        path = sample_dir / f"{name}_bev.png"
        if not cv2.imwrite(str(path), canvas):
            raise OSError(path)
        artifacts[f"{name}_bev"] = str(path.relative_to(out_dir.parent))

    pc_png = sample_dir / "pointcloud_3d.png"
    artmod.save_pointcloud_3d(
        points,
        adv_points,
        def_points,
        pc_png,
        f"KITTI {sid} 点云三态三维投影（攻击 = ART 图像 PGD + 点云随机 FGSM）",
    )
    artifacts["pointcloud_3d"] = str(pc_png.relative_to(out_dir.parent))

    for name, img, boxes, tag in (
        ("original_detected", image_bgr, clean_boxes, "clean"),
        ("adversarial_detected", adv_image, adv_boxes, "adversarial"),
        ("defended_detected", def_image, def_boxes, "defended"),
    ):
        det_png = sample_dir / f"{name}.png"
        shown = sum(1 for box in boxes if box["score"] >= 0.3)
        artmod.draw_boxes(
            img, l2i, boxes, det_png,
            f"KITTI {sid} {tag}: {len(boxes)} boxes, {shown} with score>=0.3",
        )
        artifacts[name] = str(det_png.relative_to(out_dir.parent))

    return {
        "sample_id": sid,
        "gt_classes": sample["gt_classes"],
        "attack": {
            "image": {
                "library": "ART",
                "method": "ProjectedGradientDescent",
                "eps_pixel": args.eps_pixel,
                "eps_step_pixel": args.step_pixel,
                "steps": args.steps,
                "norm": "inf",
                "target_class": clean_cls,
                "grad_norm": grad_norm,
                "seconds": round(t_art, 3),
            },
            "pointcloud": {
                "library": "platform-random",
                "method": "FGSM (random sign)",
                "epsilon": args.pc_eps,
                "perturb_ratio": args.pc_ratio,
                **pc_stats,
            },
        },
        "baseline": {
            "method": "SOR+radius+Gaussian", "confidence": float(base_conf[base_cls]),
            "prediction": artmod.CLASS_NAMES[base_cls], **base_stats,
            "success": core.compute_metrics(float(clean_conf[clean_cls]), float(adv_conf[adv_cls]),
                float(base_conf[base_cls]), artmod.CLASS_NAMES[clean_cls], artmod.CLASS_NAMES[adv_cls],
                artmod.CLASS_NAMES[base_cls])["validation"]["defense_success"],
        },
        "seed": args.seed,
        "defense": {
            "image": {"method": "Gaussian", "kernel_size": args.kernel_size, "sigma": args.sigma},
            "pointcloud": {"method": "scan-adaptive", "k": args.sor_k, "std_ratio": args.sor_std,
                           "radius": args.radius, "min_neighbors": args.min_neighbors, **def_stats},
        },
        "confidences": {
            "clean": [round(float(v), 6) for v in clean_conf],
            "adversarial": [round(float(v), 6) for v in adv_conf],
            "defended": [round(float(v), 6) for v in def_conf],
        },
        "predictions": {
            "clean": artmod.CLASS_NAMES[clean_cls],
            "adversarial": artmod.CLASS_NAMES[adv_cls],
            "defended": artmod.CLASS_NAMES[def_cls],
        },
        "detections": {
            "note": "pred_instances_3d after test-time post-processing (score_thr + NMS), LiDAR box = x,y,z,l,w,h,yaw",
            "clean": {"count": len(clean_boxes), "boxes": clean_boxes[:10]},
            "adversarial": {"count": len(adv_boxes), "boxes": adv_boxes[:10]},
            "defended": {"count": len(def_boxes), "boxes": def_boxes[:10]},
        },
        "metrics": metrics,
        "validation": validation,
        "seconds": round(elapsed, 3),
        "art_version": _art_version(),
        "artifacts": artifacts,
    }


def _art_version() -> str:
    try:
        import art

        return getattr(art, "__version__", "unknown")
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--samples", nargs="*", default=None)
    parser.add_argument("--kitti", default=str(ROOT / "data" / "kitti"))
    parser.add_argument("--out", default=str(ROOT / "art_eval_kitti10"))
    parser.add_argument("--config", default=str(ROOT / "configs" / "multimodal" / "mvxnet_kitti_3class.py"))
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "mvxnet_fixed.pth"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--eps-pixel", type=float, default=12.75)
    parser.add_argument("--step-pixel", type=float, default=2.55)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--pc-eps", type=float, default=0.3)
    parser.add_argument("--pc-ratio", type=float, default=0.22)
    parser.add_argument("--sor-k", type=int, default=20)
    parser.add_argument("--sor-std", type=float, default=1.0)
    parser.add_argument("--radius", type=float, default=0.3)
    parser.add_argument("--min-neighbors", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--sigma", type=float, default=1.0)
    args = parser.parse_args()

    kitti_dir = Path(args.kitti)
    ids = args.samples or sample_ids(kitti_dir, args.limit)
    if not ids or len(set(ids)) != len(ids):
        parser.error("Expected distinct KITTI sample IDs")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[art] samples={ids} out={out_dir}", flush=True)
    t0 = time.perf_counter()
    scorer = MVXNetScorer(args.config, [args.checkpoint], device=args.device)
    print(f"[art] model ready in {time.perf_counter() - t0:.1f}s ({scorer.checkpoint})", flush=True)

    frames = []
    results = []
    for sid in ids:
        t = time.perf_counter()
        try:
            sample = artmod.load_sample(kitti_dir, sid)
            predictions = {}
            result = evaluate(scorer, sample, args, out_dir, predictions)
            clean_conf = max(result["confidences"]["clean"])
            print(
                f"[art] {sid} gt={sample['gt_classes']} clean={result['predictions']['clean']}"
                f" {clean_conf:.4f}"
                f" adv={result['predictions']['adversarial']} def={result['predictions']['defended']}"
                f" drop={result['metrics']['confidence_drop_ratio']:.2f}%"
                f" attack={result['validation']['attack_success']}"
                f" defense={result['validation']['defense_success']}"
                f" {time.perf_counter() - t:.1f}s",
                flush=True,
            )
            artmod.save_json(out_dir / sid / "result.json", result)
            frames.append((sid, sample["image_bgr"].shape[:2], predictions))
            results.append(result)
        except Exception as exc:  # noqa: BLE001
            print(f"[art] {sid} FAILED: {type(exc).__name__}: {exc}", flush=True)
            results.append({"sample_id": sid, "error": f"{type(exc).__name__}: {exc}"})

    ok = [r for r in results if "error" not in r]
    summary = {
        "task": "ART + MMDetection3D MVXNet attack/defence",
        "library": {"art": _art_version(), "mmdet3d": _mmdet3d_version()},
        "n_samples": len(ok),
        "sample_range": f"{ids[0]}-{ids[-1]}" if ids else "",
        "samples": [r["sample_id"] for r in ok],
        "attack": {
            "image": {"library": "ART", "method": "ProjectedGradientDescent", "eps_pixel": args.eps_pixel,
                      "eps_step_pixel": args.step_pixel, "steps": args.steps},
            "pointcloud": {"library": "platform-random", "method": "FGSM (random sign)",
                           "epsilon": args.pc_eps, "perturb_ratio": args.pc_ratio},
        },
        "defense": {"method": "scan-adaptive", "k": args.sor_k, "std_ratio": args.sor_std, "radius": args.radius,
                    "min_neighbors": args.min_neighbors, "kernel_size": args.kernel_size, "sigma": args.sigma},
        "seed": args.seed,
        "results": [
            {
                "sample_id": r["sample_id"],
                "gt_classes": r["gt_classes"],
                "clean": r["predictions"]["clean"],
                "adversarial": r["predictions"]["adversarial"],
                "defended": r["predictions"]["defended"],
                "clean_conf": round(max(r["confidences"]["clean"]), 6),
                "adv_conf": round(max(r["confidences"]["adversarial"]), 6),
                "def_conf": round(max(r["confidences"]["defended"]), 6),
                "confidence_drop_ratio": round(r["metrics"]["confidence_drop_ratio"], 4),
                "defense_recovery_of_original": round(r["metrics"]["defense_recovery_of_original"], 4),
                "metadata": {
                    "detections": {k: r["detections"][k]["count"] for k in ("clean", "adversarial", "defended")},
                    "top1": {k: (r["detections"][k]["boxes"][0]["class"] + " " + format(r["detections"][k]["boxes"][0]["score"], ".4f")) if r["detections"][k]["boxes"] else "none" for k in ("clean", "adversarial", "defended")},
                },
                "attack_success": r["validation"]["attack_success"],
                "defense_success": r["validation"]["defense_success"],
                "point_removal_ratio": round(r["metrics"]["point_removal_ratio"], 4),
                "image_grad_norm": r["attack"]["image"]["grad_norm"],
                "seconds": r["seconds"],
            }
            for r in ok
        ],
        "failures": [r for r in results if "error" in r],
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "art_used": True,
        "notes": [
            "Image branch: real ART PyTorch PGD on the MVXNet camera path.",
            "Point branch: random FGSM (ART has no point-cloud attack; mmdet3d voxelisation breaks autograd).",
            "Scores are Anchor3DHead per-class max sigmoid (no NMS), comparable with outputs/grad_eval_kitti10.",
        ],
    }
    total = {
        "clean_conf_mean": float(np.mean([max(r["confidences"]["clean"]) for r in ok])) if ok else 0.0,
        "adv_conf_mean": float(np.mean([max(r["confidences"]["adversarial"]) for r in ok])) if ok else 0.0,
        "def_conf_mean": float(np.mean([max(r["confidences"]["defended"]) for r in ok])) if ok else 0.0,
        "attack_success_rate": float(np.mean([r["validation"]["attack_success"] for r in ok])) if ok else 0.0,
        "defense_success_rate": float(np.mean([r["validation"]["defense_success"] for r in ok])) if ok else 0.0,
    }
    if ok:
        from kitti_ap import evaluate_dataset
        print("[art] KITTI AP evaluation", flush=True)
        summary["official_kitti_metric"] = evaluate_dataset(kitti_dir / "training", frames, artmod.CLASS_NAMES)
        total["baseline_conf_mean"] = float(np.mean([r["baseline"]["confidence"] for r in ok]))
        total["baseline_success_rate"] = float(np.mean([r["baseline"]["success"] for r in ok]))
    summary["aggregate"] = total
    artmod.save_json(out_dir / "report.json", summary)
    write_readme(out_dir, summary)
    print("[art] aggregate", json.dumps(total, ensure_ascii=False), flush=True)
    print(f"[art] done in {time.perf_counter() - t0:.1f}s -> {out_dir / 'report.json'}", flush=True)
    return 0 if ok and not summary["failures"] else 1


def _mmdet3d_version() -> str:
    try:
        import mmdet3d

        return getattr(mmdet3d, "__version__", "unknown")
    except Exception:  # noqa: BLE001
        return "unknown"


def write_readme(out_dir: Path, summary: dict) -> None:
    agg = summary["aggregate"]
    rows = "\n".join(
        "| {s} | {c} | {cc:.4f} | {a} | {ac:.4f} | {d} | {dc:.4f} | {drop:.2f}% | {rec:.2f}% | {ok} | {defok} |".format(
            s=r["sample_id"],
            c=r["clean"],
            cc=r["clean_conf"],
            a=r["adversarial"],
            ac=r["adv_conf"],
            d=r["defended"],
            dc=r["def_conf"],
            drop=r["confidence_drop_ratio"],
            rec=r["defense_recovery_of_original"],
            ok="✅" if r["attack_success"] else "❌",
            defok="✅" if r["defense_success"] else "❌",
        )
        for r in summary["results"]
    )
    rows_det = "\n".join(
        "| {s} | {cc} / {ct} | {ac} / {at} | {dc} / {dt} |".format(
            s=r["sample_id"],
            cc=r["metadata"]["detections"]["clean"],
            ct=r["metadata"]["top1"]["clean"],
            ac=r["metadata"]["detections"]["adversarial"],
            at=r["metadata"]["top1"]["adversarial"],
            dc=r["metadata"]["detections"]["defended"],
            dt=r["metadata"]["top1"]["defended"],
        )
        for r in summary["results"]
    )

    ap_table = ""
    if "official_kitti_metric" in summary:
        ap = summary["official_kitti_metric"]
        ap_table = "## KITTI 三类 mAP40（严格 IoU，%）\n\n|阶段|指标|Easy|Moderate|Hard|\n|---|---|---:|---:|---:|\n"
        for stage, metrics in ap["stages"].items():
            for kind in ("3D", "BEV", "2D"):
                values = [metrics[f"KITTI/Overall_{kind}_AP40_{level}"] for level in ("easy", "moderate", "hard")]
                ap_table += f"|{stage}|{kind}|" + "|".join(f"{v:.2f}" for v in values) + "|\n"
        if ap["low_support"]:
            ap_table += "\n部分难度或类别的有效标注少于 41 个，AP40 可能偏低或为 0。\n"
        ap_table += f"\n原防御平均置信度 {agg['baseline_conf_mean']:.4f}，成功率 {agg['baseline_success_rate']:.1%}。"
    d = summary["defense"]
    text = f"""# ART + MMDetection3D 攻击/防御实验（KITTI {summary['sample_range']}）

- 样本范围：**{summary['sample_range']}**（共 {summary['n_samples']} 组）
- 模型：MMDetection3D MVXNet（3 类：Pedestrian / Cyclist / Car），checkpoint `checkpoints/mvxnet_fixed.pth`
- 攻击：图像分支 = **ART {summary['library']['art']}** `ProjectedGradientDescent`（L∞，eps={summary['attack']['image']['eps_pixel']} px，
  step={summary['attack']['image']['eps_step_pixel']} px，{summary['attack']['image']['steps']} 步，真实梯度）；
  点云分支 = 随机 FGSM（ε={summary['attack']['pointcloud']['epsilon']}，{summary['attack']['pointcloud']['perturb_ratio']:.0%} 点）
- 防御：新方法使用扫描线修复与按距离调整的邻域滤波，基线使用点云 SOR(k={d['k']}, std={d['std_ratio']}) + 半径({d['radius']} m, {d['min_neighbors']})；图像高斯(核大小 {d['kernel_size']}, σ={d['sigma']})
- 判定：类别变化或置信度下降 >30% 判攻击成功；类别回到干净类且恢复 ≥90% 判防御成功

## 汇总

| 指标 | 数值 |
|------|------|
| 干净置信度均值 | {agg['clean_conf_mean']:.4f} |
| 攻击后置信度均值 | {agg['adv_conf_mean']:.4f} |
| 防御后置信度均值 | {agg['def_conf_mean']:.4f} |
| 攻击成功率 | {agg['attack_success_rate']:.0%} |
| 防御成功率 | {agg['defense_success_rate']:.0%} |

{ap_table}

## 逐样本

| 样本 | 干净类 | 干净置信度 | 攻击后类 | 攻击后置信度 | 防御后类 | 防御后置信度 | 下降 | 防御恢复率 | 攻击成功 | 防御成功 |
|------|--------|-----------|----------|-------------|---------|-------------|------|-----------|----------|----------|
{rows}

## 模型识别结果（检测框）

下表为三态**真实检测输出**的框数量与最高分框（`pred_instances_3d` 经过 test-time post-processing：score_thr + NMS，
LiDAR 框为 x,y,z,l,w,h,yaw）：

| 样本 | 原始：框数 / top-1 | 攻击后：框数 / top-1 | 防御后：框数 / top-1 |
|------|-------------------|---------------------|---------------------|
{rows_det}

每个样本另存 `original_detected.png` / `adversarial_detected.png` / `defended_detected.png`：
把 3D 框的 8 个角点用 `lidar2img` 投影回相机图像，按类别着色并标注类别 + 分数。

## 文件

每个样本目录（`<sample_id>/`）包含：

- `result.json`：参数、三态置信度、指标、耗时、产物路径、检测框（`detections`）
- `original_image.png` / `adversarial_image.png` / `defended_image.png`：相机三态
- `original_detected.png` / `adversarial_detected.png` / `defended_detected.png`：三态检测框叠加
- `pointcloud_3d.png`：点云**原始 / 攻击后 / 防御后**三维投影（三面板，X 前向 0–70.4 m，
  Y 左向 ±40 m，Z 高 −3–1 m，按高度着色，每面板最多显示 25000 点）

`report.json` 为汇总（含 `sample_range`），`ablation.json`（如有）为图像/点云单独贡献消融。

## 注意

1. ART 只接入了图像分支；点云分支是随机扰动（ART 无点云攻击，mmdet3d 体素化会切断 autograd）。
2. 分数为 Anchor3DHead 逐类最大 sigmoid，未做 NMS/框匹配，不是官方 KITTI AP。
3. 防御为输入预处理，防御成功与否见 report.json。
"""
    (out_dir / "README.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
