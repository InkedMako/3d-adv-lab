"""Evaluate real-gradient (and query-based) attacks on MVXNet over N KITTI samples.

Arms
----
1. ``clean``      – untouched sample
2. ``pc_noise``   – LiDAR Gaussian jitter + random dropout (the platform's old baseline)
3. ``img_fgsm``   – single-step L∞ gradient attack on the camera branch
4. ``img_pgd``    – 10-step L∞ PGD gradient attack on the camera branch
5. ``joint``      – img_pgd combined with pc_noise

Every number is produced by a forward pass through the real detector; the gradient
arms additionally require a real backward pass (verified via ``grad_norm > 0``).

Usage
-----
    # real KITTI samples (needs data/kitti/training/{velodyne,image_2,calib})
    ./venv/bin/python scripts/run_gradient_attack_eval.py --num-samples 10

    # smoke test without KITTI (synthetic inputs, geometry-consistent)
    ./venv/bin/python scripts/run_gradient_attack_eval.py --synthetic --num-samples 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

from scripts.attack.mvxnet_grad_attack import (  # noqa: E402
    MVXNetScorer,
    synthetic_sample,
)

CONFIG = "configs/multimodal/mvxnet_kitti_3class.py"
CHECKPOINTS = [
    "checkpoints/mvxnet_fixed.pth",
    "checkpoints/mvxnet_correct.pth",
    "checkpoints/mvxnet.pth",
]
SCORE_FLOOR = 0.1


def load_calib(path: Path) -> np.ndarray:
    """Build the 4x4 LiDAR->image matrix from a KITTI calib file."""
    fields: dict[str, np.ndarray] = {}
    for line in path.read_text().splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        fields[key.strip()] = np.fromstring(value, sep=" ")
    p2 = fields["P2"].reshape(3, 4)
    r0 = np.eye(4)
    r0[:3, :3] = fields["R0_rect"].reshape(3, 3)
    tr = np.eye(4)
    tr[:3, :] = fields["Tr_velo_to_cam"].reshape(3, 4)
    lidar2img = np.eye(4)
    lidar2img[:3, :] = p2 @ r0 @ tr
    return lidar2img


def read_image(path: Path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img  # BGR, matching the config's bgr_to_rgb=False


def pc_noise(points: np.ndarray, sigma: float = 0.2, drop_ratio: float = 0.2, seed: int = 42) -> np.ndarray:
    """Baseline: coordinate jitter + random dropout (no gradients involved)."""
    rng = np.random.default_rng(seed)
    out = points.copy()
    out[:, :3] += rng.normal(0.0, sigma, size=out[:, :3].shape).astype(np.float32)
    keep = rng.random(out.shape[0]) >= drop_ratio
    return out[keep]


def success(score: float, clean: float) -> bool:
    return score < max(SCORE_FLOOR, 0.5 * clean)


def run_sample(scorer: MVXNetScorer, points, image, lidar2img, eps: float, steps: int, seed: int) -> dict:
    base = scorer.prepare(points, image, lidar2img)
    clean = scorer.top1(base)

    def score_with(imgs=None, pts=None) -> float:
        batch = dict(inputs=dict(base["inputs"]), data_samples=base["data_samples"])
        if imgs is not None:
            batch["inputs"]["imgs"] = imgs
        if pts is not None:
            batch = scorer.prepare(pts, image, lidar2img)
            if imgs is not None:
                batch["inputs"]["imgs"] = imgs
        return float(scorer.scores(batch, keep_graph=False)[0])

    t0 = time.time()
    adv_fgsm, grad_fgsm = scorer.attack_image_fgsm(base, eps_pixel=eps)
    s_fgsm = score_with(imgs=adv_fgsm)

    adv_pgd, grad_pgd = scorer.attack_image_pgd(
        base, eps_pixel=eps, alpha_pixel=max(eps / steps, 0.5), steps=steps
    )
    s_pgd = score_with(imgs=adv_pgd)

    pts_noisy = pc_noise(points, seed=seed)
    b_noise = scorer.prepare(pts_noisy, image, lidar2img)
    s_noise = float(scorer.scores(b_noise, keep_graph=False)[0])

    b_joint = scorer.prepare(pts_noisy, image, lidar2img)
    s_joint = float(scorer.scores(dict(inputs={**b_joint["inputs"], "imgs": adv_pgd}, data_samples=b_joint["data_samples"]), keep_graph=False)[0])

    return {
        "clean": clean,
        "pc_noise": s_noise,
        "img_fgsm": s_fgsm,
        "img_pgd": s_pgd,
        "joint": s_joint,
        "grad_norm_fgsm": grad_fgsm,
        "grad_norm_pgd": grad_pgd,
        "attacked_points": int(len(pts_noisy)),
        "seconds": round(time.time() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/kitti")
    parser.add_argument("--split", default="training")
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--start", type=int, default=0, help="first sample index")
    parser.add_argument("--synthetic", action="store_true", help="no KITTI needed")
    parser.add_argument("--eps", type=float, default=8.0, help="L∞ budget in 0-255 units")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    root = Path(args.data_root) / args.split
    velodyne_dir, image_dir, calib_dir = root / "velodyne", root / "image_2", root / "calib"

    if args.synthetic:
        sample_ids = [f"{args.start + i:06d}" for i in range(args.num_samples)]
    else:
        if not velodyne_dir.exists():
            raise SystemExit(f"KITTI not found at {velodyne_dir}. Use --synthetic for a smoke test.")
        sample_ids = sorted(p.stem for p in velodyne_dir.glob("*.bin"))[args.start:args.start + args.num_samples]

    scorer = MVXNetScorer(CONFIG, CHECKPOINTS, device=args.device)
    print(f"[info] checkpoint={scorer.checkpoint} samples={len(sample_ids)}", flush=True)

    rows = []
    for i, sid in enumerate(sample_ids):
        if args.synthetic:
            points, image, lidar2img = synthetic_sample(seed=args.start + i)
        else:
            points = np.fromfile(velodyne_dir / f"{sid}.bin", dtype=np.float32).reshape(-1, 4)
            image = read_image(image_dir / f"{sid}.png")
            lidar2img = load_calib(calib_dir / f"{sid}.txt")

        row = run_sample(scorer, points, image, lidar2img, args.eps, args.steps, seed=args.start + i)
        row["sample_id"] = sid
        row["success"] = {arm: success(row[arm], row["clean"]) for arm in ("pc_noise", "img_fgsm", "img_pgd", "joint")}
        rows.append(row)
        print(
            f"[{i + 1}/{len(sample_ids)}] {sid}: clean={row['clean']:.4f} "
            f"fgsm={row['img_fgsm']:.4f} pgd={row['img_pgd']:.4f} joint={row['joint']:.4f} "
            f"grad={row['grad_norm_pgd']:.2e}",
            flush=True,
        )

    arms = ("pc_noise", "img_fgsm", "img_pgd", "joint")
    summary = {}
    for arm in ("clean",) + arms:
        vals = np.array([r[arm] for r in rows], dtype=float)
        summary[arm] = {
            "mean_score": round(float(vals.mean()), 6),
            "mean_drop": round(float(np.mean([r["clean"] - r[arm] for r in rows])), 6),
            "mean_drop_pct": round(float(np.mean([(r["clean"] - r[arm]) / max(r["clean"], 1e-9) for r in rows]) * 100), 2),
        }
    for arm in arms:
        summary[arm]["asr_pct"] = round(float(np.mean([r["success"][arm] for r in rows]) * 100), 2)

    summary["gradient_is_real"] = bool(np.mean([r["grad_norm_pgd"] for r in rows]) > 0)
    report = {
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "synthetic" if args.synthetic else "kitti",
        "config": CONFIG,
        "checkpoint": scorer.checkpoint,
        "device": str(scorer.device),
        "params": {"eps_pixel": args.eps, "pgd_steps": args.steps, "score_floor": SCORE_FLOOR},
        "samples": len(rows),
        "summary": summary,
        "rows": rows,
    }

    out_dir = Path(args.out) if args.out else Path("outputs") / f"grad_eval_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        f"# 真实梯度攻击评估（{report['mode']}）",
        "",
        f"- 时间：{report['created']}",
        f"- checkpoint：`{scorer.checkpoint}`",
        f"- 样本数：{report['samples']}",
        f"- 参数：L∞ ε={args.eps}/255，PGD steps={args.steps}",
        "",
        "| 攻击臂 | 平均 top-1 置信度 | 平均下降 | 平均下降率 | 攻击成功率 |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| clean | {summary['clean']['mean_score']:.4f} | - | - | - |",
    ]
    for arm in arms:
        s = summary[arm]
        md.append(f"| {arm} | {s['mean_score']:.4f} | {s['mean_drop']:.4f} | {s['mean_drop_pct']:.1f}% | {s['asr_pct']:.0f}% |")
    md.append("")
    md.append(f"梯度是否非零：**{summary['gradient_is_real']}**")
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[done] {out_dir}")


if __name__ == "__main__":
    main()
