"""Small ablation: how much of the joint drop comes from the image vs points."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "attack"))
sys.path.insert(0, str(ROOT))
import _mm_bootstrap  # noqa: F401
import numpy as np
import torch
import art_mvxnet as artmod
from scripts.attack.mvxnet_grad_attack import MVXNetScorer
import backend.experiment_core as core  # noqa: E402

KITTI = ROOT / "data" / "kitti"


def cls(conf):
    return int(np.argmax(conf)), float(np.max(conf))


def main():
    ids = ["000000", "000003", "000006"]
    scorer = MVXNetScorer(
        str(ROOT / "configs/multimodal/mvxnet_kitti_3class.py"),
        [str(ROOT / "checkpoints/mvxnet_fixed.pth")],
        device="cuda:0",
    )
    rows = []
    for sid in ids:
        s = artmod.load_sample(KITTI, sid)
        batch = artmod.prepare_batch(scorer, s["points"], s["image_bgr"], s["lidar2img"])
        c_conf, _ = artmod.class_scores(scorer.model, batch)
        c_cls, c_top = cls(c_conf)

        adv_ms, gnorm = artmod.art_image_pgd(scorer, batch, target_class=c_cls)
        adv_img = artmod.denormalise(adv_ms, s["image_bgr"].shape[:2])
        adv_pts, _ = core.fgsm_pointcloud(s["points"], 0.3, 0.22, 42)

        b_img = artmod.prepare_batch(scorer, s["points"], adv_img, s["lidar2img"])
        i_conf, _ = artmod.class_scores(scorer.model, b_img)
        b_pts = artmod.prepare_batch(scorer, adv_pts, s["image_bgr"], s["lidar2img"])
        p_conf, _ = artmod.class_scores(scorer.model, b_pts)
        b_joint = artmod.prepare_batch(scorer, adv_pts, adv_img, s["lidar2img"])
        j_conf, _ = artmod.class_scores(scorer.model, b_joint)

        row = {
            "sample": sid,
            "clean": round(c_top, 4),
            "image_only": round(float(np.max(i_conf)), 4),
            "point_only": round(float(np.max(p_conf)), 4),
            "joint": round(float(np.max(j_conf)), 4),
            "img_drop_pct": round((c_top - float(np.max(i_conf))) / c_top * 100, 2),
            "pt_drop_pct": round((c_top - float(np.max(p_conf))) / c_top * 100, 2),
            "joint_drop_pct": round((c_top - float(np.max(j_conf))) / c_top * 100, 2),
            "image_grad_norm": gnorm,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    (ROOT / "art_eval_kitti10" / "ablation.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
