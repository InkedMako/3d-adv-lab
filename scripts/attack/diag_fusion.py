"""Diagnose whether the image branch actually reaches the detection head."""
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from scripts.attack.mvxnet_grad_attack import MVXNetScorer, synthetic_sample  # noqa: E402

CONFIG = "configs/multimodal/mvxnet_kitti_3class.py"
CKPTS = ["checkpoints/mvxnet_fixed.pth", "checkpoints/mvxnet_correct.pth", "checkpoints/mvxnet.pth"]


def main() -> None:
    scorer = MVXNetScorer(CONFIG, CKPTS, device="cuda:0")
    print("checkpoint:", scorer.checkpoint)

    points, image, lidar2img = synthetic_sample()
    batch = scorer.prepare(points, image, lidar2img)
    metas = [ds.metainfo for ds in batch["data_samples"]]

    adv = batch["inputs"]["imgs"].detach().clone().requires_grad_(True)
    feats = scorer.model.extract_img_feat(adv, metas)
    print("img_feat norms:", [round(float(f.norm()), 4) for f in feats])
    g = torch.autograd.grad(feats[0].sum(), adv)[0]
    print("backbone grad norm:", float(g.norm()))

    fusion = scorer.model.pts_voxel_encoder.fusion_layer
    print("fusion layer:", type(fusion).__name__)
    for name, param in fusion.named_parameters():
        print(f"  {name}: norm={float(param.norm()):.6f} shape={tuple(param.shape)}")

    # score sensitivity: random image vs black image vs mean image
    for label, img in (
        ("random", image),
        ("black", np.zeros_like(image)),
        ("white", np.full_like(image, 255)),
    ):
        b = scorer.prepare(points, img, lidar2img)
        print(f"clean_top1[{label}] = {scorer.top1(b):.6f}")

    # does the score depend on the point cloud at all?
    shifted = points.copy()
    shifted[:, 0] += 3.0
    print(f"clean_top1[points shifted +3m in x] = {scorer.top1(scorer.prepare(shifted, image, lidar2img)):.6f}")


if __name__ == "__main__":
    main()
