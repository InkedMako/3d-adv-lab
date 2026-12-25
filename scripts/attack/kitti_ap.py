"""KITTI validation on raw training labels, using MMDetection3D's evaluator."""
from unittest.mock import patch

import numpy as np

CLASSES = ["Car", "Pedestrian", "Cyclist"]
LEVELS = ["easy", "moderate", "hard"]


def read_labels(path):
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    if any(len(row) < 15 for row in rows):
        raise ValueError(f"Invalid KITTI annotation: {path}")
    values = np.asarray([row[1:15] for row in rows], dtype=float).reshape(-1, 14)
    return dict(name=np.array([row[0] for row in rows], dtype=str),
                truncated=values[:, 0], occluded=values[:, 1].astype(int),
                alpha=values[:, 2], bbox=values[:, 3:7],
                dimensions=values[:, [9, 7, 8]],  # h,w,l -> l,h,w
                location=values[:, 10:13], rotation_y=values[:, 13])


def bev_iou(boxes, queries, criterion=-1):
    """MMCV CPU uses the same clockwise convention as KITTI rotate_iou."""
    import torch
    from mmcv.ops import box_iou_rotated

    if not len(boxes) or not len(queries):
        return np.zeros((len(boxes), len(queries)), dtype=np.float32)
    a, b = [torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)) for x in (boxes, queries)]
    iou = box_iou_rotated(a, b, clockwise=True).numpy()
    if criterion == -1:
        return iou
    if criterion != 2:
        raise ValueError(criterion)
    areas = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None, :]
    return iou * areas.numpy() / (1 + iou)


def iou_3d(boxes, queries, criterion=-1):
    from mmdet3d.evaluation.functional.kitti_utils.eval import d3_box_overlap_kernel
    cols = [0, 2, 3, 5, 6]
    overlap = bev_iou(boxes[:, cols], queries[:, cols], 2)
    d3_box_overlap_kernel(boxes, queries, overlap, criterion)
    return overlap


def score(gt, predictions):
    from mmdet3d.evaluation.functional.kitti_utils import eval as evaluator
    # Numba CUDA needs a separate CUDA toolkit. Only replace its IoU backend
    # inside this isolated experiment process. Keep KITTI matching and AP intact.
    with patch.object(evaluator, "bev_box_overlap", bev_iou), patch.object(evaluator, "d3_box_overlap", iou_3d):
        _, metrics = evaluator.kitti_eval(gt, predictions, CLASSES, ["bbox", "bev", "3d"])
    return {key: float(value) for key, value in metrics.items()}


def evaluate_dataset(root, frames, names):
    from mmdet3d.evaluation.metrics import KittiMetric
    from mmdet3d.evaluation.functional.kitti_utils.eval import clean_data
    from art_mvxnet import _parse_calib

    metric = KittiMetric(ann_file="", pcd_limit_range=[0, -40, -3, 70.4, 40, 1])
    metric.data_infos = []
    gt = []
    for sid, shape, _ in frames:
        gt.append(read_labels(root / "label_2" / f"{sid}.txt"))
        calib = _parse_calib(root / "calib" / f"{sid}.txt")
        rect = np.eye(4)
        rect[:3, :3] = np.reshape(calib["R0_rect"], (3, 3))
        tr = np.eye(4)
        tr[:3] = np.reshape(calib["Tr_velo_to_cam"], (3, 4))
        camera = dict(height=shape[0], width=shape[1], lidar2cam=rect @ tr,
                      cam2img=np.reshape(calib["P2"], (3, 4)))
        metric.data_infos.append(dict(sample_idx=int(sid), images={"CAM2": camera}))
    empty = dict(name=[], bbox=[])
    counts = {name: {level: sum(clean_data(g, empty, c, d)[0] for g in gt)
                     for d, level in enumerate(LEVELS)} for c, name in enumerate(CLASSES)}
    stages = {}
    for stage in frames[0][2]:
        preds = metric.bbox2result_kitti([frame[2][stage] for frame in frames],
                                         list(range(len(gt))), list(names))
        stages[stage] = score(gt, preds)
    return dict(evaluator="MMDetection3D kitti_eval / MMCV CPU rotated IoU", split="training subset",
                samples=[frame[0] for frame in frames], valid_gt=counts, stages=stages,
                low_support=any(n < 41 for group in counts.values() for n in group.values()))
