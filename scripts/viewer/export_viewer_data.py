"""Export point clouds + detection boxes for the interactive 3D viewer.

Writes ``viewer_data/<sample_id>/`` with:

* ``meta.json``      -- sample info, per-stage detection boxes (from result.json)
* ``clean.bin``      -- Float32 xyz (x forward, y left, z up), subsampled
* ``adversarial.bin``
* ``defended.bin``

The clouds are regenerated with the same seeds/params as
``scripts/attack/run_art_experiment.py`` (per-point attack is seed 42, defence
is deterministic), so they match the JSON metrics without loading torch.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import backend.experiment_core as core  # noqa: E402

OUTPUTS = ROOT / "outputs" / "art_attack_defense_kitti_000000-000009"
KITTI = ROOT / "data" / "kitti"
DEST = ROOT / "viewer_data"
MAX_POINTS = 60000


def subsample(points: np.ndarray, seed: int, limit: int = MAX_POINTS) -> np.ndarray:
    if len(points) <= limit:
        return points
    rng = np.random.default_rng(seed)
    keep = rng.choice(len(points), size=limit, replace=False)
    return points[keep]


def main() -> int:
    samples = sorted(p.name for p in OUTPUTS.iterdir() if p.is_dir() and p.name.isdigit())
    DEST.mkdir(parents=True, exist_ok=True)
    index = []
    for sid in samples:
        result = json.loads((OUTPUTS / sid / "result.json").read_text(encoding="utf-8"))
        raw = np.fromfile(KITTI / "training" / "velodyne" / f"{sid}.bin", dtype=np.float32).reshape(-1, 4)
        clean = raw[:, :3]
        adv, pc_stats = core.fgsm_pointcloud(raw, 0.3, 0.22, 42)
        def_points, def_stats = core.defend_pointcloud(adv, k=20, std_ratio=1.0, radius=0.3, min_neighbors=10)

        sample_dir = DEST / sid
        sample_dir.mkdir(parents=True, exist_ok=True)
        counts = {}
        for name, cloud in (("clean", clean), ("adversarial", adv), ("defended", def_points)):
            shown = subsample(cloud, seed=42 + len(name))
            sample_dir.joinpath(f"{name}.bin").write_bytes(
                np.ascontiguousarray(shown[:, :3], dtype=np.float32).tobytes()
            )
            counts[name] = {"total": int(len(cloud)), "shown": int(len(shown))}

        meta = {
            "sample_id": sid,
            "gt_classes": result.get("gt_classes", []),
            "predictions": result.get("predictions", {}),
            "confidences": result.get("confidences", {}),
            "point_counts": counts,
            "detections": {
                stage: {
                    "count": result["detections"][stage]["count"],
                    "boxes": [
                        {
                            "class": box["class"],
                            "score": box["score"],
                            "center": box["center_xyz"],
                            "size": box["size_lwh"],
                            "yaw": box["yaw"],
                        }
                        for box in result["detections"][stage]["boxes"]
                    ],
                }
                for stage in ("clean", "adversarial", "defended")
            },
            "defense": result.get("defense", {}),
            "attack": result.get("attack", {}),
            "image": f"/outputs/{OUTPUTS.name}/{sid}/original_detected.png",
        }
        (sample_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        index.append({"sample_id": sid, "predictions": meta["predictions"], "counts": counts})
        print(f"[export] {sid} {counts}", flush=True)

    (DEST / "index.json").write_text(json.dumps({"samples": index}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[export] done -> {DEST}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
