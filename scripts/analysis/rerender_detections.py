"""Re-render the three detection overlays from result.json (no model reload)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "attack"))
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

import art_mvxnet as artmod  # noqa: E402


def main(out_dir: str) -> int:
    root = Path(out_dir)
    for sample_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        result = json.loads((sample_dir / "result.json").read_text(encoding="utf-8"))
        sid = result["sample_id"]
        calib = ROOT / "data" / "kitti" / "training" / "calib" / f"{sid}.txt"
        img_hw = cv2.imread(str(sample_dir / "original_image.png")).shape[:2]
        l2i = artmod.lidar2img_matrix(calib, img_hw)
        for tag, name in (("clean", "original"), ("adversarial", "adversarial"), ("defended", "defended")):
            image = cv2.imread(str(sample_dir / f"{name}_image.png"))
            boxes = result["detections"][tag]["boxes"]
            shown = sum(1 for box in boxes if box["score"] >= 0.3)
            artmod.draw_boxes(
                image,
                l2i,
                boxes,
                sample_dir / f"{name}_detected.png",
                f"KITTI {sid} {tag}: {len(boxes)} boxes, {shown} with score>=0.3",
            )
        print(f"[rerender] {sid} ok", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
