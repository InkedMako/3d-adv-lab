"""Plot the attack-arm summary produced by scripts/run_gradient_attack_eval.py."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ARMS = [
    ("clean", "Clean", "#4C78A8"),
    ("img_fgsm", "Image FGSM\n(real grad)", "#F58518"),
    ("img_pgd", "Image PGD\n(real grad)", "#E45756"),
    ("pc_noise", "Point noise\n+ dropout", "#72B7B2"),
    ("joint", "Joint\n(PGD+noise)", "#54A24B"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default="outputs/grad_eval_kitti10/report.json")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    data = json.loads(Path(args.report).read_text(encoding="utf-8"))
    summary = data["summary"]

    labels, values, colors = [], [], []
    for key, label, color in ARMS:
        if key not in summary:
            continue
        labels.append(label)
        values.append(summary[key]["mean_score"])
        colors.append(color)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    bars = ax.bar(range(len(values)), values, color=colors, width=0.62, edgecolor="black", linewidth=0.6)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=10)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("mean top-1 detection confidence")
    ax.set_ylim(0, 1.0)
    ax.set_title(
        f"MVXNet robustness to attack arms ({data['mode']}, n={data['samples']}, "
        f"L∞ ε={data['params']['eps_pixel']:.0f}/255, PGD {data['params']['pgd_steps']} steps)",
        fontsize=10,
    )
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    out = Path(args.out) if args.out else Path(args.report).parent / "summary_bar.png"
    fig.tight_layout()
    fig.savefig(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
