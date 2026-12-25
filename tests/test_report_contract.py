"""报告契约测试。

把 ``docs_summary/experiment_report.pdf`` 的关键数字固化为断言，防止以后
修改攻击/防御参数后报告与代码悄悄失配。

运行::

    python -m pytest tests/test_report_contract.py -q

这些断言只依赖 numpy/scipy/PIL，不需要安装 mmdet3d 或 GPU。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import experiment_core as core  # noqa: E402

KITTI = ROOT / "data" / "kitti"
REPORT_DIR = ROOT / "outputs" / "000013_real_20260628_112713"


@pytest.fixture(scope="module")
def sample():
    return core.load_kitti_sample(KITTI, core.REPORT_SAMPLE_ID)


@pytest.fixture(scope="module")
def attacked(sample):
    adv, stats = core.fgsm_pointcloud(
        sample["pc"],
        epsilon=core.ATTACK_POINTCLOUD["epsilon"],
        perturb_ratio=core.ATTACK_POINTCLOUD["perturb_ratio"],
        seed=core.SEED,
    )
    return adv, stats


@pytest.fixture(scope="module")
def defended(attacked):
    adv, _ = attacked
    return core.defend_pointcloud(
        adv,
        k=core.DEFENSE_POINTCLOUD["nb_neighbors"],
        std_ratio=core.DEFENSE_POINTCLOUD["std_ratio"],
        radius=core.DEFENSE_POINTCLOUD["radius"],
        min_neighbors=core.DEFENSE_POINTCLOUD["min_neighbors"],
    )


def test_report_sample_exists(sample):
    assert sample["sample_id"] == "000013"
    assert sample["pc"].shape == (125110, 4)
    assert sample["gt_classes"] == ["Car", "DontCare"]


def test_report_pointcloud_attack(attacked):
    _, stats = attacked
    # 报告 §3.2/§4.1: 125,110 点中 27,524 点（22%）被扰动，平均位移 0.066
    assert stats["total_points"] == 125110
    assert stats["perturbed_points"] == 27524
    assert stats["mean_abs_perturb"] == pytest.approx(0.066, abs=1e-6)


def test_report_defense_removal(defended):
    def_pc, removal = defended
    # 报告 §4.1/§4.3.3: SOR 7.01% + 半径 2.99% = 9.79%，剩余 112,859 点
    assert len(def_pc) == 112859
    assert removal["sor_removed"] == 8772
    assert removal["radius_removed"] == 3479
    assert removal["sor_removed"] + removal["radius_removed"] == 12251


def test_report_metrics():
    sc = core.compute_metrics(
        0.9046298,
        0.5779761,
        0.8165395,
        "Car",
        "Car",
        "Car",
        {"adversarial": 125110, "sor_removed": 8772, "radius_removed": 3479},
    )
    m = sc["metrics"]
    # 报告 §4.1: 下降 36.1%，恢复率 73.0%，完整防御率 90.3%，点云移除 9.79%
    assert m["confidence_drop_ratio"] == pytest.approx(36.11, abs=0.01)
    assert m["recovery_ratio"] == pytest.approx(73.03, abs=0.01)
    assert m["defense_recovery_of_original"] == pytest.approx(90.26, abs=0.01)
    assert m["point_removal_ratio"] == pytest.approx(9.79, abs=0.01)

    v = sc["validation"]
    assert v["attack_success"] is True
    assert v["defense_success"] is True
    assert v["pred_diff_clean_adv"] is False


def test_result_and_report_schema():
    result = core.build_result(
        "000013",
        ["Car", "DontCare"],
        {"clean": ("Car", 0.9), "adversarial": ("Car", 0.5), "defended": ("Car", 0.8)},
        {
            "clean": 10,
            "adversarial": 10,
            "defended": 9,
            "sor_removed": 1,
            "radius_removed": 0,
        },
        {"data_load": 0.1, "model_init": 0.0, "attack": 0.1, "defense": 0.1,
         "inference": 0.1, "visualization": 0.1, "total": 0.5},
    )
    for key in core.RESULT_REQUIRED_KEYS:
        assert key in result, f"result.json 缺少 {key}"
    assert result["mode"] == "real"
    assert result["point_counts"]["radius_removed"] == 0
    assert result["results"]["defended"]["confidence"] == 0.8

    report = core.build_report_json(
        result, {"clean_points": "clean.npy"}, env={"python": "test"}, n_samples=1
    )
    for key in (
        "task",
        "n_samples",
        "sample_id",
        "attack",
        "defense",
        "metrics",
        "validation",
        "point_counts",
        "artifacts",
        "env",
        "generated_at",
    ):
        assert key in report, f"report.json 缺少 {key}"
    assert report["n_samples"] == 1


def test_missing_sample_raises():
    with pytest.raises(core.DataError):
        core.load_kitti_sample(KITTI, "999999")


def test_pgd_epsilon_budget():
    rng = np.random.RandomState(0)
    img = rng.randint(0, 256, size=(32, 48, 3), dtype=np.uint8)
    adv, stats = core.pgd_image(
        img,
        epsilon=core.ATTACK_IMAGE["epsilon"],
        steps=core.ATTACK_IMAGE["steps"],
        step_size=core.ATTACK_IMAGE["step_size"],
    )
    diff = np.abs(adv.astype(np.int16) - img.astype(np.int16)).max() / 255.0
    assert diff <= core.ATTACK_IMAGE["epsilon"] + 1.1 / 255.0
    assert stats["max_perturb"] <= core.ATTACK_IMAGE["epsilon"] + 1e-6


def test_stored_report_result_matches_pdf():
    path = REPORT_DIR / "result.json"
    if not path.exists():
        pytest.skip("报告实验产物不在本机，跳过对照")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["results"]["clean"]["confidence"] == pytest.approx(0.9046298, abs=1e-6)
    assert data["results"]["adversarial"]["confidence"] == pytest.approx(0.5779761, abs=1e-6)
    assert data["results"]["defended"]["confidence"] == pytest.approx(0.8165395, abs=1e-6)
    assert data["point_counts"]["sor_removed"] == 12251
    assert data["point_counts"]["defended"] == 112859
