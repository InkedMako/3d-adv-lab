# 实验报告复现说明

> 对应报告：`docs_summary/experiment_report.pdf`（2026-06-28，13 页）
> 对应样本：KITTI `000013`，模型 MVXNet（`configs/multimodal/mvxnet_kitti_3class.py`）
> 对应代码：`backend/experiment_core.py` + `scripts/run_experiment.py`

本文件说明如何从当前代码复现报告 §4 的数字，并列出报告文本与实现之间的已知差异。
所有参数集中在 `backend/experiment_core.py` 的常量中，平台后端与命令行入口共用，
不再各自复制一份实现。

## 1. 报告数字与代码的一致性

| 项目 | 报告值 | 代码/复算值 | 断言位置 |
|------|--------|-------------|----------|
| 原始点云 | 125,110 点 | 125,110 | `tests/test_report_contract.py::test_report_sample_exists` |
| 点云扰动 | 27,524 点（22%），平均位移 0.066 | 27,524，0.066000 | `test_report_pointcloud_attack` |
| 攻击后置信度（Car） | 0.5780 | 0.5779761 | `test_report_metrics` / 已存 `result.json` |
| 防御后置信度（Car） | 0.8165 | 0.8165395 | 同上 |
| 置信度下降 | 36.1% | 36.1091% | `test_report_metrics` |
| 防御恢复率 (def-adv)/(clean-adv) | 73.0% | 73.0325% | `test_report_metrics` |
| 完整防御率 def/clean | 90.3% | 90.2623% | `test_report_metrics` |
| SOR 移除 | 7.01% | 8,772 点（7.01%） | `test_report_defense_removal` |
| 半径滤波移除 | 2.99% | 3,479 点（2.99%） | `test_report_defense_removal` |
| 合计移除 | 12,251（9.79%），剩余 112,859 | 12,251（9.7922%），112,859 | `test_report_defense_removal` |
| 攻击参数 | 点云 FGSM ε=0.3 / 22%；图像 PGD ε=0.05 / 10 步 / α=0.01 | 同 | `ATTACK_POINTCLOUD` / `ATTACK_IMAGE` |
| 防御参数 | SOR k=20、半径 0.3m/10、高斯 5×5 σ=1.0 | 同 | `DEFENSE_POINTCLOUD` / `DEFENSE_IMAGE` |

## 2. 环境

| 组件 | 版本 |
|------|------|
| Python | 3.10 |
| torch | 2.5.1+cu121（本机实测） / requirements 中为 2.11.0+cu130 |
| mmcv | 2.1.0 |
| mmengine | 0.10.7 |
| mmdet | 3.2.0 |
| mmdet3d | 1.4.0 |
| 权重 | `checkpoints/mvxnet_fixed.pth`（139 MB，`fix_mvxnet_weights.py` 修正 conv_input 形状） |

`--check` 模式只需要 numpy / scipy / PIL，不加载模型，适合在没有 GPU 或 mmcv 缺失的
机器上验证数据与指标口径。

## 3. 运行

```bash
# 完整实验（真实推理；产物写入 outputs/<sample>_report_<时间戳>/）
python scripts/run_experiment.py --sample 000013

# 只复算数据、攻击、防御、指标（无模型）
python scripts/run_experiment.py --sample 000013 --check

# 单独跑三种设置
python scripts/run_experiment.py --sample 000013 --setting pointcloud
python scripts/run_experiment.py --sample 000013 --setting image
python scripts/run_experiment.py --sample 000013 --setting joint

# 自定义 checkpoint / 设备 / 输出目录
python scripts/run_experiment.py --sample 000013 --checkpoint checkpoints/mvxnet_fixed.pth --device cuda
```

后端（`python backend/app.py`）的 `/api/experiment/run` 走同一套 `experiment_core`
函数，结果 schema 与命令行产物一致，并额外写 `report.json`；图形界面触发时也会
保存 `clean.npy` / `adversarial.npy` / `defended.npy`、三态图像与 BEV、
`comparison_3d.png`、`comparison_2d_xy.png`、`results_comparison.png`。

### 产物清单（开题报告 §3.2 要求）

```
outputs/000013_report_<时间戳>/
├── clean.npy / adversarial.npy / defended.npy
├── original_image.png / attacked_image.png / defended_image.png
├── original_bev.png / attacked_bev.png / defended_bev.png
├── comparison_3d.png / comparison_2d_xy.png / results_comparison.png
├── result.json          # 与报告同构的完整记录
├── report.json          # task/n_samples/attack/defense/metrics/validation/artifacts/env
└── experiment_log.txt
```

### `--check` 模式实测（2026-11-05，系统 Python 3.11 + numpy/scipy）

```
点云扰动: 27524 / 125110, mean|Δ|=0.066000
图像 PGD: max|Δ|=0.050000
SOR 移除 8772, 半径移除 3479, 剩余 112859 (9.7922%)
指标: drop_ratio 36.1044%, recovery_ratio 73.0251%, defense_recovery_of_original 90.2609%
validation: attack_success=True, defense_success=True, pred_diff_clean_adv=False
```

## 4. 已知差异与口径说明

1. **SOR 的 `std_ratio`：报告 §3.3 文本写 2.0，但 §4 的 12,251/9.79% 只在 1.0 下成立。**
   用 000013 实测：σ=2.0 → SOR 移除 3,453、合计 9,281（7.42%）；σ=1.0 → SOR 移除
   8,772、合计 12,251（9.79%）。因此 `DEFENSE_POINTCLOUD["std_ratio"]` 取 **1.0**
   （复现 §4 数字），同时把报告值保留为 `SOR_STD_RATIO_DOCUMENTED = 2.0`，写入
   `result.json` 的 `defense.std_ratio_documented`，供报告修订时对照。
2. **图像 PGD 是随机方向迭代，不是真实梯度。** 报告 §4.5 已如实说明；核心函数
   `pgd_image(..., grad_fn=None)` 复现报告数字，传入 `grad_fn` 则走真实梯度
   （真梯度基线见 `scripts/attack/mvxnet_grad_attack.py`）。
3. **单样本结论。** 报告只跑 000013，`attack_success`/`defense_success` 是单样本判定，
   不能当作数据集级成功率。
4. **耗时口径。** 报告 §4.4 的 `model_init=114.18s` 来自进程内常驻模型；当前后端
   每次推理起子进程，模型随推理重建，因此 `timing.model_init` 记为 0，模型加载并
   入 `inference`。复现耗时对比时请看 `timing.inference`。
5. **仿真回退。** 真实推理失败（缺 mmcv/mmengine、无 GPU、calib 缺失）时后端回退
   `simulate_predict`，结果 `mode="simulation"`，且 `warnings` 记录原因；该模式
   只用于界面演示，**不得引用为实验结论**。

## 5. 回归检查

```bash
python -m pytest tests/test_report_contract.py -q   # 8 passed
```

改动攻击/防御参数、修改 SOR 实现或替换权重后，这组断言会立即失败，从而避免
"报告写一套、代码跑另一套"的历史问题再次出现。
