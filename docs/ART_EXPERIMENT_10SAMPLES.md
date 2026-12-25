# ART + MMDetection3D 前 10 组实验（KITTI 000000–000009）

> 结果目录：`outputs/art_attack_defense_kitti_000000-000009/`
> 样本范围：**KITTI training 前 10 组（000000–000009）**，文件夹名、`report.json.sample_range`、
> 目录内 `README.md` 均已标注。

## 1. 做了什么

把 **ART（Adversarial Robustness Toolbox 1.20.1）** 接到 **MMDetection3D（MVXNet，KITTI 三分类）**
真实检测器上，对前 10 组样本跑"干净推理 → 攻击 → 防御 → 再推理"，输出：

- 三态**真实检测框**（`pred_instances_3d`，经过 test-time post-processing：score_thr + NMS）：
  类别、分数、LiDAR 中心 xyz、尺寸 lwh、朝向 yaw，写进 `result.json.detections`；
- 三态**检测框叠加图**：3D 框 8 角点用 `lidar2img` 投影回相机图像；
- 三态**点云三维投影图**（原始 / 攻击后 / 防御后）。

```
outputs/art_attack_defense_kitti_000000-000009/     # 82 文件，48.4 MB
├── README.md / report.json
└── 000000 … 000009/
    ├── result.json            # 参数、三态置信度、检测框、指标、耗时
    ├── original_image.png / adversarial_image.png / defended_image.png
    ├── original_detected.png / adversarial_detected.png / defended_detected.png
    └── pointcloud_3d.png
```

## 2. 接入方式

| 分支 | 库 | 攻击 | 说明 |
|------|----|------|------|
| 图像 | **ART** | `PyTorchClassifier` + `ProjectedGradientDescent`（L∞） | 真实梯度：ResNet→FPN→PointFusion→SECOND→Anchor3DHead |
| 点云 | 平台随机扰动 | FGSM 式随机符号，ε=0.3、22% 点 | ART 无点云攻击；mmdet3d 体素化为 scatter 算子，切断 autograd |
| 联合 | 两者叠加 | — | 即"ART 图像 + 随机点云" |

实现：`scripts/attack/art_mvxnet.py`（检测器包装、ART PGD、检测框提取/投影绘制、三维投影）、
`scripts/attack/run_art_experiment.py`（批量流程、产物、汇总）、
`scripts/attack/_mm_bootstrap.py`（mmcv 2.1.0 路径 + yapf stub）。

参数：`eps=12.75`（0.05×255 px）、`eps_step=2.55`（0.01×255）、`max_iter=10`；
防御：点云 SOR(k=20, std=1.0) + 半径(0.3 m, 10)，图像高斯(5×5, σ=1.0)；
判定：置信度下降 >30% 判攻击成功；类别回到干净类且恢复 ≥90% 判防御成功。

## 3. 分类分数结果

| 样本 | 干净类 | 干净置信度 | 攻击后类 | 攻击后置信度 | 防御后类 | 防御后置信度 | 下降 | 防御恢复率 |
|------|--------|-----------|----------|-------------|---------|-------------|------|-----------|
| 000000 | Pedestrian | 0.8983 | Pedestrian | 0.1045 | Pedestrian | 0.1547 | 88.37% | 17.23% |
| 000001 | Car | 0.4678 | Car | 0.1814 | Car | 0.1243 | 61.23% | 26.57% |
| 000002 | Car | 0.6863 | Car | 0.1007 | Pedestrian | 0.1693 | 85.33% | 24.67% |
| 000003 | Car | 0.8398 | Pedestrian | 0.0761 | Car | 0.2541 | 90.94% | 30.25% |
| 000004 | Car | 0.8968 | Car | 0.4435 | Car | 0.6299 | 50.55% | 70.24% |
| 000005 | Pedestrian | 0.6526 | Pedestrian | 0.2184 | Pedestrian | 0.3135 | 66.54% | 48.04% |
| 000006 | Car | 0.9063 | Car | 0.4874 | Car | 0.7513 | 46.22% | 82.90% |
| 000007 | Car | 0.9133 | Cyclist | 0.4279 | Car | 0.6629 | 53.15% | 72.59% |
| 000008 | Car | 0.9369 | Car | 0.4861 | Cyclist | 0.5442 | 48.12% | 58.09% |
| 000009 | Car | 0.9185 | Car | 0.2077 | Car | 0.2691 | 77.38% | 29.30% |

汇总：干净均值 **0.8116** → 攻击后 **0.2734**（−66.3%）→ 防御后 **0.3873**；
**攻击成功率 10/10，防御成功率 0/10**（最高恢复 82.90%，未达 90% 阈值）。

## 4. 模型识别结果（检测框）

三态检测框数量与最高分框（完整清单见各样本 `result.json.detections`）：

| 样本 | 原始：框数 / top-1 | 攻击后：框数 / top-1 | 防御后：框数 / top-1 |
|------|-------------------|---------------------|---------------------|
| 000000 | 6 / Pedestrian 0.8983 | 2 / Pedestrian 0.1045 | 1 / Pedestrian 0.1547 |
| 000001 | 3 / Car 0.4678 | 3 / Car 0.1814 | 2 / Car 0.1243 |
| 000002 | 1 / Car 0.6863 | 1 / Car 0.1007 | 2 / Pedestrian 0.1693 |
| 000003 | 2 / Car 0.8398 | **0 / none** | 1 / Car 0.2541 |
| 000004 | 9 / Car 0.8968 | 11 / Car 0.4435 | 2 / Car 0.6299 |
| 000005 | 3 / Pedestrian 0.6526 | 3 / Pedestrian 0.2184 | 2 / Pedestrian 0.3135 |
| 000006 | 10 / Car 0.9063 | 9 / Car 0.4874 | 5 / Car 0.7513 |
| 000007 | 5 / Car 0.9133 | 11 / Cyclist 0.4279 | 4 / Car 0.6629 |
| 000008 | 11 / Car 0.9369 | 6 / Car 0.4861 | 6 / Cyclist 0.5442 |
| 000009 | 3 / Car 0.9185 | 5 / Car 0.2077 | 4 / Car 0.2691 |

可以看到攻击把主目标检测"打散"：000003 的 Car（0.840）在攻击后**一个 0.3 分以上的框都不剩**，
防御后 JSON 里 Car 框（0.254）回到原位置但低于绘图阈值，所以叠加图标题写"1 boxes, 0 with score>=0.3"；
000007 主目标框由 Car 变成 Cyclist。叠加图只画 score≥0.3 的框（低分框堆在自车附近，会挡住画面），
标题同时给出总框数与高分框数，JSON 里保留全部 top-10。

## 5. 消融（图像 vs 点云，3 个样本）

`art_eval_kitti10/ablation.json`（上一轮，相同预算）：

| 样本 | 干净 | 仅 ART 图像 | 仅随机点云 | 联合 |
|------|------|------------|------------|------|
| 000000 | 0.898 | 0.900（−0.2%） | 0.067（−92.5%） | 0.068（−92.4%） |
| 000003 | 0.840 | 0.740（−11.9%） | 0.054（−93.5%） | 0.079（−90.6%） |
| 000006 | 0.906 | 0.815（−10.1%） | 0.532（−41.3%） | 0.485（−46.5%） |

在 ε=0.05（12.75 px）预算下，ART 图像 PGD 只贡献约 0–12% 的下降，**联合攻击的下降主要来自点云
随机扰动**；ART 梯度是真实的（`image_grad_norm` 约 1e-4～5e-3，写入 `report.json`）。

## 6. 与实验报告数字的关系

报告 `docs_summary/experiment_report.pdf` 的 0.9046→0.5780→0.8165 是**单样本 000013、另一套脚本**
（随机 PGD 图像 + 22% 点云、SOR 实际用 σ=1.0）的结果；本次是 ART 真梯度、10 样本，协议不同，
数字不能直接对照。

## 7. 环境备注

- 系统 Python 3.11，运行前清空 `PYTHONHOME`/`PYTHONPATH`；
- mmcv 2.1.0 装在 `D:\ed-adv\.deps`（user-site 1.7.2 与 mmdet 3.x 不兼容），由 `_mm_bootstrap.py` 注入；
- mmcv 导入 yapf 时在受限沙箱死循环（lib2to3 写临时 grammar），bootstrap 用 stub 替换 yapf；
- mmdet 固定 3.2.0；mmdet3d 1.3.0 的 `init_model` 必须传 `device="cuda:0"`；
- `outputs/` 对沙箱受限令牌不可写，本轮先写入 `D:\ed-adv\_art_stage\` 再一次性复制进 `outputs/`。

## 8. 已知限制

1. ART 只覆盖图像分支；点云仍是随机扰动，不是梯度攻击。
2. 检测框来自 Anchor3DHead 默认 test_cfg（score_thr=0.1 + NMS），未做官方 KITTI AP 评估。
3. 防御只做输入预处理，本批次无一样本达到 90% 恢复。
4. GPU 上散点/体素算子存在轻微数值非确定性，重复运行个别样本的类别/置信度有小幅差异。
5. 每个样本约 8–11 秒（含三态检测与三维投影），模型加载约 15 秒。
