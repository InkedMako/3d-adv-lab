# 项目进度报告（2026-11-26）

> **一句话结论**：「数据 → 真实推理 → 攻击 → 防御 → 指标 → 产物 → Web/3D 展示」的端到端闭环已经跑通，
> 并有真实 GPU 的两组实验作证据（10 样本 ART 全流程、10 样本 5 臂梯度对照）。
> 距离"可结题/可答辩"还差三件事：**官方 KITTI AP 指标、报告口径统一、防御有效性**。
> （原第四件"Web 真实推理通路"已于 2026-11-27 修复，见附 C。）
>
> 本报告只依据仓库内的代码、产物与可复跑命令写成；每条结论都标了证据位置，未经验证的一律写明"未验证"。

---

## 0. 判定依据（本次核对做了什么）

| 核对项 | 命令 / 文件 | 结果 |
|--------|-------------|------|
| 契约测试 | `pytest tests/test_report_contract.py -q`（系统 Python 3.11.2，清空 `PYTHONHOME`/`PYTHONPATH`） | 8 passed in 2.49s |
| 前端类型 | `npx tsc --noEmit`（frontend/） | 退出码 0 |
| 主实验产物 | `outputs/art_attack_defense_kitti_000000-000009/report.json` | 82 文件 / 48.4 MB，10 样本齐全 |
| 梯度对照 | `outputs/grad_eval_kitti10/report.md` | 5 臂 × 10 样本，2026-10-22 |
| 3D 观察器数据 | `viewer_data/` | 10 样本 × 3 态，20.7 MB |
| 数据实况 | `data/kitti/training/*` | velodyne 200、image_2 200、label_2 500、calib 500 |
| 版本状态 | `git status` | 最后一次提交 2026-06-29；**2026-10/11 的全部改动仍未提交** |
| Web 真实推理 | HTTP E2E（临时 launcher 把输出根指到工作区内探测目录，`127.0.0.1:5001`） | 000000 `mode=real`，clean 0.9076 → adv 0.0 → def 0.1679，warnings 0（2026-11-27） |

证据分级：**已验证**（本次亲跑 / 产物可读）、**代码级已确认**（读代码可断定，未实跑）、**文档声称**（只有文字，未复核）。

---

## 1. 功能矩阵

状态：✅ 已实现且验证 ｜ 🟡 可用但有限制 ｜ 🚧 脚本级实现、未接入主流程 ｜ ❌ 未实现

### 1.1 数据与推理

| # | 功能 | 状态 | 实现位置 | 证据 |
|---|------|------|----------|------|
| F1 | KITTI 样本加载与校验（点云 + 图像 + 标定 + 标注，缺文件抛 `DataError`） | ✅ | `backend/experiment_core.py` `load_kitti_sample` | 契约测试覆盖缺文件路径 |
| F2 | MVXNet 三分类真实推理（Pedestrian/Cyclist/Car） | ✅ | `scripts/mmdet3d_model.py`、`scripts/attack/art_mvxnet.py` | 10 样本真实 GPU 产物，clean 均值 0.8116 |
| F3 | 检测框后处理与三态叠加图（score_thr=0.1 + NMS，`lidar2img` 投影） | ✅ | `scripts/attack/art_mvxnet.py` | `outputs/.../000000/original_detected.png` 等 |
| F4 | 3D 点云三态投影图 | ✅ | `scripts/attack/art_mvxnet.py` | `pointcloud_3d.png` |
| F5 | 官方 KITTI AP/mAP 评估 | 🚧 | 历史脚本 `scripts/run_multimodal_robustness_eval.py:290` 的 `compute_official_kitti_metrics`（`:376` 调 `KittiMetric(ann_file=..., metric="bbox")`） | `outputs/` 中无任何 `official_kitti_metric` 结果；当前 ART/平台流程未接入 |

### 1.2 攻击

| # | 功能 | 状态 | 实现位置 | 证据 |
|---|------|------|----------|------|
| A1 | 图像 ART PGD（L∞，真实梯度，eps=12.75px / step=2.55 / 10 步） | ✅ | `scripts/attack/art_mvxnet.py` | `report.json` 记 `image_grad_norm` 1e-4～5e-3，梯度非零 |
| A2 | 点云随机 FGSM（ε=0.3、22% 点，随机符号） | ✅ | `backend/experiment_core.py` `fgsm_pointcloud` | 平台与 ART 流程共用；这是报告口径的"FGSM" |
| A3 | 图像真梯度 FGSM / PGD（autograd 直算） | 🚧 | `scripts/attack/mvxnet_grad_attack.py` `attack_image_fgsm` / `attack_image_pgd` | 5 臂评估脚本在用，未进后端/ART 流水线 |
| A4 | 点云 SPSA 梯度攻击 | 🚧 | `scripts/attack/mvxnet_grad_attack.py` `attack_points_spsa` | 方法已实现，但 5 臂评估的 `pc_noise` 用的是随机 FGSM、平台也未接入 |
| A5 | 联合攻击（图像 + 点云） | ✅ | ART 流程 / 5 臂 `joint` | 联合臂 top-1 0.2638（−69.0%） |
| A6 | 攻击预算/步长/比例可调 | 🟡 | `frontend/src/pages/ConfigPage.tsx`、`/api/experiment/run` | 网页只调随机 FGSM 参数；ART 参数写死在脚本 |

### 1.3 防御

| # | 功能 | 状态 | 实现位置 | 证据 |
|---|------|------|----------|------|
| D1 | 点云 SOR（k=20, σ=1.0）+ 半径滤波（0.3 m / 10）串联 | ✅ | `backend/experiment_core.py` `sor_denoise` / `radius_filter` / `defend_pointcloud` | 单样本 000013 复算 12,251 点被移除 |
| D2 | 图像高斯模糊（5×5, σ=1.0） | ✅ | `gaussian_blur_img` | 契约测试覆盖 |
| D3 | 防御有效性（≥90% 恢复率） | ❌ | — | 10 样本 **0/10**，最高 82.9%（000006） |
| D4 | 更强防御（对抗训练、时序多帧、去噪网络、体素密度） | ❌ | — | 仅列为方向 |

### 1.4 指标与产物

| # | 功能 | 状态 | 实现位置 | 证据 |
|---|------|------|----------|------|
| M1 | 指标口径收口（攻击成功 >30% 下降或类翻转；防御成功 = 类回到干净类且 def/clean ≥90%） | ✅ | `experiment_core.compute_metrics` + `THRESHOLDS` | 后端与脚本同源引用 |
| M2 | 标准产物集（npy/三态图/对比图/result.json/report.json/log） | ✅ | `save_standard_artifacts`、`scripts/run_experiment.py` | `scripts/run_experiment.py --check` 可复跑 |
| M3 | 机器可读汇总 `report.json` | ✅ | `build_report_json` / `run_art_experiment.py` | 10 样本汇总字段齐全 |
| M4 | 历史产物可追溯（git 未提交） | 🟡 | 本地 `outputs/` | 产物在盘上，但代码/文档未进版本库 |

### 1.5 服务与展示

| # | 功能 | 状态 | 实现位置 | 证据 |
|---|------|------|----------|------|
| S1 | Flask API（13 条路由：样本、预览、运行、进度、结果、历史、静态文件） | ✅ | `backend/app.py` | 路由清单见 §A.1 |
| S2 | 异步实验 + 原子进度写（tmp→fsync→replace） | ✅ | `app.py` `update_progress_file` | 问题 23/24 已修 |
| S3 | 真实/模拟双模式且显式标注 `mode` | 🟡 | `predict_with_real_model` / `simulate_predict` | **Web 端真实推理实际不可用**（见 P0-3） |
| S4 | React 三页（配置 / 运行 / 历史）+ 统一请求封装 | ✅ | `frontend/src/pages/*.tsx`、`api/experiment.ts` | `tsc --noEmit` 通过 |
| S5 | 运行页轮询、三态图、置信度图、3D 入口 | ✅ | `ExperimentPage.tsx` | 入口 `/viewer3d/?sample=<id>&stage=clean` |
| S6 | 历史列表 + 详情（参数/指标/图片） | ✅ | `HistoryPage.tsx` | 按时间倒序，无删除/导出/对比 |
| S7 | 3D 观察器（three.js，轨道 + 飞行、检测框、相机检测图） | ✅ | `viewer3d/`、`viewer_data/` | 10 样本 × 3 态，20.7 MB |
| S8 | 批量实验 / 取消 / 删除 / 导出 / 实验对比 | ❌ | — | 后端无删除与取消路由 |
| S9 | 任意样本按需导出到观察器 | ❌ | `scripts/viewer/export_viewer_data.py --limit 10` 只导前 10 样本 | — |

### 1.6 工程与文档

| # | 功能 | 状态 | 说明 |
|---|------|------|------|
| E1 | 契约测试 | 🟡 | 仅 8 项（`tests/test_report_contract.py`）；`conftest.py` 忽略 14 个历史手工脚本 |
| E2 | API / 前端 / 指标边界自动化测试 | ❌ | 无 |
| E3 | 一键复现入口 | ✅ | `scripts/run_experiment.py`（`--check` 免模型）、`scripts/attack/run_art_experiment.py`、`scripts/run_gradient_attack_eval.py` |
| E4 | 环境固化（依赖锁定 / conda / Docker） | 🟡 | `requirements.txt` + 手工 `.deps` 注入 + yapf stub；Windows/WSL/Linux 三套文档，Linux 未实测 |
| E5 | 文档体系 | ✅ | README、PROJECT_WORKFLOW（问题 1–30）、REPRODUCTION、ART 10 样本、VIEWER3D、部署指南 |
| E6 | 文档与实况一致 | 🟡 | 数据量、σ、路由、PGD 口径仍有出入，见 §5 |

---

## 2. 实验证据（当前能拿出手的数字）

### 2.1 主实验：10 样本 ART 全流程（真实 GPU，2026-11-06）

参数：图像 ART PGD ε=12.75px（0.05×255）、step 2.55、10 步；点云随机 FGSM ε=0.3、22% 点；
防御 SOR(20, 1.0) + 半径(0.3 m, 10) + 高斯(5×5, 1.0)。判定阈值：下降 >30% 判攻击成功，恢复 ≥90% 判防御成功。

| 样本 | 干净类 / 置信度 | 攻击后类 / 置信度 | 防御后类 / 置信度 | 下降 | 恢复率(def/clean) |
|------|----------------|------------------|------------------|------|-------------------|
| 000000 | Pedestrian 0.8983 | Pedestrian 0.1045 | Pedestrian 0.1547 | 88.37% | 17.23% |
| 000001 | Car 0.4678 | Car 0.1814 | Car 0.1243 | 61.23% | 26.57% |
| 000002 | Car 0.6863 | Car 0.1007 | **Pedestrian** 0.1693 | 85.33% | 24.67% |
| 000003 | Car 0.8398 | **Pedestrian** 0.0761 | Car 0.2541 | 90.94% | 30.25% |
| 000004 | Car 0.8968 | Car 0.4435 | Car 0.6299 | 50.55% | 70.24% |
| 000005 | Pedestrian 0.6526 | Pedestrian 0.2184 | Pedestrian 0.3135 | 66.54% | 48.04% |
| 000006 | Car 0.9063 | Car 0.4874 | Car 0.7513 | 46.22% | **82.90%** |
| 000007 | Car 0.9133 | **Cyclist** 0.4279 | Car 0.6629 | 53.15% | 72.59% |
| 000008 | Car 0.9369 | Car 0.4861 | **Cyclist** 0.5442 | 48.12% | 58.09% |
| 000009 | Car 0.9185 | Car 0.2077 | Car 0.2691 | 77.38% | 29.30% |

汇总：干净 0.8116 → 攻击 0.2734（−66.3%）→ 防御 0.3873；**攻击 10/10、防御 0/10**。
检测框层面：000003 攻击后 0 个 ≥0.3 分的框；000007 主目标 Car→Cyclist。逐样本细节见 `docs/ART_EXPERIMENT_10SAMPLES.md`。

### 2.2 消融：图像 vs 点云（3 样本，同预算，`art_eval_kitti10/ablation.json`）

| 样本 | 干净 | 仅 ART 图像 | 仅随机点云 | 联合 |
|------|------|------------|-----------|------|
| 000000 | 0.898 | 0.900（−0.2%） | 0.067（−92.5%） | 0.068（−92.4%） |
| 000003 | 0.840 | 0.740（−11.9%） | 0.054（−93.5%） | 0.079（−90.6%） |
| 000006 | 0.906 | 0.815（−10.1%） | 0.532（−41.3%） | 0.485（−46.5%） |

结论：ε=0.05 的图像 ART 只贡献约 0–12% 下降，**下降主要来自点云随机扰动**——这也是"图像梯度攻击在 3D 检测器上迁移性弱"的一个可写结论。

### 2.3 对照：真实梯度 5 臂（2026-10-22，L∞ ε=8/255、PGD 10 步、10 样本）

| 攻击臂 | 平均 top-1 | 平均下降率 | 攻击成功率 |
|--------|-----------|-----------|-----------|
| clean | 0.8129 | — | — |
| pc_noise（随机点云） | 0.2728 | 66.9% | 100% |
| img_fgsm | 0.6714 | 20.9% | 10% |
| img_pgd | 0.4854 | 44.9% | 30% |
| joint | 0.2638 | 69.0% | 90% |

"梯度是否非零：True"。注意：此表的 `clean` 与 2.1 的 0.8116 同源同 checkpoint（`checkpoints/mvxnet_fixed.pth`），但预算与协议不同，**两表只能并列、不能逐样本对比**。

### 2.4 单样本 000013（历史产物，另一套脚本）

0.9046 → 0.5780 → 0.8165；点云 125,110 点，扰动 27,524 点（平均 0.066），SOR 移除 8,772、半径再删 3,479，剩余 112,859（9.7922%），下降 36.11%，def/clean 90.26%。
该组数字来自实验报告时期的脚本，与 2.1 的 10 样本**不可直接对照**（已写入 `docs/REPRODUCTION.md`）。

---

## 3. 待完成清单

### P0 —— 结题/答辩前必须有

**P0-1 官方 KITTI AP / mAP 评估**
- 现状：现有 10 样本实验只有 Anchor3DHead 的检测分数（score_thr=0.1 + NMS）与平台自定的 top-1 置信度，无 AP、无 recall、无 IoU 匹配。仓库里其实已有现成实现——`scripts/run_multimodal_robustness_eval.py:290` 的 `compute_official_kitti_metrics` 会调 `KittiMetric(ann_file=..., metric="bbox")` 并分别算 clean/adv/def——但那是 6 月旧协议脚本，`outputs/` 里没有任何 `official_kitti_metric` 结果，ART/平台流程也没接。
- 做法：复用 `compute_official_kitti_metrics`：把三态检测结果组成 pkl（或 mmengine `InstanceData`）→ 按样本 id 过滤 ann_file → Car/Pedestrian/Cyclist 的 AP_R40 / AP_R11 → 汇总 mAP；先跑通 10 样本，再扩到 ≥50。
- 验收：`report.json` 增加 `ap` 字段；文档给出 clean / adv / def 的 mAP 三列；样本数 ≥50。
- 涉及：`scripts/attack/run_art_experiment.py`、`scripts/run_multimodal_robustness_eval.py`、`backend/experiment_core.py`。

**P0-2 评估口径统一 + 报告勘误**
- 现状四处不一致：① 报告写 SOR σ=2.0，代码默认 1.0（仅 1.0 能复现 12,251 点）；② 报告称 PGD 用梯度，实际生成脚本是随机方向；③ 报菜单样本 000013 与 10 样本实验混用；④ "恢复率"存在两个定义（`def/clean` 与 `(def−adv)/(clean−adv)`）。
- 做法：出一份《指标与口径》附录，写明每个数字由哪条命令、哪套参数生成；重出报告或加勘误页；删掉/改写"PGD 用梯度"的表述，或改用 2.3 的真梯度结果。
- 验收：报告里每个数字都能被仓库内命令复现；σ 取值全文一致；两种恢复率分别命名。
- 涉及：`docs/REPRODUCTION.md`、`docs_summary/experiment_report.pdf`（需重出）、`backend/experiment_core.py`。

**P0-3 Web 真实推理通路（✅ 已修复，2026-11-27）**
- 原 bug：`predict_with_real_model` 通过 `run_in_conda` 调 `...\envs\mm3d\python.exe`，而该环境 `import mmcv` 直接 `ModuleNotFoundError`（只有 mmdet 3.2.0 / mmdet3d 1.4.0 / mmengine 0.10.7 / torch 2.5.1），`init_model` 必经 mmcv，因此真实推理必然失败；即便装好，子脚本传 `device="cuda"`，而 mmdet3d 1.3 的 `init_model` 必须 `"cuda:0"`。
- 修法（`backend/app.py`）：推理子进程改回**同一解释器**（`REAL_INFER_PYTHON = sys.executable`，即系统 Python 3.11.2，可加载 `.deps` 里 cp311 的 mmcv 2.1.0），子脚本首行 `from scripts.attack import _mm_bootstrap` 注入 `.deps` 与 yapf stub；`device="cuda:0"`；`probe_real_inference()` 探测并缓存 `mmcv/torch/cuda`，不可用时立即返回原因（不再等三次推理超时）；回退分支的 `hash(sample_id)` 改为 `zlib.crc32`（跨进程稳定）；`result.json` 新增 `real_inference = {available, python, device, reason}`，日志与启动横幅同步。
- 验证（已实跑）：`mode=real`；000000 clean Pedestrian 0.9076 → adv Unknown 0.0 → def Pedestrian 0.1679，`warnings=[]`。注入探测失败后 `mode=simulation`，`PYTHONHASHSEED=1` 与 `2` 两次结果完全一致（0.922 / 0.8246 / 0.8424）。
- 遗留：① clean 0.9076 与 ART 报告 0.8983 差 0.0093（超过 ±1e-3 验收线），疑似与分数抽取路径有关（`get_top_prediction` 取 NMS 后检测框最高分）—→ 待 P0-2 核对；② 每态重载模型，单样本 3 态约 170 s，可改常驻 worker 复用；③ HTTP 验证时 `D:\ed-adv\outputs` 对 agent 沙箱令牌不可写（Medium IL 目录 vs Low IL 进程），用户普通终端可写，非产品缺陷。
- 涉及：`backend/app.py`、`scripts/attack/_mm_bootstrap.py`、`scripts/mmdet3d_model.py`。

**P0-4 防御有效性**
- 现状：SOR+半径+高斯在 10 样本上 0/10 达 90%，最高 82.9%；攻击把均值打到 0.273，防御只拉回 0.387。
- 三条路：① 参数扫描（k / std_ratio / radius / 迭代次数），给出"恢复率–残留点率"曲线，找 Pareto 点；② 更强防御（体素密度 + 统计离群、时序多帧一致性、对抗训练、去噪自编码器）；③ 若坚持输入预处理，就把结论如实降级为"现有预处理不足以恢复"，并给出阈值敏感性（70/80/85% 下的成功率）。
- 验收：≥1 种防御在 ≥50 样本上达到 90%，**或**给出"该攻击预算下不可达"的证据与解释；报告 §3.3 与数字一致。

### P1 —— 可信度与工程化

| 编号 | 事项 | 现状 → 目标 |
|------|------|------------|
| P1-1 | 样本规模与统计 | 10 → 50（至少）/200；按类别、距离分层；均值 ±95% CI；配对检验；失败案例分析 |
| P1-2 | 点云梯度攻击接入平台 | SPSA 已在 `mvxnet_grad_attack.py`，平台仍是随机 FGSM → 作为可选攻击接入，记录查询预算与耗时 |
| P1-3 | 测试覆盖 | 仅 8 契约测试 → 补 API（run/progress/history/404）、`DataError`、指标边界（drop=0、clean=0、类翻转）、web→viewer 冒烟 |
| P1-4 | 仓库收尾 | 13 个临时目录约 100 MB（`_art_stage` 48.5、`art_eval_kitti10` 22、`__probe_art_live` 11.1…）与根目录 `__probe_*.py`/`__*.log` 未清理、未 ignore；10/11 月改动未提交 → 清理 + 补 `.gitignore` + 提交（需授权） |
| P1-5 | 环境固化 | 手工 `.deps` + yapf stub + 清 `PYTHONHOME` → conda env / Dockerfile / 启动自检；Linux 部署实测一次 |
| P1-6 | 文档一致性 | `7481` 已过时（实际 label/calib 500、velodyne 200）：README「数据集」一节、PROJECT_WORKFLOW:55-56；`/api/samples/search` 在文档里但代码中没有；README 文档表缺 11 月新文档；根目录 `__resume.txt` 实为简历 |

### P2 —— 展示与扩展

| 编号 | 事项 | 说明 |
|------|------|------|
| P2-1 | 观察器按需导出 | 现在只有 000000–000009 预导出；改为任意样本/任意实验一键导出，新实验自动联动 |
| P2-2 | 前端能力补齐 | 两次实验对比（diff）、报告/CSV 导出、历史删除与批量、样本搜索（需先补后端路由） |
| P2-3 | GT 框叠加 | 观察器现在只画预测框，缺 KITTI 真值框对照 |
| P2-4 | 扩展实验 | PointPillars/SECOND 对比、nuScenes/Waymo 泛化、物理可实现性约束（车顶可见、路面、尺寸）、迁移攻击、对抗训练 baseline |

---

## 4. 建议节奏

| 阶段 | 工作量 | 内容 | 交付物 |
|------|--------|------|--------|
| 第 1 天 | 0.5–1 天 | P1-4 清理+提交、P1-6 文档数字（P0-3 已于 11-27 完成） | 干净的仓库 + 文档与代码一致 |
| 第 2–4 天 | 2–3 天 | P0-1 官方 AP + P1-1 扩到 50 样本 | 三态 mAP 表 + 置信区间 |
| 第 5–7 天 | 2–3 天 | P0-4 防御结论 + P0-2 报告定稿 | 防御章节（达标或"不可达"论证）+ 可复现报告 |
| 之后 | 按需 | P1-2/P1-3/P1-5、P2 系列 | 工程完备度与展示效果 |

> 若时间只够做一件事：**P0-1**（AP）。它同时补齐"指标可信度"和被质疑最多的"top-1 口径"两个短板。
> 若时间只够做半天：**P1-4**，先把 10/11 月的资产提交进版本库。

---

## 5. 已知不一致与风险

| 位置 | 文档说 | 实际 | 影响 |
|------|--------|------|------|
| README「数据集」一节、PROJECT_WORKFLOW:55-56 | label_2 / calib 各 7481 | 各 500（000000–000499）；velodyne/image 各 200 | 数据规模被高估，复现者会以为能跑全量 |
| 报告 §3.3 | SOR σ=2.0 | 代码默认 1.0，仅 1.0 复现 12,251 | 报告数字与代码不一致 |
| 报告 §4 / 旧文档 | PGD 使用梯度 | 生成脚本是随机方向；真梯度在 2.3 的 5 臂脚本里 | 方法描述与实现不符 |
| PROJECT_WORKFLOW §2.8 | 有 `/api/samples/search` | `app.py` 无此路由 | 前端若接入会 404 |
| `docs/REPRODUCTION.md` | 单样本 000013 数字 | 与 10 样本实验协议不同 | 混引会被认为自相矛盾 |
| `backend/app.py` | 真实推理失败则回退模拟 | 2026-11-27 前实际 100% 回退（mm3d 缺 mmcv + `device="cuda"`）；现已修复，回退只在探测失败时发生并给出 reason | 已消除；real 模式 0.9076 与 ART 0.8983 的 0.0093 差计入 P0-2 |

**风险登记**：

1. **资产风险（高）**：10/11 月工作全在未提交状态，`outputs/`、`viewer_data/` 不在版本库；一次误删或磁盘故障即不可恢复 → P1-4 优先。
2. **环境风险（高）**：mmcv 2.1.0 靠 `.deps` 手工注入 + yapf stub 才能 import；换机/换环境极易复现失败 → P1-5。
3. **口径风险（中高）**：单帧 top-1 置信度对单框主导样本敏感，AP 缺失使"鲁棒性"结论偏弱 → P0-1。
4. **结论风险（中）**：防御 0/10，若论文题目包含"防御"需补强或改写结论 → P0-4。
5. **沙箱风险（低）**：`outputs/` 对受限令牌不可写（WinError 5），历史做法是先写 `_art_stage/` 再复制；自动化流程需保留该兼容层。

---

## 6. 口径速查（避免再次混用）

| 名词 | 定义 | 代码位置 |
|------|------|----------|
| `confidence_drop_ratio` | (clean − adv) / clean × 100 | `compute_metrics` |
| `recovery_ratio` | (def − adv) / (clean − adv) × 100 | `compute_metrics` |
| `defense_recovery_of_original` | def / clean × 100（2.1 表里的"恢复率"） | `compute_metrics` |
| 攻击成功 | 类别翻转 **或** `confidence_drop_ratio > 30` | `THRESHOLDS["attack_drop_ratio"]` |
| 防御成功 | 类别回到干净类 **且** def/clean ≥ 90 | `THRESHOLDS["defense_recovery_of_original"]` |
| ART 图像预算 | ε=12.75 px、step=2.55 px、10 步（0.05/0.01 × 255） | `run_art_experiment.py` |
| 点云随机 FGSM | ε=0.3 m、22% 点、随机符号 | `ATTACK_POINTCLOUD` |
| 防御默认 | SOR(20, 1.0) + 半径(0.3 m, 10) + 高斯(5×5, 1.0) | `DEFENSE_POINTCLOUD` / `DEFENSE_IMAGE` |

---

## 附 A. 路由清单（`backend/app.py`，以代码为准）

`/`（OPTIONS）、`/files/<path>`、`/viewer3d/`、`/viewer3d/<path>`、`/viewer_data/<path>`、`/outputs/<path>`、
`/api/samples`、`/api/samples/<id>/preview`、`/api/experiment/run`、`/api/experiment/<id>/progress`、
`/api/experiment/<id>/result`、`/api/history`、`/api/history/<id>`。

## 附 B. 关键文件索引

| 内容 | 路径 |
|------|------|
| 攻防/指标核心 | `backend/experiment_core.py` |
| Flask 服务 | `backend/app.py` |
| 离线统一入口 | `scripts/run_experiment.py` |
| ART 接入 | `scripts/attack/art_mvxnet.py`、`scripts/attack/run_art_experiment.py` |
| 真梯度 5 臂 | `scripts/attack/mvxnet_grad_attack.py`、`scripts/run_gradient_attack_eval.py` |
| 契约测试 | `tests/test_report_contract.py` |
| 前端 | `frontend/src/pages/*.tsx`、`frontend/src/api/experiment.ts` |
| 3D 观察器 | `viewer3d/`、`viewer_data/` |
| 问题台账 | `docs/PROJECT_WORKFLOW.md`（问题 1–30） |
| 复现说明 | `docs/REPRODUCTION.md` |
| 10 样本实验 | `docs/ART_EXPERIMENT_10SAMPLES.md` |
| 观察器说明 | `docs/VIEWER3D.md` |

---

## 附 C. 2026-11-27 P0-3 变更记录

| 文件 | 变更 |
|------|------|
| `backend/app.py` | 删除 `run_in_conda` / `CONDA_PYTHON`；新增 `REAL_INFER_PYTHON` / `REAL_INFER_DEVICE` / `run_python()` / `probe_real_inference()` / `_stable_text_hash()`；`predict_with_real_model` 增加可用性 gate；`simulate_predict` 改稳定哈希；`result.json` 增 `real_inference`；启动横幅打印解释器与设备 |
| `tests/test_report_contract.py` | 未改：契约字段不变，`mode=="real"` 断言仍成立 |

复验命令：启动 `python backend/app.py` → POST `/api/experiment/run`（000000）→ 轮询 `/api/experiment/<id>/progress` 至 `completed` → GET `/api/experiment/<id>/result`，检查 `mode`、`real_inference`、三态预测。
