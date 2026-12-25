# 项目工作流程与模块说明（ed-adv）

> 本文按"数据 → 模型 → 攻击 → 防御 → 指标 → 产物 → 展示"的顺序说明平台由哪些模块组成、
> 每个模块做什么、遇到什么问题、怎么定位和解决。文中所有数字都可以在
> `outputs/`、`viewer_data/`、`tests/` 里复核。

---

## 1. 项目定位

多模态 3D 目标检测的对抗鲁棒性实验平台：

- 检测器：MMDetection3D 1.3.0 + MVXNet（KITTI 三类：Pedestrian / Cyclist / Car），
  checkpoint `checkpoints/mvxnet_fixed.pth`；
- 攻击库：ART（Adversarial Robustness Toolbox）1.20.1，负责**图像分支**的真实梯度 PGD；
- 数据：KITTI training 前 200 组（点云 + 相机 + 标定 + 标注）；
- 产出：三态（干净 / 攻击 / 防御）的置信度、检测框、指标、可视化、JSON 报告；
- 展示：Flask REST + React 前端 + three.js 3D 观察器。

```
KITTI (velodyne .bin / image_2 .png / calib .txt / label_2 .txt)
        │
        ▼
数据加载 + 标定对齐 (lidar2img = P2·R0·Tr)
        │
        ▼
MVXNet 推理 ──► 分类分数（Anchor3DHead 逐类最大 sigmoid）
        │        └► 检测框（pred_instances_3d：score_thr + NMS）
        ▼
攻击：图像 ART PGD + 点云随机 FGSM（联合 = 两者叠加）
        │
        ▼
攻击后推理 ──► 指标（置信度下降、类别翻转）
        │
        ▼
防御：SOR + 半径滤波（点云）、GaussianBlur（图像）
        │
        ▼
防御后推理 ──► 指标（恢复率、是否 ≥90%）──► result.json / report.json / 图 / npy
        │
        ├──► Flask API ──► React 前端（配置 / 实验 / 历史）
        └──► viewer_data ──► three.js 3D 观察器
```

---

## 2. 模块清单

### 2.1 数据层 `data/kitti/`

| 子目录 | 内容 | 当前数量 |
|--------|------|----------|
| `training/velodyne` | 点云 .bin（每帧约 12 万点，float32 x,y,z,reflectance） | 200（000000–000199） |
| `training/image_2` | 相机图像 .png | 200 |
| `training/calib` | 标定（P2、R0_rect、Tr_velo_to_cam） | 500（000000–000499） |
| `training/label_2` | KITTI 标注（3D 框 + 类别） | 500（000000–000499） |
| `testing/calib` | 测试集标定 | 7518 |
| `devkit_object` | 官方评估工具（`cpp/evaluate_object.cpp` 需自行编译） | 18 文件 |

加载入口：
- `backend/experiment_core.load_kitti_sample(kitti_dir, sample_id)`：缺 `velodyne`/`image_2` 直接抛
  `DataError`（**拒绝合成数据**），label/calib 可选；
- `scripts/attack/art_mvxnet.load_sample()`：额外算 `lidar2img = S · P2 · R0_rect · Tr_velo_to_cam`
  （S 把 1242×375 缩放到实际图像尺寸）。

### 2.2 环境层

| 文件/目录 | 作用 |
|-----------|------|
| `requirements.txt` | 版本矩阵（torch 2.11+cu130、mmcv 2.1.0、mmdet3d 1.4.0、ART 1.20.1…） |
| `.deps/` | 本机实际使用的 mmcv 2.1.0 + mmdet 3.2.0（`pip --target` 安装） |
| `scripts/attack/_mm_bootstrap.py` | 把 `.deps` 与项目根插到 `sys.path` 最前；**stub 掉 yapf** |
| `scripts/install_ubuntu_env.sh` | Linux/WSL2 一键装环境 |
| `docs/INSTALLATION.md`、`docs/REPRODUCTION.md` | 已验证组合与复现说明 |

### 2.3 模型推理层

| 文件 | 作用 |
|------|------|
| `scripts/mmdet3d_model.py` | 薄封装：`init_model`、`inference_detector`、`get_top_prediction()`（返回类别+分数） |
| `configs/multimodal/mvxnet_kitti_3class.py` | MVXNet 配置：3 类、point_cloud_range [0,-40,-3,70.4,40,1]、voxel 0.05、ResNet50+FPN、Anchor3DHead |
| `configs/base/runtime_template.py` | 运行时模板（seed、output_cfg、attack/defense 默认值） |
| `checkpoints/mvxnet_fixed.pth` | 实际加载的权重（修复过卷积核通道顺序） |
| `scripts/attack/mvxnet_grad_attack.py` | `MVXNetScorer`：打包 batch（`prepare()`）、取分类分数（`scores()`）、图像 FGSM/PGD（真 autograd）、点云 SPSA |

### 2.4 攻击层

| 分支 | 实现 | 说明 |
|------|------|------|
| 图像 | `scripts/attack/art_mvxnet.py`：`ArtImageClassifier` + ART `PyTorchClassifier` + `ProjectedGradientDescent` | eps=12.75 px（0.05×255）、step=2.55、10 步，L∞，真实梯度 |
| 点云 | `backend/experiment_core.fgsm_pointcloud(pc, ε=0.3, ratio=0.22, seed=42)` | 随机选 22% 点、每维 ±ε 随机符号（报告口径；ART 无点云攻击，mmdet3d 体素化会切断 autograd） |
| 联合 | 图像 PGD + 点云 FGSM 叠加 | `run_art_experiment.py` 的 joint 设置 |

### 2.5 防御层 `backend/experiment_core.py`

| 函数 | 算法 | 参数 |
|------|------|------|
| `sor_denoise(pc, k, std_ratio)` | 统计离群点移除：cKDTree k 近邻平均距离 > mean + std_ratio·std 的点删掉 | k=20，std_ratio=1.0 |
| `radius_filter(pc, radius, min_neighbors)` | 半径滤波：邻域内任一点距离 < radius 即保留 | 0.3 m，10 |
| `defend_pointcloud(...)` | SOR → 半径，返回 `{sor_removed, radius_removed}` | 组合 |
| `gaussian_blur_img(img, 5, 1.0)` | 5×5 高斯模糊 | σ=1.0 |

### 2.6 指标与产物层

`compute_metrics(...)`：

- `confidence_drop = clean_conf - adv_conf`；
- `confidence_drop_ratio = drop / clean_conf × 100%`，**>30% 判攻击成功**（或类别翻转）；
- `defense_recovery_of_original = def_conf / clean_conf × 100%`，**≥90% 且类别回到干净类判防御成功**；
- `recovery_ratio = (def - adv) / (clean - adv) × 100%`；
- `point_removal_ratio = (clean_pts - def_pts) / clean_pts × 100%`。

`build_result()` / `build_report_json()` 固定 schema（`attack`、`defense`、`results`、`metrics`、
`validation`、`point_counts`、`artifacts`、`env`），`save_standard_artifacts()` 写：

```
clean.npy / adversarial.npy / defended.npy
original|attacked|defended_image.png
original|attacked|defended_bev.png
comparison_3d.png  comparison_2d_xy.png  results_comparison.png
result.json  report.json  experiment_log.txt
```

### 2.7 编排层

| 入口 | 用途 |
|------|------|
| `scripts/run_experiment.py` | 单样本标准流程（`--check` 只算不推理），产物落到 `outputs/<sample>_report_<时间>/` |
| `scripts/attack/run_art_experiment.py` | ART 10 样本批量：三态置信度 + 检测框 + 三态图 + README/report.json |
| `scripts/attack/run_grad_attack_experiment.py` | 真梯度 10 样本（图像 FGSM/PGD + 点云 SPSA），产物 `outputs/grad_eval_kitti10/` |
| `scripts/viewer/export_viewer_data.py` | 重放三态点云，导出 `viewer_data/<sample>/*.bin + meta.json` |
| `backend/app.py: run_simulation_experiment()` | Web 实验线程：调用 core 各函数，写 progress/result/report |

### 2.8 服务层 `backend/app.py`（约 2100 行）

| 路由 | 说明 |
|------|------|
| `/api/samples`、`/api/samples/<id>/preview` | 样本列表与预览（含 BEV）；`/api/samples/search` **未实现** |
| `/api/experiment/run` | 建线程跑实验，返回 experiment_id |
| `/api/experiment/<id>/progress`、`/result` | 轮询进度 / 取结果 |
| `/api/history`、`/api/history/<id>` | 历史列表 / 详情 |
| `/files/<path>` | 实验产物静态文件 |
| `/viewer3d/`、`/viewer_data/<path>`、`/outputs/<path>` | 3D 观察器页面、点云、检测叠加图 |

### 2.9 前端 `frontend/`（React 18 + TS + Vite）

- `src/pages/ConfigPage.tsx`：选样本、攻击/防御方法与参数（写 zustand store）；
- `src/pages/ExperimentPage.tsx`：POST 跑实验 → 1 s 轮询 → Recharts 置信度柱状图 + 三态图 + BEV；
- `src/pages/HistoryPage.tsx`：历史记录与详情；
- `src/api/experiment.ts`：统一的 `requestJson`（非 2xx 抛错）、类型定义；
- `src/store/useAppStore.ts`：全局状态（样本、参数、进度、结果、历史）。

### 2.10 3D 观察器 `viewer3d/`

- `index.html` + `app.js`：three.js 场景，点云按高度着色，检测框（EdgesGeometry）与标签；
- 相机：OrbitControls（旋转/缩放/平移）+ 飞行模式（WASD/QE/Shift，鼠标转头）；
- 侧栏样本/三态切换、检测列表点击聚焦、相机检测图叠加；
- 数据：`viewer_data/<sample>/{clean,adversarial,defended}.bin`（每态最多 6 万点）+ `meta.json`。

### 2.11 测试与文档

- `tests/test_report_contract.py`：8 项契约测试（点数 125110、FGSM 27524/0.066、SOR 8772+3479=12251、
  指标 36.11/73.03/90.26/9.79、schema、DataError、PGD 扰动上界）；
- `tests/conftest.py`：忽略 14 个历史手工脚本（会加载 torch / 起 Flask）；
- `docs/REPRODUCTION.md`、`docs/ART_EXPERIMENT_10SAMPLES.md`、`docs/VIEWER3D.md`。

---

## 3. 端到端工作流程（实际跑一次）

```powershell
# 0) 环境：系统 Python 3.11，清空 PYTHONHOME/PYTHONPATH
$env:PYTHONHOME=$null; $env:PYTHONPATH=$null

# 1) 单样本标准流程（数据校验 + 三态产物，不加载模型）
python scripts\run_experiment.py --sample 000013 --check --out D:\ed-adv\__e2e

# 2) ART 10 样本实验（真实 GPU 推理）
python scripts\attack\run_art_experiment.py --limit 10 --out D:\ed-adv\_art_stage\art_attack_defense_kitti_000000-000009

# 3) 导出 3D 观察器数据
python scripts\viewer\export_viewer_data.py --limit 10

# 4) 起服务 + 打开观察器
python -E -c "from backend.app import app; app.run(host='127.0.0.1', port=5000, use_reloader=False)"
# http://127.0.0.1:5000/viewer3d/?sample=000004&stage=clean
```

一次 10 样本实验约 100 秒（模型加载 15 s + 每样本 8–11 s，含三态检测与三维投影）。

---

## 4. 遇到的问题、定位与解决

### 4.1 环境

**问题 1：conda 环境里 python 直接报 `ModuleNotFoundError: No module named 'encodings'`**

- 定位：`Fatal Python error: init_fs_encoding` → 环境变量 `PYTHONHOME=C:\Users\...\miniconda3`
  指向 base 环境，解释器去错误目录找标准库；
- 解决：清空 `PYTHONHOME`/`PYTHONPATH` 并加 `-E` 运行；
- 证据：清空后 `python -c "import sys; print(sys.version)"` 正常（3.10.20 / 3.11）。

**问题 2：`import mmcv` 卡死（CPU 100%，几分钟不出结果）**

- 定位：`faulthandler` 打栈——
  `mmcv/utils/config.py:18 → yapf → yapf_third_party/_ylib2to3/pygram.py:29 → pgen2/driver.py:242
  → grammar.py:107 → tempfile._mkstemp_inner`；
  即 yapf 首次导入时要生成 lib2to3 grammar 的临时 pickle，在受限沙箱令牌下写临时文件死循环；
- 解决：`scripts/attack/_mm_bootstrap.py` 里在 import mmcv 前把 `yapf` / `yapf.yapflib` /
  `yapf.yapflib.yapf_api` 换成 stub（平台从不使用 `Config.pretty_text`）。

**问题 3：`MMCV==1.7.2 is used but incompatible`（mmdet 3.x 要求 2.x）**

- 解决：`pip install --no-cache-dir --no-deps --target D:\ed-adv\.deps mmcv==2.1.0
  -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1.0/index.html`（cp311 wheel 35.4 MB），
  bootstrap 把 `.deps` 插到 `sys.path` 最前。

**问题 4：`MMDET==3.3.0 ... Please install mmdet>=3.0.0rc5, <3.3.0`**

- 解决：同样 `--target .deps` 装 `mmdet==3.2.0`（2.1 MB）。

**问题 5：`init_model(..., device="cuda")` 抛
`ValueError: Expected a torch.device with a specified index or an integer, but got:cuda`**

- 解决：mmdet3d 1.3.0 必须用带序号的设备 `device="cuda:0"`。

**问题 6：mm3d conda 环境缺 mmcv、缺 ART；WSL 被沙箱拒绝（`Wsl/E_ACCESS_DENIED`）**

- 解决：改用系统 Python 3.11（torch 2.1.0+cu118、mmdet3d 1.3.0、ART 1.20.1 都在 user-site），
  缺的 mmcv/mmdet 用 `.deps` 补齐。

**问题 7（历史）：Windows + Python 3.12 源码编译 mmcv 失败（`pkg_resources`）**

- 处理：当时改用 Docker/官方 CUDA 镜像 + `mim` 预编译 wheel 绕过源码编译；
  现在本机用 cp311 预编译 wheel，不再需要 Docker。

**问题 8：Ubuntu 脚本报 `set: pipefail: invalid option name`**

- 根因：文件在 Windows 下被改成 CRLF；
- 解决：`tr -d '\r'` 或 `dos2unix`。

**问题 9：`Invoke-WebRequest` 下载 three.js 报"基础连接已经关闭"**

- 解决：改用系统 Python `urllib.request` 取 unpkg，落地成本地 `viewer3d/three.module.js`。

### 4.2 数据

**问题 10：一开始只有 11 个样本、`label_2` 只有 1 个文件**

- 处理：把 `data_object_label_2`（7481）、`data_object_calib`（7481 + testing 7518）、`devkit_object`
  复制进 `data/kitti`，覆盖前用 MD5 比对 000013 的 label/calib 与源一致；
- 后续按需复制前 200 组 image/velodyne（158.8 MB + 363.7 MB，000000–000199，MD5 抽检一致）。

**问题 11：官方 KITTI AP 全 0.0**

- 定位：`scripts/prepare_kitti_infos.py` 自造 `kitti_infos_*.pkl` 时把 P2/R0/Tr 写成 `np.eye(4)`、
  image_shape 硬编码、difficulty 恒 0，评估所需的标定与难度全错；
- 解决：不再用自造 pkl 做官方 AP，改为**逐样本 dump pkl + mmdet3d KittiMetric** 的评估路径
  （`run_multimodal_robustness_eval.py`），以及平台自身的三态置信度/框指标。

**问题 12：BEV 图整张变绿**

- 根因：NumPy 2.2.6 与旧 matplotlib 的兼容问题；
- 解决：BEV 改为纯 PIL 绘制（`_save_projection_comparisons`、`plot_bev`），删掉旧缓存图。

**问题 13：calib 缺失时把字符串 `"None"` 传给子进程，真实推理必然失败**

- 解决：calib 缺失时显式走单模态、并在 `warnings` 里写明"多模态对齐退化为单模态"。

### 4.3 模型与推理

**问题 14：真实推理永远回退到模拟器（`Real model inference failed ... falling back to mock`）**

- 定位：`predict_with_real_model()` 解析子进程输出时写的是 `stdout.strip().split('\\n')`——
  源码里是**字面反斜杠 + n**，永远切不开多行输出，匹配不到 `RESULT:`；
- 同时发现：config 用了相对路径、checkpoint 没传、`device` 未指定；
- 解决：重写为 `(pred, conf, error)` 三元返回，`splitlines()` + `rpartition(":")` 解析，
  传绝对 config 与自动挑选的 checkpoint（`mvxnet_fixed.pth` 优先），`device="cuda:0"`，
  失败时把错误尾部写进 `warnings` 与 `metrics._debug.inference_errors`。

**问题 15：模拟器分数每次都不一样（同一样本两次 0.9561 / 0.924）**

- 根因：`base_conf = 0.88 + (hash(sample_id) % 1000) / 1000`，受 `PYTHONHASHSEED` 影响；
- 处理：模拟器只作降级路径，结果显式标 `mode="simulation"` + 警告，前端显示黄色横幅
  "不可用于实验结论"；正式结论只认真实推理。
- 后续（2026-11-27）：`base_conf` 与类别选择改用 `zlib.crc32` 稳定哈希，跨进程/重启结果一致。

**问题 16：权重形状不匹配 `[16,3,3,3,128]` vs 模型期望 `[3,3,3,128,16]`**

- 解决：`scripts/tools/fix_mvxnet_weights.py` 对 `pts_middle_encoder.conv_input.0.weight`
  做 `permute(1,2,3,4,0)`，另存 `checkpoints/mvxnet_fixed.pth`。

**问题 17：图像分支梯度为 0，ART 无法攻击**

- 定位：`scripts/attack/diag_fusion.py` 对 `extract_img_feat` 输出求 `autograd.grad`，梯度范数为 0；
  原因是图像进 `data_preprocessor` 前被**预先减了一次均值**，模型内部又减一次，输入分布错位；
- 解决：`prepare_batch` 直接喂原始 BGR 图，让 `data_preprocessor` 统一做 resize + 减均值；
  之后 `image_grad_norm` 约 1e-4～5e-3，ART PGD 正常下降。

**问题 18：三处类别顺序不一致（配置 / 脚本 / 评估）**

- 解决：统一 `CLASS_NAMES = ("Pedestrian","Cyclist","Car")`，所有脚本从配置或 core 读取。

### 4.4 攻击与指标口径

**问题 19：报告声称 FGSM/PGD，实际是随机噪声（全仓 `import art` 命中 0）**

- 定位：`backend/app.py:555-580` 用 `np.random.choice` / `np.random.randn` 当梯度；
  `scripts/analysis/multimodal_robustness_experiment.py:190-194` 注释自认"模拟梯度"；
- 处理：不掩盖——审计文档 `docs_summary/报告与代码一致性核对.md` 记录；
  另起 `scripts/attack/mvxnet_grad_attack.py` 做真梯度（图像 autograd + 点云 SPSA），
  再接入 ART 真梯度 PGD；平台里保留"随机 FGSM 点云"是因为报告口径如此，且 ART 无点云攻击。

**问题 20：防御参数自相矛盾——报告 §3.3 写 σ=2.0，§4 的 12,251 却只在 σ=1.0 下成立**

- 定位：用 numpy/scipy 复算 000013——
  SOR(20, σ=2.0) 只删 3,453（2.76%），再半径滤波共删 9,281（7.42%）；
  SOR(20, σ=1.0) 删 8,772（7.01%），再半径滤波共 12,251（9.79%），defended 112,859 点——
  与报告数字完全对上；
- 处理：代码默认 σ=1.0（与产物一致），文档同时标注"报告文本写 2.0、实测有效值 1.0"，
  不篡改历史产物，也不假装 2.0 能复现。

**问题 21：阈值漂移——后端判定 60%，报告要求 90%**

- 解决：`THRESHOLDS = {attack_drop_ratio: 30, defense_recovery_of_original: 90}` 收进 core，
  后端与脚本全部引用同一常量。

**问题 22：单样本"成功率"过强**

- 处理：补 10 样本 ART 实验（攻击 10/10、防御 0/10，最高恢复 82.9%），
  并写清"报告 0.9046→0.5780→0.8165 是单样本 000013 的另一套协议，不能直接对照"。

### 4.5 服务与前端

**问题 23：progress.json 非原子写，轮询可能读到半截 JSON**

- 解决：先写 `.json.tmp` → `flush` → `os.fsync` → `os.replace`。

**问题 24：实验一启动就停轮询（pending 状态被当成结束）**

- 定位：`ExperimentPage` 只在 `status === 'running'` 时续期，`pending` 走 else 分支解锁按钮；
- 解决：`pending | running` 都续期，`completed` 取结果，`failed` 显示错误。

**问题 25：fetch 不检查 HTTP 状态，后端 500 时前端解析空 body 卡住**

- 解决：`requestJson()` 统一校验 `response.ok`，抛 `HTTP <status> <body 前 200 字>`。

**问题 26：`ExperimentResult` 类型在 api 与 store 各定义一份，新增字段丢失**

- 解决：store 改为 `import type` 并 re-export，单一来源；`mode`/`warnings` 才能显示。

**问题 27：README 的 API 表和实现不一致（`/status`、`/history/list`）**

- 解决：README 改成实际路由（`/progress`、`/api/history`、`/api/history/<id>`），并补一键复现章节。

### 4.6 3D 观察器

**问题 28：`outputs/` 对沙箱受限令牌不可写（`WinError 5`）**

- 定位：受限进程令牌是 `S-1-4-*`，而目录 ACL 授的是当前用户 SID；用
  `diagnose-windows-sandbox-acl.ps1` 检查确认（写权、属主都正常，但令牌不匹配）；
- 处理：实验先写工作区根下的 staging，再用一次性 `danger-full-access` 提升复制进 `outputs/`。

**问题 29：近距离点时变成巨大色块**

- 根因：`sizeAttenuation: true` 时世界尺寸 0.08 m 在 0.1 m 处会占满屏幕；
- 解决：改常量像素尺寸 `size: 2.2, sizeAttenuation: false`。

**问题 30：怀疑 3D 框没套在目标上**

- 定位：用 Python 统计"框内点数"（|x'|≤l/2、|y'|≤w/2、0≤dz≤h）：
  000004 的 Car 0.897 / 0.866、Cyclist 0.748 分别有 48 / 257 / 454 个点；
- 结论：`center.z` 是底部中心，查看器 `+h/2` 偏移正确，框与点云一致。

---

## 5. 当前状态

> 完整的"已实现 / 待完成 / 风险 / 口径"见 **[docs/PROJECT_STATUS.md](PROJECT_STATUS.md)**（2026-11-26）。
> 本节只保留一行式快照。

| 项 | 状态 |
|----|------|
| 真实 MVXNet 推理（单样本 000013 历史产物 0.9046→0.5780→0.8165） | ✅ 有产物；Web 端已于 2026-11-27 改用系统 Python 3.11 + `.deps` 跑通（000000 `mode=real`，0.9076） |
| 10 样本 ART 实验（真实 GPU） | ✅ 干净 0.8116 → 攻击 0.2734 → 防御 0.3873；攻击 10/10、防御 0/10 |
| 真实梯度 5 臂对照（2026-10-22） | ✅ clean 0.8129 / pc_noise 0.2728 / img_fgsm 0.6714 / img_pgd 0.4854 / joint 0.2638，见 `outputs/grad_eval_kitti10/report.md` |
| 检测框（三态，含叠加图） | ✅ 82 文件 / 48.4 MB 在 `outputs/art_attack_defense_kitti_000000-000009/` |
| 标准产物（npy/图/report.json） | ✅ `scripts/run_experiment.py` 与后端都能产出 |
| 契约测试 | ✅ `pytest tests -q` → 8 passed |
| 前端类型检查 | ✅ `npx tsc --noEmit` 退出码 0 |
| 3D 观察器 | ✅ 10 样本 × 3 态，20.7 MB 点云数据 |
| 官方 KITTI AP / mAP | ❌ 未接入（P0-1） |
| Web 端真实推理（`/api/experiment/run` 的 real 模式） | ✅ 2026-11-27 已修：系统 Python 3.11 + `.deps`、`device="cuda:0"`、启动探测缓存；HTTP 验证 `mode=real`（遗留 0.0093 口径差 → P0-2） |
| 仓库提交 | ❌ 2026-10/11 改动全部未提交 |

## 6. 已知限制

1. ART 只覆盖图像分支；点云仍是随机扰动（不是梯度攻击）。真梯度点云 SPSA 只在
   `scripts/attack/mvxnet_grad_attack.py` 里，未接入平台流水线。
2. 检测指标是平台自定的 Anchor3DHead 分数/框，未做官方 KITTI AP（无 mAP / recall / IoU 匹配）。
3. 防御只有输入预处理，10 样本里没有一样本达到 90% 恢复率（最高 82.9%）。
4. 实验报告的数字来自单样本 000013 的另一套脚本，与 10 样本 ART 实验不可直接对比。
5. 本机 mm3d conda 环境缺 mmcv、WSL 被沙箱拒绝；真实推理自 2026-11-27 起改由系统 Python 3.11
   + `.deps`（mmcv 2.1.0）+ yapf stub 走通，不依赖 mm3d 环境。
   网页端 real 模式已 HTTP 验证（000000：0.9076 → 0.0 → 0.1679），降级时 `mode` 会显式标注。
6. 网页 simulation 分支用 `hash(sample_id)` 派生置信度，Python 字符串 hash 受 `PYTHONHASHSEED` 随机化，
   重启后端后同参数结果可能变化——在 P0-3 修复前不要把网页模拟数字写进报告。
