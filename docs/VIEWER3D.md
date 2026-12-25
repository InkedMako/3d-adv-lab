# 点云 3D 观察器（可拖动视角）

浏览器里的三维点云查看器：把 KITTI 点云放到 three.js 场景里，可以任意旋转/平移/推拉相机，
并把 MVXNet 的检测框（类别、分数、3D 尺寸、朝向）画在对应位置。

## 打开方式

1. 启动后端（任意一个终端）：

   ```powershell
   $env:PYTHONHOME=$null; $env:PYTHONPATH=$null
   & "C:\Program Files\Python311\python.exe" -E -c "from backend.app import app; app.run(host='127.0.0.1', port=5000, use_reloader=False)"
   ```

2. 浏览器打开 <http://127.0.0.1:5000/viewer3d/>。
   前端开发模式（`npm run dev`，5173 端口）也已经把 `/viewer3d`、`/viewer_data`、`/outputs` 代理到 5000，
   三个页面的导航栏和实验页都有"3D 观察器 / 在 3D 观察器中查看该样本"入口。

支持深链：`?sample=000004&stage=clean`，`stage` 取 `clean | adversarial | defended`。

## 交互

| 操作 | 效果 |
|------|------|
| 左键拖动 / 单指拖动 | 旋转视角（轨道模式） |
| 滚轮 / 双指捏合 | 缩放 |
| 右键拖动 / 双指拖动 | 平移 |
| 点击右侧"识别结果" | 相机飞到该框旁并把它放中间 |
| `W` `A` `S` `D` | 前后左右移动（飞行模式） |
| `Q` / `E` | 下降 / 上升（飞行模式） |
| `Shift` | 加速（14 m/s → 42 m/s） |
| 拖动画面 | 转向（飞行模式） |

飞行模式下鼠标拖动是"转头"，不会再旋转场景；点"轨道模式"切回。

## 面板说明

- **样本**：10 个 KITTI 样本（000000–000009），下拉显示 `样本 · 原始→攻击→防御` 的类别变化。
- **原始 / 攻击后 / 防御后**：切换三态点云与检测框（攻击后、防御后由 `scripts/viewer/export_viewer_data.py`
  用同一组参数与种子重放，点云与实验一致）。
- **显示点云 / 显示检测框**：图层开关。
- **只画高分框（score ≥ 0.3）**：默认关闭，低分框画淡色、不写标签；勾选后过滤掉。
- **显示相机检测图**：右下角叠加该态的 `*_detected.png`（3D 框投影回相机图像）。
- **statistics**：显示点数、框数、最高分框、三态类别。

## 数据与接口

- 点云数据：`viewer_data/<sample>/{clean,adversarial,defended}.bin`（Float32，xyz，最多 6 万点/态），
  由 `python scripts/viewer/export_viewer_data.py` 生成；`viewer_data/index.json` 是样本索引。
- 检测框：同目录 `meta.json` 的 `detections` 字段（top-10 框，来自 `outputs/art_attack_defense_kitti_000000-000009/<sample>/result.json`）。
- 后端路由：`/viewer3d/`（页面）、`/viewer_data/<path>`（点云与 meta）、`/outputs/<path>`（检测叠加图）。
- 页面文件：`viewer3d/index.html`、`viewer3d/app.js`、`viewer3d/three.module.js`、`viewer3d/OrbitControls.js`（three r160，本地存放，不依赖 CDN）。

## 坐标约定

KITTI 相机/雷达坐标系：x 向前、y 向左、z 向上；three.js 是 y 向上，所以场景里
`three(x, z, -y)`。检测框 `center` 是**底部中心**，画框时 `position.y = center.z + h/2`，
`rotation.y = yaw`（雷达坐标系偏航角）。

## 重新生成数据

```powershell
$env:PYTHONHOME=$null; $env:PYTHONPATH=$null
& "C:\Program Files\Python311\python.exe" -E scripts\viewer\export_viewer_data.py --limit 10
```

只重放点云不需要 GPU；检测框读取既有实验产物，所以先跑完 `scripts/attack/run_art_experiment.py` 再导出。
