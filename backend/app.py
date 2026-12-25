#!/usr/bin/env python3
"""
Flask后端应用 - 多模态3D对抗鲁棒性研究平台
使用系统Python运行Flask；真实推理子进程复用同一解释器，并由
scripts.attack._mm_bootstrap 注入项目 .deps（mm3d conda 环境缺 mmcv，已不再使用）。
"""

import os
import sys
import json
import re
import threading
import subprocess
from pathlib import Path
from datetime import datetime

from flask import Flask, jsonify, request, send_from_directory

app = Flask(__name__)

# 手动处理CORS
@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

@app.route('/', methods=['OPTIONS'])
def handle_root_options():
    return '', 204

# 项目路径配置
PROJECT_ROOT = Path(__file__).parent.parent
KITTI_DIR = PROJECT_ROOT / "data" / "kitti"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
VIEWER3D_DIR = PROJECT_ROOT / "viewer3d"
VIEWER_DATA_DIR = PROJECT_ROOT / "viewer_data"

# 确保目录存在
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
ART_SCRIPT = PROJECT_ROOT / "scripts" / "attack" / "run_art_experiment.py"
GPU_LOCK = threading.Lock()


@app.route('/files/<path:filename>')
def serve_static(filename):
    return send_from_directory(OUTPUTS_DIR, filename, max_age=0)


# ============= 3D 观察器 =============
@app.route('/viewer3d/')
@app.route('/viewer3d/<path:filename>')
def serve_viewer3d(filename='index.html'):
    """交互式点云观察器（three.js，本地静态文件）。"""
    return send_from_directory(str(VIEWER3D_DIR), filename)


@app.route('/viewer_data/<path:filename>')
def serve_viewer_data(filename):
    """观察器用的点云 .bin 与 meta.json。"""
    return send_from_directory(str(VIEWER_DATA_DIR), filename)


@app.route('/outputs/<path:filename>')
def serve_outputs(filename):
    """观察器按相对路径直接引用 outputs 下的三态图。"""
    return send_from_directory(str(OUTPUTS_DIR), filename)


# ============= API端点 =============

@app.route('/api/samples', methods=['GET'])
def get_samples():
    """获取KITTI数据集样本列表"""
    try:
        velodyne_dir = KITTI_DIR / "training" / "velodyne"
        if not velodyne_dir.exists():
            samples = []
            return jsonify({"samples": samples})
        
        bin_files = sorted(velodyne_dir.glob("*.bin"))
        samples = [f.stem for f in bin_files]
        
        return jsonify({"samples": samples})
    except Exception as e:
        app.logger.error(f"获取样本列表错误: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/samples/<sample_id>/preview', methods=['GET'])
def get_sample_preview(sample_id):
    """获取样本预览（图像和BEV图）"""
    try:
        sample_id = sample_id.zfill(6)
        
        pc_path = KITTI_DIR / "training" / "velodyne" / f"{sample_id}.bin"
        img_path = KITTI_DIR / "training" / "image_2" / f"{sample_id}.png"
        label_path = KITTI_DIR / "training" / "label_2" / f"{sample_id}.txt"
        
        # 加载标签（纯Python，不需要numpy）
        labels = []
        point_count = 0
        if label_path.exists():
            with open(str(label_path), 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        labels.append(parts[0])
        
        # 计算点云数量（纯Python读取二进制文件头）
        if pc_path.exists():
            file_size = os.path.getsize(str(pc_path))
            point_count = file_size // 16  # 每个点4个float32 = 16字节
        else:
            point_count = 12000
        
        # BEV图保存路径
        bev_preview_dir = OUTPUTS_DIR / "preview_bevs"
        bev_preview_dir.mkdir(parents=True, exist_ok=True)
        bev_path = bev_preview_dir / f"{sample_id}_bev.png"
        
        # 图像预览路径
        img_preview_dir = OUTPUTS_DIR / "preview_images"
        img_preview_dir.mkdir(parents=True, exist_ok=True)
        preview_img_path = img_preview_dir / f"{sample_id}_image.png"
        
        # 复制原始图像
        if img_path.exists() and not preview_img_path.exists():
            import shutil
            shutil.copy(str(img_path), str(preview_img_path))
        
        # 如果BEV图不存在，直接在Flask进程中生成
        print(f"BEV路径检查: {bev_path}, exists={bev_path.exists()}")
        
        # 创建测试文件确认代码执行
        test_file = OUTPUTS_DIR / "test_flask_execution.txt"
        with open(str(test_file), 'w') as f:
            f.write(f"BEV路径检查: {bev_path}, exists={bev_path.exists()}\n")
            f.write(f"当前时间: {datetime.now()}\n")
        print(f"测试文件已创建: {test_file}")
        
        if not bev_path.exists():
            print(f"BEV图不存在，开始生成: {bev_path}")
            
            try:
                import numpy as np
                from PIL import Image, ImageDraw
                
                print(f"步骤1: 加载点云数据")
                if pc_path.exists():
                    pc = np.fromfile(str(pc_path), dtype=np.float32).reshape(-1, 4)
                    print(f"点云加载成功，点数: {len(pc)}")
                    print(f"X范围: {pc[:,0].min():.2f} - {pc[:,0].max():.2f}")
                    print(f"Y范围: {pc[:,1].min():.2f} - {pc[:,1].max():.2f}")
                else:
                    pc = np.random.rand(12000, 4).astype(np.float32) * 100
                    print(f"使用随机点云数据")
                
                print(f"步骤2: 创建图像")
                width, height = 800, 600
                img_bev = Image.new('RGB', (width, height), (10, 10, 26))
                draw = ImageDraw.Draw(img_bev)
                print(f"图像创建成功: {width}x{height}")
                
                print(f"步骤3: 坐标变换")
                x_min, x_max = -50.0, 50.0
                y_min, y_max = -30.0, 70.0
                
                x = pc[:, 0]
                y = pc[:, 1]
                
                mask = (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)
                x_filt = x[mask]
                y_filt = y[mask]
                
                print(f"过滤后点数: {len(x_filt)}")
                
                if len(x_filt) > 0:
                    print(f"步骤4: 绘制点云")
                    px = ((x_filt - x_min) / (x_max - x_min) * (width - 40) + 20).astype(int)
                    py = ((y_max - y_filt) / (y_max - y_min) * (height - 60) + 30).astype(int)
                    
                    print(f"px范围: {px.min()} - {px.max()}")
                    print(f"py范围: {py.min()} - {py.max()}")
                    
                    for i in range(len(px)):
                        draw.ellipse([px[i]-1, py[i]-1, px[i]+1, py[i]+1], fill=(30, 144, 255))
                    print(f"点云绘制完成")
                
                print(f"步骤5: 绘制网格")
                for gx in range(-40, 41, 20):
                    px = int((gx - x_min) / (x_max - x_min) * (width - 40) + 20)
                    draw.line([(px, 30), (px, height-30)], fill=(80, 80, 80), width=1)
                
                for gy in range(-20, 71, 20):
                    py = int((y_max - gy) / (y_max - y_min) * (height - 60) + 30)
                    draw.line([(20, py), (width-20, py)], fill=(80, 80, 80), width=1)
                
                print(f"步骤6: 保存图像")
                img_bev.save(str(bev_path))
                file_size = os.path.getsize(str(bev_path))
                print(f"BEV生成成功，文件大小: {file_size} bytes")
            except Exception as e:
                print(f"BEV生成异常: {e}")
                import traceback
                print(traceback.format_exc())
                import base64
                placeholder = base64.b64decode(
                    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='
                )
                with open(str(bev_path), 'wb') as f:
                    f.write(placeholder)
                print(f"已写入占位符图片")
        
        preview_data = {
            "sample_id": sample_id,
            "image_path": f"preview_images/{sample_id}_image.png" if img_path.exists() else "",
            "bev_path": f"preview_bevs/{sample_id}_bev.png",
            "labels": labels,
            "point_count": point_count
        }
        
        return jsonify(preview_data)
    except Exception as e:
        app.logger.error(f"获取样本预览错误: {e}")
        import traceback
        app.logger.error(traceback.format_exc())
        return jsonify({"error": str(e)}), 500

def art_arguments(params):
    if not isinstance(params, dict) or not re.fullmatch(r"[0-9]{1,6}", str(params.get("sample_id", ""))):
        raise ValueError("需要 1 至 6 位 KITTI 样本编号")
    sid = str(params["sample_id"]).zfill(6)
    if params.get("attack_method", "PGD") != "PGD" or params.get("defense_method", "SOR") != "SOR":
        raise ValueError("请刷新页面，使用 ART PGD 和组合防御")
    attack = params.get("attack_params", {})
    defense = params.get("defense_params", {})
    if not isinstance(attack, dict) or not isinstance(defense, dict):
        raise ValueError("参数格式错误")

    def number(group, key, default, low, high):
        value = group.get(key, default)
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"{key} 必须在 {low} 至 {high} 之间")
        if isinstance(default, int) and type(value) != int:
            raise ValueError(f"{key} 必须是整数")
        return value

    kernel = number(defense, "kernel_size", 5, 3, 15)
    if kernel % 2 == 0:
        raise ValueError("高斯核大小必须为奇数")
    options = {
        "pc-eps": number(attack, "epsilon", 0.3, 0.01, 0.5),
        "pc-ratio": number(attack, "perturb_ratio", 0.22, 0.05, 0.5),
        "eps-pixel": number(attack, "epsilon_image", 0.05, 0.001, 1) * 255,
        "step-pixel": number(attack, "step_size", 0.01, 0.001, 0.1) * 255,
        "steps": number(attack, "steps", 10, 1, 50),
        "sor-k": number(defense, "k", 20, 5, 50),
        "sor-std": number(defense, "std_ratio", 1.0, 0.5, 3),
        "kernel-size": kernel,
        "sigma": number(defense, "sigma", 1.0, 0.5, 5),
    }
    return sid, [item for key, value in options.items() for item in ("--" + key, str(value))]


def web_result(directory, sid):
    raw = json.loads((directory / sid / "result.json").read_text(encoding="utf-8"))
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    image = raw["attack"]["image"]
    pc = raw["attack"]["pointcloud"]
    stages = {"original": "clean", "attacked": "adversarial", "defended": "defended"}
    def artifact(key):
        path = Path(raw["artifacts"][key])
        if not (directory.parent / path).is_file():
            raise FileNotFoundError(path)
        return path.as_posix()

    return {
        "id": directory.name, "sample_id": sid, "mode": "real", "warnings": [],
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": "MVXNet", "art_version": raw["art_version"],
        "attack_method": "ART PGD + 点云随机符号扰动",
        "defense_method": "扫描线修复 + 自适应滤波 + 高斯模糊",
        "official_kitti_metric": report["official_kitti_metric"],
        "aggregate": report["aggregate"], "baseline": raw["baseline"],
        "attack_params": {"epsilon": pc["epsilon"], "perturb_ratio": pc["perturb_ratio"],
                          "steps": image["steps"], "step_size": image["eps_step_pixel"] / 255,
                          "epsilon_image": image["eps_pixel"] / 255},
        "defense_params": {**raw["defense"]["pointcloud"], **raw["defense"]["image"]},
        "predictions": {key: {"class": raw["predictions"][stage],
                              "confidence": max(raw["confidences"][stage])}
                        for key, stage in stages.items()},
        "metrics": raw["metrics"], **raw["validation"],
        "images": {**{key: artifact(key.replace("attacked", "adversarial") + "_detected")
                      for key in stages}, "comparison": artifact("pointcloud_3d")},
        "bevs": {key: artifact(key.replace("attacked", "adversarial") + "_bev") for key in stages},
    }


def run_art(directory, sid, options, samples=None):
    samples = samples or [sid]
    try:
        (directory / "samples.json").write_text(json.dumps(samples), encoding="utf-8")
        with GPU_LOCK:
            update_progress_file(directory, "running", 10, "正在运行 MVXNet 和 ART PGD")
            cmd = [sys.executable, "-E", "-X", "utf8", str(ART_SCRIPT), "--samples", *samples,
                   "--kitti", str(KITTI_DIR), "--out", str(directory), *options]
            log = directory / "experiment.log"
            with log.open("wb") as stream:
                process = subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=stream,
                                         stderr=subprocess.STDOUT, timeout=900 + 90 * len(samples))
            if process.returncode:
                lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
                reason = next((line for line in reversed(lines) if "FAILED:" in line),
                              lines[-1] if lines else "ART 进程退出")
                raise RuntimeError(reason[:400])
        update_progress_file(directory, "running", 95, "正在整理结果")
        result = web_result(directory, sid)
        tmp = directory / "result.tmp"
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(directory / "result.json")
        update_progress_file(directory, "completed", 100, "ART 实验完成")
    except Exception as exc:
        app.logger.exception("ART 实验失败")
        update_progress_file(directory, "failed", 0, str(exc))


@app.post("/api/experiment/run")
def run_experiment():
    try:
        params = request.get_json(silent=True)
        sid, options = art_arguments(params)
        size = params.get("batch_size", 1)
        if type(size) != int or not 1 <= size <= 200:
            raise ValueError("批量样本数必须是 1 到 200 的整数")
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    if not (KITTI_DIR / "training" / "velodyne" / f"{sid}.bin").is_file():
        return jsonify(error="样本不存在"), 404
    samples = sorted(f.stem for f in (KITTI_DIR / "training" / "velodyne").glob("*.bin")
                     if re.fullmatch("[0-9]{6}", f.stem) and f.stem >= sid)[:size]
    if len(samples) != size:
        return jsonify(error="所选起点之后样本不足"), 400
    directory = OUTPUTS_DIR / (sid + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
    directory.mkdir()
    update_progress_file(directory, "pending", 0, "等待 GPU")
    threading.Thread(target=run_art, args=(directory, sid, options, samples)).start()
    return jsonify(experiment_id=directory.name, script_path=ART_SCRIPT.relative_to(PROJECT_ROOT).as_posix(),
                   output_dir="outputs/" + directory.name)


@app.route('/api/experiment/<experiment_id>/progress', methods=['GET'])
def get_experiment_progress(experiment_id):
    """获取实验进度"""
    try:
        progress_file = OUTPUTS_DIR / experiment_id / "progress.json"
        
        if not progress_file.exists():
            return jsonify({
                "status": "pending",
                "progress": 0,
                "message": "等待启动"
            })
        
        with open(str(progress_file), 'r', encoding='utf-8') as f:
            progress_data = json.load(f)
        
        manifest = progress_file.parent / "samples.json"
        if progress_data["status"] == "running" and progress_data["progress"] == 10 and manifest.exists():
            size = len(json.loads(manifest.read_text(encoding="utf-8")))
            done = sum(1 for _ in progress_file.parent.glob("??????/result.json"))
            progress_data["progress"] = 10 + int(80 * done / size)
            progress_data["message"] = (f"已完成 {done}/{size} 个样本" if done < size
                                        else "正在计算 KITTI AP / mAP")
        return jsonify(progress_data)
    except Exception as e:
        app.logger.error(f"获取实验进度错误: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/experiment/<experiment_id>/result', methods=['GET'])
def get_experiment_result(experiment_id):
    """获取实验结果"""
    try:
        result_file = OUTPUTS_DIR / experiment_id / "result.json"
        
        if not result_file.exists():
            return jsonify({"error": "结果文件不存在"}), 404
        
        with open(str(result_file), 'r', encoding='utf-8') as f:
            result_data = json.load(f)
        
        return jsonify(result_data)
    except Exception as e:
        app.logger.error(f"获取实验结果错误: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    """获取历史实验列表"""
    try:
        experiments = []
        
        for exp_dir in sorted(OUTPUTS_DIR.iterdir(), reverse=True):
            if exp_dir.is_dir() and exp_dir.name not in ['preview_bevs', 'preview_images', 'pipeline_test', 'smoke_test', 'vis']:
                result_file = exp_dir / "result.json"
                
                if result_file.exists():
                    with open(str(result_file), 'r', encoding='utf-8') as f:
                        result_data = json.load(f)
                    
                    # 转换数据格式以匹配前端期望
                    transformed = transform_result_data(result_data, exp_dir.name)
                    experiments.append(transformed)
        
        return jsonify({"experiments": experiments})
    except Exception as e:
        app.logger.error(f"获取历史实验错误: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/history/<experiment_id>', methods=['GET'])
def get_history_detail(experiment_id):
    """获取历史实验详情"""
    try:
        result_file = OUTPUTS_DIR / experiment_id / "result.json"
        
        if not result_file.exists():
            return jsonify({"error": "实验结果不存在"}), 404
        
        with open(str(result_file), 'r', encoding='utf-8') as f:
            result_data = json.load(f)
        
        # 转换数据格式以匹配前端期望
        transformed = transform_result_data(result_data, experiment_id)
        
        return jsonify(transformed)
    except Exception as e:
        app.logger.error(f"获取历史实验详情错误: {e}")
        return jsonify({"error": str(e)}), 500

# ============= 辅助函数 =============

def update_progress_file(output_dir, status, progress, message):
    """更新实验进度文件（临时文件 + 原子替换，避免前端读到半截 JSON）"""
    try:
        progress_file = output_dir / "progress.json"
        progress_data = {
            "status": status,
            "progress": progress,
            "message": message,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        tmp_file = progress_file.with_suffix(".json.tmp")
        with open(str(tmp_file), 'w', encoding='utf-8') as f:
            json.dump(progress_data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_file), str(progress_file))
    except Exception as e:
        app.logger.error(f"更新进度错误: {e}")

def transform_result_data(result_data, experiment_id):
    """转换实验结果数据格式以匹配前端期望"""
    if "art_version" in result_data:
        return result_data
    exp_dir = OUTPUTS_DIR / experiment_id
    
    sample_id = result_data.get("sample_id", experiment_id.split('_')[0] if '_' in experiment_id else experiment_id)
    timestamp = result_data.get("timestamp", "")
    
    attack_method = result_data.get("attack_method")
    if not attack_method:
        attack = result_data.get("attack", {})
        if isinstance(attack, dict):
            pc_attack = attack.get("pointcloud", {})
            if isinstance(pc_attack, dict):
                attack_method = pc_attack.get("method")
    if not attack_method:
        attack_method = result_data.get("params", {}).get("attack_pointcloud", "Unknown")
    
    defense_method = result_data.get("defense_method")
    if not defense_method:
        defense = result_data.get("defense", {})
        if isinstance(defense, dict):
            pc_defense = defense.get("pointcloud", {})
            if isinstance(pc_defense, dict):
                defense_method = pc_defense.get("method")
    if not defense_method:
        defense_method = result_data.get("params", {}).get("defense_image", "Unknown")
    
    attack_params = result_data.get("attack_params", {})
    if not attack_params:
        attack = result_data.get("attack", {})
        if isinstance(attack, dict):
            pc_attack = attack.get("pointcloud", {})
            img_attack = attack.get("image", {})
            if isinstance(pc_attack, dict):
                attack_params.update(pc_attack)
            if isinstance(img_attack, dict):
                attack_params.update(img_attack)
    
    defense_params = result_data.get("defense_params", {})
    if not defense_params:
        defense = result_data.get("defense", {})
        if isinstance(defense, dict):
            pc_defense = defense.get("pointcloud", {})
            img_defense = defense.get("image", {})
            if isinstance(pc_defense, dict):
                defense_params.update(pc_defense)
            if isinstance(img_defense, dict):
                defense_params.update(img_defense)
    
    transformed = {
        "id": result_data.get("id", experiment_id),
        "sample_id": sample_id,
        "timestamp": timestamp,
        "attack_method": attack_method,
        "defense_method": defense_method,
        "attack_params": attack_params,
        "defense_params": defense_params,
    }
    
    if "predictions" in result_data:
        transformed["predictions"] = result_data["predictions"]
    elif "results" in result_data:
        results = result_data["results"]
        transformed["predictions"] = {
            "original": {
                "class": results.get("clean", {}).get("prediction", "-"),
                "confidence": results.get("clean", {}).get("confidence", 0)
            },
            "attacked": {
                "class": results.get("adversarial", {}).get("prediction", "-"),
                "confidence": results.get("adversarial", {}).get("confidence", 0)
            },
            "defended": {
                "class": results.get("defended", {}).get("prediction", "-"),
                "confidence": results.get("defended", {}).get("confidence", 0)
            }
        }
    else:
        transformed["predictions"] = {
            "original": {
                "class": result_data.get("clean", {}).get("prediction", "-"),
                "confidence": result_data.get("clean", {}).get("confidence", 0)
            },
            "attacked": {
                "class": result_data.get("adversarial", {}).get("prediction", "-"),
                "confidence": result_data.get("adversarial", {}).get("confidence", 0)
            },
            "defended": {
                "class": result_data.get("defended", {}).get("prediction", "-"),
                "confidence": result_data.get("defended", {}).get("confidence", 0)
            }
        }
    
    attack_success = result_data.get("attack_success")
    if attack_success is None:
        validation = result_data.get("validation", {})
        if isinstance(validation, dict):
            attack_success = validation.get("attack_success", False)
    transformed["attack_success"] = bool(attack_success) if attack_success is not None else False
    
    defense_success = result_data.get("defense_success")
    if defense_success is None:
        validation = result_data.get("validation", {})
        if isinstance(validation, dict):
            defense_success = validation.get("defense_success", False)
    transformed["defense_success"] = bool(defense_success) if defense_success is not None else False
    
    if "metrics" in result_data:
        transformed["metrics"] = result_data["metrics"]
    
    if "images" in result_data and result_data["images"]:
        transformed["images"] = result_data["images"]
    else:
        original_img = ""
        attacked_img = ""
        defended_img = ""
        comparison_img = ""
        
        if (exp_dir / "original_image.png").exists():
            original_img = f"{experiment_id}/original_image.png"
        elif (exp_dir / f"{sample_id}_clean_image.png").exists():
            original_img = f"{experiment_id}/{sample_id}_clean_image.png"
        
        if (exp_dir / "attacked_image.png").exists():
            attacked_img = f"{experiment_id}/attacked_image.png"
        elif (exp_dir / f"{sample_id}_attacked_image.png").exists():
            attacked_img = f"{experiment_id}/{sample_id}_attacked_image.png"
        
        if (exp_dir / "defended_image.png").exists():
            defended_img = f"{experiment_id}/defended_image.png"
        elif (exp_dir / f"{sample_id}_defended_image.png").exists():
            defended_img = f"{experiment_id}/{sample_id}_defended_image.png"
        
        if (exp_dir / "results_comparison.png").exists():
            comparison_img = f"{experiment_id}/results_comparison.png"
        
        transformed["images"] = {
            "original": original_img,
            "attacked": attacked_img,
            "defended": defended_img,
            "comparison": comparison_img
        }
    
    if "bevs" in result_data and result_data["bevs"]:
        transformed["bevs"] = result_data["bevs"]
    else:
        original_bev = ""
        attacked_bev = ""
        defended_bev = ""
        
        if (exp_dir / "original_bev.png").exists():
            original_bev = f"{experiment_id}/original_bev.png"
        elif (exp_dir / f"{sample_id}_clean_pointcloud.png").exists():
            original_bev = f"{experiment_id}/{sample_id}_clean_pointcloud.png"
        
        if (exp_dir / "attacked_bev.png").exists():
            attacked_bev = f"{experiment_id}/attacked_bev.png"
        elif (exp_dir / f"{sample_id}_attacked_pointcloud.png").exists():
            attacked_bev = f"{experiment_id}/{sample_id}_attacked_pointcloud.png"
        
        if (exp_dir / "defended_bev.png").exists():
            defended_bev = f"{experiment_id}/defended_bev.png"
        elif (exp_dir / f"{sample_id}_defended_pointcloud.png").exists():
            defended_bev = f"{experiment_id}/{sample_id}_defended_pointcloud.png"
        
        transformed["bevs"] = {
            "original": original_bev,
            "attacked": attacked_bev,
            "defended": defended_bev
        }
    
    return transformed

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
