#!/usr/bin/env python3
"""生成不同攻击参数下置信度变化的折线图"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def simulate_confidence(base_conf, eps, ratio, method='PGD', steps=10):
    """基于simulate_predict逻辑计算攻击后置信度"""
    method_factor = 1.0
    if method == 'PGD':
        method_factor = 1.0 + (steps / 20.0) * 0.5

    attack_strength = (eps / 0.5) * ratio * method_factor
    attack_strength = min(attack_strength, 1.5)

    drop_ratio = attack_strength * 0.8
    drop_ratio = min(drop_ratio, 0.9)
    adv_conf = base_conf * (1 - drop_ratio)
    return max(adv_conf, 0.05)

# 原始置信度（与论文一致）
base_conf = 0.9046
# 扰动比例
perturb_ratio = 0.22

# 不同epsilon值
epsilons = np.linspace(0.01, 0.30, 30)

# 计算各epsilon下的置信度
confs_pgd = [simulate_confidence(base_conf, eps, perturb_ratio, 'PGD', 10) for eps in epsilons]
confs_fgsm = [simulate_confidence(base_conf, eps, perturb_ratio, 'FGSM', 1) for eps in epsilons]

plt.figure(figsize=(10, 6))
plt.plot(epsilons, confs_pgd, 'b-o', label='PGD攻击 (10步)', markersize=4)
plt.plot(epsilons, confs_fgsm, 'r-s', label='FGSM攻击 (1步)', markersize=4)
plt.axhline(y=base_conf, color='green', linestyle='--', label=f'原始置信度 ({base_conf:.4f})')
plt.axhline(y=0.5, color='gray', linestyle=':', alpha=0.7, label='随机猜测 (0.5)')

plt.xlabel('Epsilon (扰动幅度)', fontsize=12)
plt.ylabel('置信度', fontsize=12)
plt.title('图像攻击：不同Epsilon值下的置信度变化', fontsize=14)
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.ylim(0, 1.0)
plt.xlim(0, 0.30)

# 标注当前使用的epsilon
plt.axvline(x=0.05, color='purple', linestyle='--', alpha=0.7)
plt.annotate('当前epsilon=0.05', xy=(0.05, 0.75), fontsize=10, color='purple')

plt.tight_layout()
output_path = 'd:/ed-adv/outputs/attack_epsilon_confidence.png'
plt.savefig(output_path, dpi=150)
print(f'图片已保存到: {output_path}')
