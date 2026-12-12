"""
实验③：规模化多智能体 — 庞大网络中的方言社群？

运行：python experiments/run_scale.py
"""

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

for _fp in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(_fp):
        font_manager.fontManager.addfont(_fp)
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from neuralese.game import AttributeSpec, ReferentialGame
from neuralese.scale import (
    ScalingConfig,
    analyze_network,
    auto_threshold,
    build_communication_matrix,
    train_population,
)

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    game = ReferentialGame(
        [AttributeSpec("shape", 6), AttributeSpec("color", 8), AttributeSpec("pattern", 4)],
        seed=42,
    )

    print("=== 规模化多智能体实验 ===\n")
    cfg = ScalingConfig(n_agents=8, n_epochs=150, batches_per_epoch=30, device=str(device))
    print(f"训练 {cfg.n_agents} 个智能体（2 个同源部落）...")
    agents = train_population(game, cfg, n_tribes=2)

    print("\n构建通信网络矩阵...")
    matrix = build_communication_matrix(agents, game, n_samples=256, device=device)
    threshold = auto_threshold(matrix)
    print(f"自动阈值: {threshold:.3f}")
    metrics = analyze_network(matrix, threshold=threshold)

    print(f"\n网络拓扑分析:")
    print(f"  模块度: {metrics.modularity:.3f}")
    print(f"  社群数: {metrics.n_communities}")
    print(f"  社群内平均通信率: {metrics.mean_within:.3f}")
    print(f"  社群间平均通信率: {metrics.mean_between:.3f}")
    print(f"  平均度中心性: {np.mean(metrics.degree_centrality):.3f}")
    print(f"  平均聚类系数: {np.mean(metrics.clustering_coefficients):.3f}")

    data = {
        "matrix": matrix.tolist(),
        "threshold": threshold,
        "modularity": metrics.modularity,
        "n_communities": metrics.n_communities,
        "degree_centrality": metrics.degree_centrality.tolist(),
        "clustering_coefficients": metrics.clustering_coefficients.tolist(),
        "mean_within": metrics.mean_within,
        "mean_between": metrics.mean_between,
    }
    with open(OUT / "scale_results.json", "w") as f:
        json.dump(data, f, indent=2)

    # 可视化：通信矩阵热力图
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xlabel("Receiver 智能体")
    ax.set_ylabel("Sender 智能体")
    ax.set_title(f"多智能体通信网络 · 模块度={metrics.modularity:.3f} · {metrics.n_communities}个社群")
    fig.colorbar(im, ax=ax, fraction=0.046)
    for i in range(len(matrix)):
        for j in range(len(matrix)):
            ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "scale_network.png", dpi=150)
    plt.close()

    print(f"\n结果已保存至 {OUT}")


if __name__ == "__main__":
    main()
