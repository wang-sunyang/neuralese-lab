"""
实验④：神经语因果可解释性 — 逆向工程神经语的语法

运行：python experiments/run_causal.py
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

from neuralese.agents import AgentPair
from neuralese.causal import (
    forced_symbol_intervention,
    probe_comparison,
    symbol_ablation,
)
from neuralese.game import AttributeSpec, ReferentialGame
from neuralese.train import TrainConfig, evaluate_pair, train_pair

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    game = ReferentialGame(
        [AttributeSpec("shape", 6), AttributeSpec("color", 8), AttributeSpec("pattern", 4)],
        seed=42,
    )

    print("=== 神经语因果可解释性实验 ===\n")
    print("训练分析用的智能体...")
    cfg = TrainConfig(n_epochs=300, batches_per_epoch=50, seed=1, device=str(device))
    pair, _ = train_pair(game, cfg)

    base_acc, _ = evaluate_pair(pair, game, 1024, device)
    print(f"基线准确率: {base_acc:.3f}")

    # 因果干预
    print("\n执行符号强制干预...")
    intervention = forced_symbol_intervention(pair, game, 0, n_samples=2048, device=device)

    # 符号消融
    print("执行符号消融实验...")
    ablated = symbol_ablation(pair, game, n_samples=1024, device=device)
    importance = base_acc - ablated
    print(f"符号位重要性: {[round(x, 3) for x in importance]}")

    # 探针对比
    print("训练线性/非线性探针...")
    probes = probe_comparison(pair, game, n_samples=4096, device=device)
    print(f"线性探针: {probes['linear']}")
    print(f"非线性探针: {probes['nonlinear']}")

    data = {
        "baseline_accuracy": base_acc,
        "intervention_matrix": intervention.tolist(),
        "ablation_accuracy": ablated.tolist(),
        "symbol_importance": importance.tolist(),
        "linear_probe": probes["linear"],
        "nonlinear_probe": probes["nonlinear"],
    }
    with open(OUT / "causal_results.json", "w") as f:
        json.dump(data, f, indent=2)

    # 可视化1: 干预矩阵热力图
    names = [a.name for a in game.attributes]
    fig, axes = plt.subplots(1, game.message_length, figsize=(6 * game.message_length, 4))
    if game.message_length == 1:
        axes = [axes]
    for l, ax in enumerate(axes):
        im = ax.imshow(intervention[l], cmap="viridis", aspect="auto", vmin=0, vmax=1)
        ax.set_xlabel("属性")
        ax.set_ylabel(f"强制符号值 (符号位 {l})")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_title(f"符号位 {l} 的因果干预效应")
        fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(OUT / "causal_intervention.png", dpi=150)
    plt.close()

    # 可视化2: 消融重要性 + 探针对比
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    slots = [f"符号位 {i}" for i in range(len(importance))]
    axes[0].bar(slots, importance, color="#d62728")
    axes[0].set_ylabel("准确率下降")
    axes[0].set_title("符号消融：各符号位的因果重要性")
    axes[0].grid(axis="y", alpha=0.3)

    probe_labels = list(probes["linear"].keys())
    linear_vals = [probes["linear"][k] for k in probe_labels]
    nonlinear_vals = [probes["nonlinear"][k] for k in probe_labels]
    x = np.arange(len(probe_labels))
    axes[1].bar(x - 0.2, linear_vals, 0.4, label="线性探针", color="#1f77b4")
    axes[1].bar(x + 0.2, nonlinear_vals, 0.4, label="非线性探针", color="#d62728")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(probe_labels)
    axes[1].set_ylabel("解码准确率")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("线性 vs 非线性探针")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "causal_probes.png", dpi=150)
    plt.close()

    torch.save(pair.state_dict(), OUT / "causal_pair.pt")
    print(f"\n结果已保存至 {OUT}")


if __name__ == "__main__":
    main()
