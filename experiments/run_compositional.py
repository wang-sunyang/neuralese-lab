"""
实验②：组合性语言强化 — 逼出真正的语言结构？

运行：python experiments/run_compositional.py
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
from neuralese.compositional import (
    CompositionalConfig,
    compare_compositionality,
    train_with_compositional_pressure,
)
from neuralese.game import AttributeSpec, ReferentialGame
from neuralese.train import TrainConfig, train_pair

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    game = ReferentialGame(
        [AttributeSpec("shape", 6), AttributeSpec("color", 8), AttributeSpec("pattern", 4)],
        seed=42,
        held_out_fraction=0.2,
    )

    print("=== 组合性语言强化实验 ===\n")

    # 基线协议
    print("训练基线协议...")
    base_cfg = TrainConfig(n_epochs=300, batches_per_epoch=50, seed=1, device=str(device))
    baseline, _ = train_pair(game, base_cfg)

    # 强化协议（带解耦压力）
    print("\n训练解耦强化协议...")
    cfg = CompositionalConfig(n_epochs=300, batches_per_epoch=50, seed=1, device=str(device))
    enforced, dis_losses = train_with_compositional_pressure(game, cfg)

    # 对比
    result = compare_compositionality(baseline, enforced, game, device)
    print(f"\n基线: seen={result.baseline_acc_seen:.3f}, held={result.baseline_acc_held:.3f}, gap={result.baseline_gap:.3f}")
    print(f"强化: seen={result.enforced_acc_seen:.3f}, held={result.enforced_acc_held:.3f}, gap={result.enforced_gap:.3f}")
    print(f"泛化差距改善: {result.improvement:.3f}")

    data = {
        "baseline": {
            "acc_seen": result.baseline_acc_seen,
            "acc_held": result.baseline_acc_held,
            "gap": result.baseline_gap,
        },
        "enforced": {
            "acc_seen": result.enforced_acc_seen,
            "acc_held": result.enforced_acc_held,
            "gap": result.enforced_gap,
        },
        "improvement": result.improvement,
        "disentanglement_loss": dis_losses,
    }
    with open(OUT / "compositional_results.json", "w") as f:
        json.dump(data, f, indent=2)

    # 可视化
    labels = ["基线-已见", "基线-未见", "强化-已见", "强化-未见"]
    vals = [
        result.baseline_acc_seen, result.baseline_acc_held,
        result.enforced_acc_seen, result.enforced_acc_held,
    ]
    colors = ["#1f77b4", "#aec7e8", "#d62728", "#ff9896"]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, vals, color=colors)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("通信准确率")
    ax.set_title(f"组合泛化对比 · 差距改善 {result.improvement:.1%}")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v+0.02, f"{v:.3f}", ha="center", va="bottom")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "compositional.png", dpi=150)
    plt.close()

    torch.save(enforced.state_dict(), OUT / "compositional_pair.pt")
    print(f"\n结果已保存至 {OUT}")


if __name__ == "__main__":
    main()
