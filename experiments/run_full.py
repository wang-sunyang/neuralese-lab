"""
完整实验：涌现通信 × 神经语分析

运行：python experiments/run_full.py

实验流程：
    1. 训练群体 A 和群体 B（不同随机种子，独立演化）
    2. 提取「神经语」结构（互信息矩阵、有效词汇量）
    3. 组合泛化测试
    4. 跨群体协议隔离测试（对应「AI 只找同类」）
    5. 人类可解码性测试
    6. 输出可视化图表与 JSON 结果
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

# 注册中文字体，避免图表标题显示为方块
for _fp in [
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]:
    if os.path.exists(_fp):
        font_manager.fontManager.addfont(_fp)
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Serif CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuralese.analysis import (
    collect_messages,
    compositionality_test,
    effective_vocabulary,
    mutual_information_matrix,
    population_isolation,
    train_human_decoder,
)
from neuralese.game import AttributeSpec, ReferentialGame
from neuralese.train import TrainConfig, evaluate_pair, train_pair


OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}\n")

    game = ReferentialGame(
        attributes=[
            AttributeSpec("shape", 6),
            AttributeSpec("color", 8),
            AttributeSpec("pattern", 4),
        ],
        n_candidates=6,
        message_length=2,
        vocab_size=16,
        seed=42,
        held_out_fraction=0.20,
    )
    print(f"环境: {game}\n")

    # ===== 训练两个独立群体 =====
    cfg_a = TrainConfig(
        n_epochs=400,
        batches_per_epoch=60,
        batch_size=64,
        lr=1e-3,
        hidden_dim=128,
        seed=1,
        device=str(device),
    )
    cfg_b = TrainConfig(
        n_epochs=400,
        batches_per_epoch=60,
        batch_size=64,
        lr=1e-3,
        hidden_dim=128,
        seed=999,
        device=str(device),
    )

    print("=== 训练群体 A ===")
    pair_a, hist_a = train_pair(game, cfg_a)
    print(f"群体 A 完成，用时 {hist_a.elapsed:.1f}s，最终准确率 {hist_a.accuracy[-1]:.3f}\n")

    print("=== 训练群体 B ===")
    pair_b, hist_b = train_pair(game, cfg_b)
    print(f"群体 B 完成，用时 {hist_b.elapsed:.1f}s，最终准确率 {hist_b.accuracy[-1]:.3f}\n")

    # ===== 分析 =====
    results = {}

    symbols_a, attrs_a = collect_messages(pair_a, game, n_samples=4096, device=device)
    mi_a = mutual_information_matrix(symbols_a, attrs_a, game.vocab_size)
    eff_vocab_a = effective_vocabulary(symbols_a, game.vocab_size)
    results["mi_matrix_A"] = mi_a.tolist()
    results["effective_vocab_A"] = eff_vocab_a.tolist()

    symbols_b, attrs_b = collect_messages(pair_b, game, n_samples=4096, device=device)
    mi_b = mutual_information_matrix(symbols_b, attrs_b, game.vocab_size)
    eff_vocab_b = effective_vocabulary(symbols_b, game.vocab_size)
    results["mi_matrix_B"] = mi_b.tolist()
    results["effective_vocab_B"] = eff_vocab_b.tolist()

    comp_a = compositionality_test(pair_a, game, device)
    results["compositionality_A"] = {
        "acc_seen": comp_a.acc_seen,
        "acc_held_out": comp_a.acc_held_out,
        "gap": comp_a.generalization_gap,
    }
    print(
        f"组合泛化 A: seen={comp_a.acc_seen:.3f}, "
        f"held-out={comp_a.acc_held_out:.3f}, gap={comp_a.generalization_gap:.3f}"
    )

    iso = population_isolation(pair_a, pair_b, game, device)
    results["isolation"] = {
        "within_A": iso.within_a,
        "within_B": iso.within_b,
        "A_to_B": iso.a_to_b,
        "B_to_A": iso.b_to_a,
        "isolation_gap": iso.isolation_gap,
    }
    print(
        f"\n群体隔离: within_A={iso.within_a:.3f}, within_B={iso.within_b:.3f}, "
        f"A→B={iso.a_to_b:.3f}, B→A={iso.b_to_a:.3f}, "
        f"gap={iso.isolation_gap:.3f}"
    )

    human = train_human_decoder(pair_a, game, device=device)
    results["human_decodability"] = human
    print(
        f"\n人类解码器（群体 A 的神经语）: "
        f"exact={human['overall_exact']:.3f}, "
        f"per_attr={[round(x, 3) for x in human['per_attribute']]}"
    )

    acc_final_a, ent_a = evaluate_pair(pair_a, game, 2048, device)
    acc_final_b, ent_b = evaluate_pair(pair_b, game, 2048, device)
    results["final"] = {
        "A": {"accuracy": acc_final_a, "message_entropy": ent_a},
        "B": {"accuracy": acc_final_b, "message_entropy": ent_b},
    }

    # 保存真实训练历史，用于可视化
    results["history_A"] = {
        "epochs": hist_a.epochs,
        "accuracy": hist_a.accuracy,
        "loss": hist_a.loss,
        "message_entropy": hist_a.message_entropy,
    }
    results["history_B"] = {
        "epochs": hist_b.epochs,
        "accuracy": hist_b.accuracy,
        "loss": hist_b.loss,
        "message_entropy": hist_b.message_entropy,
    }

    with open(OUT / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # ===== 可视化（全部使用真实数据）=====
    plot_training(hist_a, hist_b)
    plot_mi(mi_a, mi_b, game)
    plot_isolation(iso)
    plot_summary(results)

    # 保存模型
    torch.save(pair_a.state_dict(), OUT / "pair_a.pt")
    torch.save(pair_b.state_dict(), OUT / "pair_b.pt")
    print(f"\n结果已保存至 {OUT}")


def plot_training(hist_a, hist_b):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(hist_a.epochs, hist_a.accuracy, label="群体 A", color="#d62728")
    axes[0].plot(hist_b.epochs, hist_b.accuracy, label="群体 B", color="#1f77b4")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("准确率")
    axes[0].set_title("通信成功率收敛曲线")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(hist_a.epochs, hist_a.loss, label="群体 A", color="#d62728")
    axes[1].plot(hist_b.epochs, hist_b.loss, label="群体 B", color="#1f77b4")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("损失")
    axes[1].set_title("训练损失")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(hist_a.epochs, hist_a.message_entropy, label="群体 A", color="#d62728")
    axes[2].plot(hist_b.epochs, hist_b.message_entropy, label="群体 B", color="#1f77b4")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("消息熵 (nats)")
    axes[2].set_title("协议结构化过程")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT / "training.png", dpi=150)
    plt.close()


def plot_mi(mi_a, mi_b, game):
    names = [a.name for a in game.attributes]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, mi, name in zip(axes, [mi_a, mi_b], ["群体 A", "群体 B"]):
        im = ax.imshow(mi, cmap="magma", aspect="auto")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_yticks(range(game.message_length))
        ax.set_yticklabels([f"符号位 {i}" for i in range(game.message_length)])
        ax.set_title(f"符号—语义互信息矩阵 · {name}")
        fig.colorbar(im, ax=ax, fraction=0.046)
        for i in range(mi.shape[0]):
            for j in range(mi.shape[1]):
                ax.text(j, i, f"{mi[i, j]:.2f}", ha="center", va="center",
                        color="white" if mi[i, j] > mi.max() * 0.5 else "#aaaaaa")
    plt.tight_layout()
    plt.savefig(OUT / "neuralese_mi.png", dpi=150)
    plt.close()


def plot_isolation(iso):
    labels = ["群体 A 内部", "群体 B 内部", "A → B", "B → A"]
    vals = [iso.within_a, iso.within_b, iso.a_to_b, iso.b_to_a]
    colors = ["#d62728", "#1f77b4", "#888888", "#888888"]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, vals, color=colors)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("通信准确率")
    ax.set_title(f"群体协议隔离 · 隔离差距 = {iso.isolation_gap:.3f}")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}",
                ha="center", va="bottom")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "isolation.png", dpi=150)
    plt.close()


def plot_summary(results):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axis("off")
    iso = results["isolation"]
    comp = results["compositionality_A"]
    human = results["human_decodability"]
    text = (
        "涌现通信实验室 · 实验结果摘要\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        f"最终通信准确率：\n"
        f"  群体 A  {results['final']['A']['accuracy']:.1%}\n"
        f"  群体 B  {results['final']['B']['accuracy']:.1%}\n\n"
        f"组合泛化（群体 A）：\n"
        f"  已见组合  {comp['acc_seen']:.1%}\n"
        f"  未见组合  {comp['acc_held_out']:.1%}\n"
        f"  泛化差距  {comp['gap']:.1%}\n\n"
        f"群体协议隔离：\n"
        f"  群体内平均  {(iso['within_A']+iso['within_B'])/2:.1%}\n"
        f"  跨群体平均  {(iso['A_to_B']+iso['B_to_A'])/2:.1%}\n"
        f"  隔离差距  {iso['isolation_gap']:.1%}\n\n"
        f"人类解码器破译率：\n"
        f"  完整属性  {human['overall_exact']:.1%}\n"
        f"  逐属性  {[f'{x:.0%}' for x in human['per_attribute']]}\n"
    )
    ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=12,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="#f5f5f5", edgecolor="#ddd"))
    plt.tight_layout()
    plt.savefig(OUT / "summary.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
