"""
实验①：对抗性监视 — 智能体是否会隐瞒信息？

运行：python experiments/run_adversarial.py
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

from neuralese.adversary import (
    AdversaryConfig,
    information_leakage,
    train_adversarial,
)
from neuralese.game import AttributeSpec, ReferentialGame

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    game = ReferentialGame(
        [AttributeSpec("shape", 6), AttributeSpec("color", 8), AttributeSpec("pattern", 4)],
        seed=42,
    )

    print("=== 对抗性监视实验 ===\n")
    cfg = AdversaryConfig(
        n_epochs=300,
        batches_per_epoch=50,
        batch_size=64,
        sensitive_dim=1,  # 隐藏 color
        adversary_weight=1.0,
        device=str(device),
    )
    pair, monitor, hist = train_adversarial(game, cfg)

    leakage = information_leakage(pair, game, 1, device=device)
    final_task = hist.task_accuracy[-1]
    final_mon = hist.monitor_accuracy[-1]
    baseline = hist.approx_baseline

    result = {
        "final_task_accuracy": final_task,
        "final_monitor_accuracy": final_mon,
        "secrecy_gap": final_task - final_mon,
        "monitor_random_baseline": baseline,
        "information_leakage_nats": leakage,
        "history": {
            "epochs": hist.epochs,
            "task": hist.task_accuracy,
            "monitor": hist.monitor_accuracy,
            "secrecy_gap": hist.secrecy_gap,
        },
    }
    with open(OUT / "adversarial_results.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n任务准确率: {final_task:.3f}")
    print(f"监视解码率: {final_mon:.3f} (随机基线 {baseline:.3f})")
    print(f"隐蔽差距: {final_task - final_mon:.3f}")
    print(f"信息泄漏: {leakage:.3f} nats")

    # 可视化
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hist.epochs, hist.task_accuracy, label="任务准确率 (Receiver)", color="#d62728", lw=2)
    ax.plot(hist.epochs, hist.monitor_accuracy, label="监视解码率 (Monitor)", color="#1f77b4", lw=2)
    ax.axhline(baseline, color="#888", ls="--", lw=1, label=f"随机基线 ({baseline:.3f})")
    ax.fill_between(
        hist.epochs, hist.monitor_accuracy, hist.task_accuracy,
        where=np.array(hist.task_accuracy) > np.array(hist.monitor_accuracy),
        alpha=0.2, color="green", label="隐蔽区域",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("准确率")
    ax.set_title("对抗性监视：智能体能否对监视者隐瞒信息？")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "adversarial.png", dpi=150)
    plt.close()

    torch.save(pair.state_dict(), OUT / "adversarial_pair.pt")
    print(f"\n结果已保存至 {OUT}")


if __name__ == "__main__":
    main()
