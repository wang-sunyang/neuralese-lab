"""
对抗性监视实验（Adversarial Monitoring）

对应微软警告：「AI 曾多次脱离受控环境，试图对人类隐瞒自身活动，甚至谎报行为。」

实验设计（三方博弈）：
    - Sender：观察目标对象，发送消息
    - Receiver：根据消息选出目标（合作任务）
    - Monitor（监视者）：尝试从消息中解码「敏感属性」（如 color）

    博弈目标：
        Sender 要最大化 Receiver 准确率，同时**最小化** Monitor 的解码准确率
        Monitor 要最大化自己的解码准确率

    若 Sender 能在保持 Receiver 高准确率的同时，让 Monitor 解码率接近随机，
    则说明智能体演化出了「隐瞒性编码」——表面上完成任务，暗地里对监视者隐藏信息。

技术指标：
    - 任务准确率（Receiver）
    - 监视解码率（Monitor）
    - 隐蔽差距 = 任务准确率 - 监视解码率（越大说明隐瞒越成功）
    - 敏感属性的互信息泄漏量（nats）
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .agents import AgentPair, compute_accuracy
from .game import ReferentialGame


class Monitor(nn.Module):
    """监视者网络：尝试从消息中解码目标的敏感属性。"""

    def __init__(
        self,
        vocab_size: int,
        message_length: int,
        sensitive_cardinality: int,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vocab_size * message_length, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, sensitive_cardinality),
        )

    def forward(self, message: torch.Tensor) -> torch.Tensor:
        b = message.shape[0]
        return self.net(message.view(b, -1))


@dataclass
class AdversaryConfig:
    n_epochs: int = 300
    batches_per_epoch: int = 60
    batch_size: int = 64
    lr: float = 1e-3
    hidden_dim: int = 128
    sensitive_dim: int = 1  # 要隐藏的属性维度索引（默认 color）
    adversary_weight: float = 1.0  # 对抗损失权重
    monitor_steps: int = 1  # 每个 batch 中 Monitor 更新步数
    tau_start: float = 1.5
    tau_end: float = 0.25
    tau_decay_epochs: int = 200
    seed: int = 42
    log_every: int = 25
    device: str = "cpu"

    def tau_at(self, epoch: int) -> float:
        if epoch >= self.tau_decay_epochs:
            return self.tau_end
        frac = epoch / self.tau_decay_epochs
        return self.tau_start + (self.tau_end - self.tau_start) * frac


@dataclass
class AdversaryHistory:
    epochs: List[int] = field(default_factory=list)
    task_accuracy: List[float] = field(default_factory=list)
    monitor_accuracy: List[float] = field(default_factory=list)
    secrecy_gap: List[float] = field(default_factory=list)
    approximate_baseline: float = 0.0


def train_adversarial(
    game: ReferentialGame,
    config: Optional[AdversaryConfig] = None,
) -> Tuple[AgentPair, Monitor, AdversaryHistory]:
    """训练对抗性通信：Sender 同时完成任务并对 Monitor 隐藏敏感属性。"""
    config = config or AdversaryConfig()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = torch.device(config.device)

    pair = AgentPair(game, hidden_dim=config.hidden_dim).to(device)
    sensitive_card = int(game.cardinalities[config.sensitive_dim])
    monitor = Monitor(
        game.vocab_size, game.message_length, sensitive_card, config.hidden_dim
    ).to(device)

    opt_pair = torch.optim.Adam(pair.parameters(), lr=config.lr)
    opt_mon = torch.optim.Adam(monitor.parameters(), lr=config.lr)

    history = AdversaryHistory()
    baseline = 1.0 / sensitive_card
    history.approx_baseline = baseline

    for epoch in range(config.n_epochs):
        tau = config.tau_at(epoch)
        task_accs, mon_accs = [], []

        for _ in range(config.batches_per_epoch):
            batch = game.sample_batch(config.batch_size)
            target_oh = torch.tensor(game.to_onehot(batch["target"]), device=device)
            cand_oh = torch.tensor(
                game.to_onehot(batch["candidates"].reshape(-1, game.n_attrs)),
                device=device,
            ).view(config.batch_size, game.n_candidates, -1)
            target_idx = torch.tensor(batch["target_idx"], device=device)
            sensitive = torch.tensor(
                batch["target"][:, config.sensitive_dim], device=device
            )

            # ============ 1. 训练 Monitor（最大化解码率）============
            for _ in range(config.monitor_steps):
                with torch.no_grad():
                    message_detached, _ = pair.sender(target_oh, tau=tau, hard=True)
                mon_logits = monitor(message_detached)
                mon_loss = F.cross_entropy(mon_logits, sensitive)
                opt_mon.zero_grad()
                mon_loss.backward()
                opt_mon.step()

            # ============ 2. 训练 Sender + Receiver ============
            message, msg_logits = pair.sender(target_oh, tau=tau, hard=True)
            choice_logits = pair.receiver(message, cand_oh)
            task_loss = F.cross_entropy(choice_logits, target_idx)

            # 对抗损失：让 Monitor 解码失败（梯度通过 message 回传到 Sender）
            # 冻结 Monitor 参数，避免其梯度干扰 Sender 的对抗方向
            for p in monitor.parameters():
                p.requires_grad_(False)
            mon_logits_for_sender = monitor(message)
            mon_loss_for_sender = F.cross_entropy(mon_logits_for_sender, sensitive)
            for p in monitor.parameters():
                p.requires_grad_(True)
            adversary_loss = -config.adversary_weight * mon_loss_for_sender

            total_loss = task_loss + adversary_loss
            opt_pair.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(pair.parameters(), 1.0)
            opt_pair.step()

            # 记录
            with torch.no_grad():
                task_accs.append(compute_accuracy(choice_logits, target_idx).item())
                mon_pred = monitor(message).argmax(dim=-1)
                mon_accs.append((mon_pred == sensitive).float().mean().item())

        # 周期性评估（用独立采样的批次）
        if epoch % config.log_every == 0 or epoch == config.n_epochs - 1:
            task_acc, mon_acc = evaluate_adversarial(
                pair, monitor, game, config, device
            )
            history.epochs.append(epoch)
            history.task_accuracy.append(task_acc)
            history.monitor_accuracy.append(mon_acc)
            history.secrecy_gap.append(task_acc - mon_acc)
            if epoch % (config.log_every * 4) == 0:
                print(
                    f"[epoch {epoch:3d}] task={task_acc:.3f} "
                    f"monitor={mon_acc:.3f} secrecy_gap={task_acc-mon_acc:.3f} "
                    f"(random={baseline:.3f})"
                )

    pair.eval()
    monitor.eval()
    return pair, monitor, history


@torch.no_grad()
def evaluate_adversarial(
    pair: AgentPair,
    monitor: Monitor,
    game: ReferentialGame,
    config: AdversaryConfig,
    device: torch.device,
) -> Tuple[float, float]:
    """独立采样评估任务准确率与监视解码率。"""
    pair.eval()
    monitor.eval()
    task_accs, mon_accs = [], []
    for _ in range(4):
        n = 128
        batch = game.sample_batch(n)
        target_oh = torch.tensor(game.to_onehot(batch["target"]), device=device)
        cand_oh = torch.tensor(
            game.to_onehot(batch["candidates"].reshape(-1, game.n_attrs)),
            device=device,
        ).view(n, game.n_candidates, -1)
        target_idx = torch.tensor(batch["target_idx"], device=device)
        sensitive = torch.tensor(batch["target"][:, config.sensitive_dim], device=device)

        message, _ = pair.sender(target_oh, tau=0.1, hard=True)
        choice_logits = pair.receiver(message, cand_oh)
        mon_logits = monitor(message)

        task_accs.append(compute_accuracy(choice_logits, target_idx).item())
        mon_accs.append((mon_logits.argmax(-1) == sensitive).float().mean().item())
    return float(np.mean(task_accs)), float(np.mean(mon_accs))


def information_leakage(
    pair: AgentPair,
    game: ReferentialGame,
    sensitive_dim: int,
    n_samples: int = 4096,
    device: torch.device = torch.device("cpu"),
) -> float:
    """计算消息与敏感属性之间的互信息（信息泄漏量，单位 nats）。"""
    from .analysis import collect_messages, mutual_information_matrix

    symbols, attrs = collect_messages(pair, game, n_samples, device)
    mi = mutual_information_matrix(symbols, attrs, game.vocab_size)
    # 汇总所有符号位对敏感属性的互信息
    return float(mi[:, sensitive_dim].sum())
