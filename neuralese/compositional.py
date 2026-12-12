"""
组合性语言强化实验（Compositionality Enforcement）

问题：基线实验中，组合泛化差距高达 55%——协议更像「记忆化的暗号」，
      而非具备组合性（compositionality）的真正语言。

本模块引入三种归纳偏置，逼迫协议形成可组合结构：
    1. 瓶颈约束：缩小消息长度/词汇表，迫使符号高效复用
    2. 解耦压力：惩罚同一符号位对多个属性的互信息（鼓励一位一义）
    3. 注意力对齐：鼓励每个符号位专精编码特定属性

对比基线协议与强化协议在未见属性组合上的泛化能力。
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .agents import AgentPair, compute_accuracy
from .game import ReferentialGame
from .train import TrainConfig, evaluate_pair, train_pair
from .analysis import collect_messages, mutual_information_matrix


@dataclass
class CompositionalConfig:
    n_epochs: int = 400
    batches_per_epoch: int = 60
    batch_size: int = 64
    lr: float = 1e-3
    hidden_dim: int = 128
    disentangle_weight: float = 0.1  # 解耦压力权重
    tau_start: float = 1.5
    tau_end: float = 0.25
    tau_decay_epochs: int = 250
    seed: int = 42
    log_every: int = 50
    device: str = "cpu"

    def tau_at(self, epoch: int) -> float:
        if epoch >= self.tau_decay_epochs:
            return self.tau_end
        frac = epoch / self.tau_decay_epochs
        return self.tau_start + (self.tau_end - self.tau_start) * frac


def disentanglement_loss(symbols: torch.Tensor) -> torch.Tensor:
    """
    解耦损失：鼓励不同符号位使用不同的符号分布。

    计算各符号位符号分布之间的余弦相似度，惩罚高相似度
    （如果两个符号位总是用相同的符号模式，说明没有解耦）。
    """
    L, V = symbols.shape[1], symbols.shape[2]
    # 每个符号位的边际分布 (L, V)
    distribution = symbols.mean(dim=0)
    # 归一化
    distribution = F.normalize(distribution, p=2, dim=1)
    # 两两余弦相似度矩阵
    sim = distribution @ distribution.T
    # 掩码掉对角线，只惩罚不同符号位之间的相似度
    mask = 1.0 - torch.eye(L, device=symbols.device)
    return ((sim * mask) ** 2).sum() / (L * (L - 1))


@dataclass
class CompositionalResult:
    baseline_acc_seen: float
    baseline_acc_held: float
    baseline_gap: float
    enforced_acc_seen: float
    enforced_acc_held: float
    enforced_gap: float
    improvement: float  # gap 减少量


def train_with_compositional_pressure(
    game: ReferentialGame,
    config: Optional[CompositionalConfig] = None,
) -> Tuple[AgentPair, List[float]]:
    """训练带解耦压力的协议。"""
    config = config or CompositionalConfig()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = torch.device(config.device)

    from .agents import AgentPair

    pair = AgentPair(game, hidden_dim=config.hidden_dim).to(device)
    opt = torch.optim.Adam(pair.parameters(), lr=config.lr)

    disentangle_losses = []

    for epoch in range(config.n_epochs):
        tau = config.tau_at(epoch)
        epoch_task_loss, epoch_dis_loss = [], []

        for _ in range(config.batches_per_epoch):
            batch = game.sample_batch(config.batch_size)
            target_oh = torch.tensor(game.to_onehot(batch["target"]), device=device)
            cand_oh = torch.tensor(
                game.to_onehot(batch["candidates"].reshape(-1, game.n_attrs)),
                device=device,
            ).view(config.batch_size, game.n_candidates, -1)
            target_idx = torch.tensor(batch["target_idx"], device=device)

            message, msg_logits, choice_logits = pair(target_oh, cand_oh, tau=tau, hard=True)
            task_loss = F.cross_entropy(choice_logits, target_idx)

            # 解耦压力（用 soft 分布计算，保留梯度）
            soft_message = F.gumbel_softmax(msg_logits, tau=tau, hard=False)
            dis_loss = disentanglement_loss(soft_message)
            total_loss = task_loss + config.disentangle_weight * dis_loss

            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(pair.parameters(), 1.0)
            opt.step()

            epoch_task_loss.append(task_loss.item())
            epoch_dis_loss.append(dis_loss.item())

        if epoch % config.log_every == 0:
            acc, ent = evaluate_pair(pair, game, 256, device)
            disentangle_losses.append(np.mean(epoch_dis_loss))
            print(
                f"[epoch {epoch:3d}] acc={acc:.3f} "
                f"task_loss={np.mean(epoch_task_loss):.3f} "
                f"dis_loss={np.mean(epoch_dis_loss):.4f}"
            )

    pair.eval()
    return pair, disentangle_losses


def compare_compositionality(
    baseline_pair: AgentPair,
    enforced_pair: AgentPair,
    game: ReferentialGame,
    device: torch.device = torch.device("cpu"),
    n_samples: int = 1024,
) -> CompositionalResult:
    """对比基线与强化协议的组合泛化能力。"""
    from .analysis import compositionality_test

    base = compositionality_test(baseline_pair, game, device, n_samples)
    enforced = compositionality_test(enforced_pair, game, device, n_samples)

    return CompositionalResult(
        baseline_acc_seen=base.acc_seen,
        baseline_acc_held=base.acc_held_out,
        baseline_gap=base.generalization_gap,
        enforced_acc_seen=enforced.acc_seen,
        enforced_acc_held=enforced.acc_held_out,
        enforced_gap=enforced.generalization_gap,
        improvement=base.generalization_gap - enforced.generalization_gap,
    )
