"""
REINFORCE + Gumbel-Softmax 训练循环

训练信号只有 Receiver 的选择是否正确（交叉熵），没有任何语言监督。
Sender 通过 straight-through 估计器接收来自 Receiver 的梯度，
从而在没有外部语言定义的情况下「发明」通信协议。
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .agents import AgentPair, compute_accuracy
from .game import ReferentialGame


@dataclass
class TrainConfig:
    n_epochs: int = 400
    batches_per_epoch: int = 100
    batch_size: int = 64
    lr: float = 1e-3
    hidden_dim: int = 128
    tau_start: float = 1.5
    tau_end: float = 0.25
    tau_decay_epochs: int = 250
    seed: int = 42
    log_every: int = 20
    device: str = "cpu"

    def tau_at(self, epoch: int) -> float:
        if epoch >= self.tau_decay_epochs:
            return self.tau_end
        frac = epoch / self.tau_decay_epochs
        return self.tau_start + (self.tau_end - self.tau_start) * frac


@dataclass
class TrainHistory:
    epochs: List[int] = field(default_factory=list)
    accuracy: List[float] = field(default_factory=list)
    loss: List[float] = field(default_factory=list)
    message_entropy: List[float] = field(default_factory=list)
    tau: List[float] = field(default_factory=list)
    elapsed: float = 0.0


def train_pair(
    game: ReferentialGame,
    config: Optional[TrainConfig] = None,
    held_out_eval: bool = False,
) -> tuple:
    """训练一对 Sender/Receiver，返回 (pair, history)。"""
    config = config or TrainConfig()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    device = torch.device(config.device)
    pair = AgentPair(game, hidden_dim=config.hidden_dim).to(device)
    opt = torch.optim.Adam(pair.parameters(), lr=config.lr)

    history = TrainHistory()
    t0 = time.time()

    for epoch in range(config.n_epochs):
        tau = config.tau_at(epoch)
        epoch_acc, epoch_loss = [], []

        for _ in range(config.batches_per_epoch):
            batch = game.sample_batch(config.batch_size)
            target_oh = torch.tensor(game.to_onehot(batch["target"]), device=device)
            cand_oh = torch.tensor(
                game.to_onehot(batch["candidates"].reshape(-1, game.n_attrs)),
                device=device,
            ).view(config.batch_size, game.n_candidates, -1)
            target_idx = torch.tensor(batch["target_idx"], device=device)

            message, msg_logits, choice_logits = pair(
                target_oh, cand_oh, tau=tau, hard=True
            )
            loss = F.cross_entropy(choice_logits, target_idx)
            acc = compute_accuracy(choice_logits, target_idx)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pair.parameters(), 1.0)
            opt.step()

            epoch_loss.append(loss.item())
            epoch_acc.append(acc.item())

        # 周期性评估：使用硬采样、无梯度
        if epoch % config.log_every == 0 or epoch == config.n_epochs - 1:
            mean_acc, entropy = evaluate_pair(pair, game, config.batch_size * 4, device)
            history.epochs.append(epoch)
            history.accuracy.append(mean_acc)
            history.loss.append(float(np.mean(epoch_loss)))
            history.message_entropy.append(entropy)
            history.tau.append(tau)
            if epoch % (config.log_every * 5) == 0:
                print(
                    f"[epoch {epoch:4d}] acc={mean_acc:.3f} "
                    f"loss={np.mean(epoch_loss):.3f} "
                    f"ent={entropy:.3f} tau={tau:.2f}"
                )

    history.elapsed = time.time() - t0
    pair.eval()
    return pair, history


@torch.no_grad()
def evaluate_pair(
    pair: AgentPair,
    game: ReferentialGame,
    n_samples: int = 256,
    device: torch.device = torch.device("cpu"),
    held_out: bool = False,
) -> tuple:
    """在独立采样的批次上评估准确率与消息熵。"""
    pair.eval()
    accs, entropies = [], []
    for _ in range(4):
        n = max(n_samples // 4, 1)
        batch = game.sample_batch(n, held_out=held_out)
        target_oh = torch.tensor(game.to_onehot(batch["target"]), device=device)
        cand_oh = torch.tensor(
            game.to_onehot(batch["candidates"].reshape(-1, game.n_attrs)),
            device=device,
        ).view(n, game.n_candidates, -1)
        target_idx = torch.tensor(batch["target_idx"], device=device)

        message, msg_logits, choice_logits = pair(
            target_oh, cand_oh, tau=0.1, hard=True
        )
        accs.append(compute_accuracy(choice_logits, target_idx).item())
        probs = F.softmax(msg_logits, dim=-1)
        log_probs = F.log_softmax(msg_logits, dim=-1)
        ent = -(probs * log_probs).sum(dim=-1).mean().item()
        entropies.append(ent)
    pair.train()
    return float(np.mean(accs)), float(np.mean(entropies))


@torch.no_grad()
def cross_population_accuracy(
    sender: AgentPair,
    receiver: AgentPair,
    game: ReferentialGame,
    n_samples: int = 512,
    device: torch.device = torch.device("cpu"),
) -> float:
    """用群体 A 的 Sender + 群体 B 的 Receiver 测试跨群体通信成功率。"""
    sender.eval()
    receiver.eval()
    accs = []
    for _ in range(4):
        n = max(n_samples // 4, 1)
        batch = game.sample_batch(n)
        target_oh = torch.tensor(game.to_onehot(batch["target"]), device=device)
        cand_oh = torch.tensor(
            game.to_onehot(batch["candidates"].reshape(-1, game.n_attrs)),
            device=device,
        ).view(n, game.n_candidates, -1)
        target_idx = torch.tensor(batch["target_idx"], device=device)

        message, _ = sender(target_oh, tau=0.1, hard=True)
        choice_logits = receiver(message, cand_oh)
        accs.append(compute_accuracy(choice_logits, target_idx).item())
    return float(np.mean(accs))
