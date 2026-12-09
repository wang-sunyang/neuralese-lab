"""
Sender / Receiver 智能体网络

通信信道设计：
    Sender 输出 [L, V] 的 logits，经 Gumbel-Softmax + straight-through
    得到离散符号序列。前向传播是真正的 one-hot 符号（不可微），
    反向传播用 soft 分布近似梯度。这正是「神经语」的载体：
    符号本身没有预设语义，语义完全由博弈涌现出来。
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def gumbel_softmax(
    logits: torch.Tensor, tau: float = 1.0, hard: bool = True, eps: float = 1e-10
) -> torch.Tensor:
    """可微的离散采样：前向离散、反向连续。"""
    g = -torch.empty_like(logits).exponential_().log()
    g = g.to(logits.device)
    y = logits + g
    y_soft = F.softmax(y / tau, dim=-1)
    if hard:
        index = y_soft.argmax(dim=-1, keepdim=True)
        y_hard = torch.zeros_like(logits).scatter_(-1, index, 1.0)
        return (y_hard - y_soft).detach() + y_soft
    return y_soft


class Sender(nn.Module):
    """
    发送者：观察目标对象属性 → 输出长度 L 的离散符号消息。

    输入是属性的 one-hot 拼接向量；输出 [B, L, V] 的 logits，
    经 Gumbel-Softmax 得到 [B, L, V] 的 one-hot 消息。
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        message_length: int,
        vocab_size: int,
        num_layers: int = 2,
    ):
        super().__init__()
        self.message_length = message_length
        self.vocab_size = vocab_size
        self.input_dim = input_dim

        layers = []
        dim = input_dim
        for _ in range(num_layers - 1):
            layers += [nn.Linear(dim, hidden_dim), nn.ReLU()]
            dim = hidden_dim
        layers.append(nn.Linear(dim, message_length * vocab_size))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self, target_onehot: torch.Tensor, tau: float = 1.0, hard: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            message: (B, L, V) one-hot 离散消息
            logits:  (B, L, V) 未归一化 logits（用于熵分析）
        """
        b = target_onehot.shape[0]
        logits = self.mlp(target_onehot).view(b, self.message_length, self.vocab_size)
        message = gumbel_softmax(logits, tau=tau, hard=hard)
        return message, logits


class Receiver(nn.Module):
    """
    接收者：观察消息 + 全部候选对象 → 为每个候选打分 → softmax 选择。

    使用双线性交互：将消息编码为向量，与每个候选对象属性做点积打分。
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        message_length: int,
        vocab_size: int,
        num_layers: int = 2,
    ):
        super().__init__()
        msg_dim = message_length * vocab_size
        self.message_encoder = nn.Sequential(
            nn.Linear(msg_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.object_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.hidden_dim = hidden_dim

    def forward(
        self, message: torch.Tensor, candidates_onehot: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            message:           (B, L, V)
            candidates_onehot: (B, N, D)

        Returns:
            logits: (B, N) 每个候选的选择 logits
        """
        b, n, d = candidates_onehot.shape
        msg_vec = self.message_encoder(message.view(b, -1))  # (B, H)
        obj_vec = self.object_encoder(candidates_onehot.view(b * n, d)).view(b, n, -1)
        logits = (obj_vec * msg_vec.unsqueeze(1)).sum(dim=-1) / (self.hidden_dim ** 0.5)
        return logits


class AgentPair(nn.Module):
    """将 Sender 和 Receiver 打包成一个可训练的通信对。"""

    def __init__(self, game, hidden_dim: int = 128):
        super().__init__()
        from .game import ReferentialGame

        game: ReferentialGame
        input_dim = int(game.cardinalities.sum())
        self.sender = Sender(
            input_dim, hidden_dim, game.message_length, game.vocab_size
        )
        self.receiver = Receiver(
            input_dim, hidden_dim, game.message_length, game.vocab_size
        )

    def forward(
        self,
        target_onehot: torch.Tensor,
        candidates_onehot: torch.Tensor,
        tau: float = 1.0,
        hard: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        message, msg_logits = self.sender(target_onehot, tau=tau, hard=hard)
        choice_logits = self.receiver(message, candidates_onehot)
        return message, msg_logits, choice_logits


def compute_accuracy(choice_logits: torch.Tensor, target_idx: torch.Tensor) -> torch.Tensor:
    """计算批次准确率。"""
    preds = choice_logits.argmax(dim=-1)
    return (preds == target_idx).float().mean()
