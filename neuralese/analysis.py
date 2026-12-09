"""
神经语（neuralese）分析工具

-core 分析：
    1. 符号—语义互信息矩阵：量化消息中每个位置的符号携带了多少关于各属性的信息
    2. 消息熵 / 有效词汇量：衡量协议的结构化程度
    3. 组合泛化：训练时未见过的属性组合，测试时能否正确通信
    4. 跨群体协议隔离：直接量化「AI 智能体只与同类协作」的现象
    5. 人类可解码性：训练一个监督式解码器，衡量人类能否轻易破译神经语
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .agents import AgentPair
from .game import ReferentialGame
from .train import evaluate_pair, cross_population_accuracy


@torch.no_grad()
def collect_messages(
    pair: AgentPair,
    game: ReferentialGame,
    n_samples: int = 4096,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    收集 Sender 产生的 (messages, attributes) 用于对协议进行分析。

    Returns:
        symbols: (N, L) 离散符号索引
        attrs:   (N, K) 对应的目标属性
    """
    pair.eval()
    all_symbols, all_attrs = [], []
    batch = 256
    for _ in range(n_samples // batch):
        sample = game.sample_batch(batch)
        target_oh = torch.tensor(game.to_onehot(sample["target"]), device=device)
        cand_oh = torch.tensor(
            game.to_onehot(sample["candidates"].reshape(-1, game.n_attrs)),
            device=device,
        ).view(batch, game.n_candidates, -1)
        message, _, _ = pair(target_oh, cand_oh, tau=0.1, hard=True)
        sym = message.argmax(dim=-1).cpu().numpy()
        all_symbols.append(sym)
        all_attrs.append(sample["target"])
    pair.train()
    return np.concatenate(all_symbols), np.concatenate(all_attrs)


def mutual_information_matrix(
    symbols: np.ndarray, attrs: np.ndarray, vocab_size: int
) -> np.ndarray:
    """
    计算每个消息位置 × 每个属性的互信息 I(symbol_l ; attribute_k)。

    Returns:
        mi: (L, K) 互信息矩阵（单位：nats）
    """
    L, K = symbols.shape[1], attrs.shape[1]
    mi = np.zeros((L, K))
    N = symbols.shape[0]

    for l in range(L):
        for k in range(K):
            p_s = np.bincount(symbols[:, l], minlength=vocab_size) / N
            cards = int(attrs[:, k].max()) + 1
            p_a = np.bincount(attrs[:, k], minlength=cards) / N
            joint = np.zeros((vocab_size, cards))
            for s, a in zip(symbols[:, l], attrs[:, k]):
                joint[s, a] += 1
            joint /= N

            outer = p_s[:, None] * p_a[None, :]
            mask = joint > 0
            mi[l, k] = np.sum(
                joint[mask] * (np.log(joint[mask]) - np.log(outer[mask]))
            )
    return mi


def effective_vocabulary(symbols: np.ndarray, vocab_size: int) -> np.ndarray:
    """每个消息位置的有效词汇量 exp(H(symbol))。"""
    L = symbols.shape[1]
    eff = []
    for l in range(L):
        p = np.bincount(symbols[:, l], minlength=vocab_size) / len(symbols)
        p = p[p > 0]
        h = -np.sum(p * np.log(p))
        eff.append(np.exp(h))
    return np.array(eff)


@dataclass
class CompositionalityResult:
    acc_seen: float
    acc_held_out: float
    generalization_gap: float


def compositionality_test(
    pair: AgentPair,
    game: ReferentialGame,
    device: torch.device = torch.device("cpu"),
    n_samples: int = 1024,
) -> CompositionalityResult:
    """比较已见组合与未见组合的通信准确率。"""
    acc_seen, _ = evaluate_pair(pair, game, n_samples, device, held_out=False)
    acc_held, _ = evaluate_pair(pair, game, n_samples, device, held_out=True)
    return CompositionalityResult(
        acc_seen=acc_seen,
        acc_held_out=acc_held,
        generalization_gap=acc_seen - acc_held,
    )


@dataclass
class IsolationResult:
    within_a: float
    within_b: float
    a_to_b: float
    b_to_a: float
    isolation_gap: float


def population_isolation(
    pair_a: AgentPair,
    pair_b: AgentPair,
    game: ReferentialGame,
    device: torch.device = torch.device("cpu"),
    n_samples: int = 1024,
) -> IsolationResult:
    """
    量化两个独立演化群体的协议隔离程度。

    within_a/b: 群体内部通信准确率
    a_to_b/b_to_a: 跨群体通信准确率
    isolation_gap: 群体内平均 - 跨群体平均（越大说明「方言」越严重）
    """
    acc_a, _ = evaluate_pair(pair_a, game, n_samples, device)
    acc_b, _ = evaluate_pair(pair_b, game, n_samples, device)
    a_to_b = cross_population_accuracy(pair_a.sender, pair_b.receiver, game, n_samples, device)
    b_to_a = cross_population_accuracy(pair_b.sender, pair_a.receiver, game, n_samples, device)
    within = (acc_a + acc_b) / 2
    cross = (a_to_b + b_to_a) / 2
    return IsolationResult(
        within_a=acc_a,
        within_b=acc_b,
        a_to_b=a_to_b,
        b_to_a=b_to_a,
        isolation_gap=within - cross,
    )


class HumanDecoder(nn.Module):
    """
    监督式「人类解码器」：给定符号序列，预测目标属性。
    用于衡量人类观察者能否轻易从外部破译神经语。
    """

    def __init__(self, vocab_size: int, message_length: int, cardinalities: np.ndarray, hidden: int = 128):
        super().__init__()
        self.cardinalities = cardinalities
        self.net = nn.Sequential(
            nn.Linear(vocab_size * message_length, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.heads = nn.ModuleList(
            [nn.Linear(hidden, int(c)) for c in cardinalities]
        )

    def forward(self, symbols_onehot: torch.Tensor) -> List[torch.Tensor]:
        h = self.net(symbols_onehot.view(symbols_onehot.shape[0], -1))
        return [head(h) for head in self.heads]


def train_human_decoder(
    pair: AgentPair,
    game: ReferentialGame,
    n_train: int = 8192,
    n_test: int = 2048,
    epochs: int = 200,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, float]:
    """
    训练一个外部解码器来从神经语中恢复语义。
    如果解码器轻易成功，说明协议人类可读；否则说明是「人类无法理解的语言」。
    """
    sym_all, att_all = collect_messages(pair, game, n_samples=n_train + n_test, device=device)
    sym_train, att_train = sym_all[:n_train], att_all[:n_train]
    sym_test, att_test = sym_all[n_train:], att_all[n_train:]

    def to_onehot_symbols(s: np.ndarray) -> torch.Tensor:
        oh = np.zeros((len(s), game.message_length, game.vocab_size), dtype=np.float32)
        for l in range(game.message_length):
            oh[np.arange(len(s)), l, s[:, l]] = 1.0
        return torch.tensor(oh, device=device)

    x_train = to_onehot_symbols(sym_train)
    x_test = to_onehot_symbols(sym_test)
    y_train = [torch.tensor(att_train[:, k], device=device) for k in range(game.n_attrs)]
    y_test = att_test

    decoder = HumanDecoder(
        game.vocab_size, game.message_length, game.cardinalities
    ).to(device)
    opt = torch.optim.Adam(decoder.parameters(), lr=1e-3)

    for _ in range(epochs):
        logits = decoder(x_train)
        loss = sum(
            F.cross_entropy(logits[k], y_train[k]) for k in range(game.n_attrs)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    decoder.eval()
    with torch.no_grad():
        test_logits = decoder(x_test)
        per_attr = []
        for k in range(game.n_attrs):
            preds = test_logits[k].argmax(dim=-1).cpu().numpy()
            per_attr.append(float(np.mean(preds == y_test[:, k])))
    return {
        "overall_exact": float(
            np.mean(
                np.all(
                    np.stack(
                        [
                            test_logits[k].argmax(dim=-1).cpu().numpy() == y_test[:, k]
                            for k in range(game.n_attrs)
                        ],
                        axis=1,
                    ),
                    axis=1,
                )
            )
        ),
        "per_attribute": per_attr,
    }
