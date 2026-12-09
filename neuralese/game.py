"""
指代游戏（Referential Game）环境

实验范式：
    Sender 观察一个目标对象（由多个离散属性组成），
    通过一条带宽受限的离散符号信道向 Receiver 发送长度为 L 的消息，
    Receiver 从 N 个候选对象中选出目标。
    双方仅共享「是否选对」这一标量奖励，没有任何语言监督信号。

这一设置源自 Lewis (1969) 的信号博弈，是涌现通信研究的标准范式。
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class AttributeSpec:
    """一个离散属性维度的规格。"""
    name: str
    cardinality: int


class ReferentialGame:
    """
    指代游戏环境。

    对象空间由若干离散属性维度的笛卡尔积构成，例如
    shape(6) × color(8) × pattern(5) = 240 种对象。

    每个 trial：
        1. 随机采样一个目标对象
        2. 采样 N-1 个干扰项（与目标至少共享一个属性维度，
           避免 Receiver 靠单一特征走捷径）
        3. 打乱顺序后交给 Receiver
    """

    def __init__(
        self,
        attributes: List[AttributeSpec],
        n_candidates: int = 6,
        message_length: int = 2,
        vocab_size: int = 16,
        seed: int = 42,
        held_out_fraction: float = 0.0,
    ):
        self.attributes = attributes
        self.n_attrs = len(attributes)
        self.cardinalities = np.array([a.cardinality for a in attributes], dtype=np.int64)
        self.n_candidates = n_candidates
        self.message_length = message_length
        self.vocab_size = vocab_size
        self.rng = np.random.default_rng(seed)
        self.seed = seed

        # 对象总数（笛卡尔积）
        self.n_objects = int(np.prod(self.cardinalities))

        # 组合泛化：留出部分属性组合，训练时不可见
        self.held_out_fraction = held_out_fraction
        self._held_out_combinations: Optional[set] = None
        if held_out_fraction > 0:
            self._build_held_out_combinations()

    def _build_held_out_combinations(self) -> None:
        """留出 (attr0, attr1) 的部分组合用于组合泛化测试。"""
        a0, a1 = 0, 1
        all_pairs = [
            (i, j)
            for i in range(self.cardinalities[a0])
            for j in range(self.cardinalities[a1])
        ]
        n_hold = int(len(all_pairs) * self.held_out_fraction)
        idx = self.rng.choice(len(all_pairs), size=n_hold, replace=False)
        self._held_out_combinations = {all_pairs[i] for i in idx}

    def _is_held_out(self, attrs: np.ndarray) -> bool:
        if self._held_out_combinations is None:
            return False
        return (int(attrs[0]), int(attrs[1])) in self._held_out_combinations

    def sample_object(self, batch_size: int, held_out: bool = False) -> np.ndarray:
        """
        从属性空间中采样对象。

        Returns:
            attrs: int64 array, shape (batch_size, n_attrs)
        """
        if held_out and self._held_out_combinations is not None:
            pairs = list(self._held_out_combinations)
            picked = np.array([pairs[i] for i in self.rng.integers(0, len(pairs), batch_size)])
            attrs = self.rng.integers(0, self.cardinalities, size=(batch_size, self.n_attrs))
            attrs[:, 0] = picked[:, 0]
            attrs[:, 1] = picked[:, 1]
            return attrs.astype(np.int64)

        attrs = self.rng.integers(0, self.cardinalities, size=(batch_size, self.n_attrs))
        if self._held_out_combinations is not None and not held_out:
            # 训练时排除留出组合（重采样）
            for _ in range(50):
                bad = np.array([self._is_held_out(a) for a in attrs])
                if not bad.any():
                    break
                n_bad = int(bad.sum())
                attrs[bad] = self.rng.integers(
                    0, self.cardinalities, size=(n_bad, self.n_attrs)
                )
        return attrs.astype(np.int64)

    def sample_distractors(self, target: np.ndarray) -> np.ndarray:
        """
        为目标生成干扰项。每个干扰项通过修改目标的若干属性维度得到，
        保证至少修改一维（否则与目标重复）且至少共享一维（防止单一特征捷径）。
        """
        b, k = target.shape
        n_distractors = self.n_candidates - 1
        distractors = np.repeat(target[:, None, :], n_distractors, axis=1)

        for i in range(n_distractors):
            # 随机决定修改 1 ~ k-1 个维度
            n_change = self.rng.integers(1, self.n_attrs)
            dims = self.rng.choice(self.n_attrs, size=n_change, replace=False)
            for d in dims:
                # 采样一个不同于当前值的属性取值（循环偏移，保证均匀且必然不同）
                c = int(self.cardinalities[d])
                offsets = self.rng.integers(1, c, size=b)
                distractors[:, i, d] = (target[:, d] + offsets) % c

        return distractors.astype(np.int64)

    def sample_batch(self, batch_size: int, held_out: bool = False) -> Dict[str, np.ndarray]:
        """
        采样一个完整的 trial 批次。

        Returns:
            target:      (B, K) 目标对象属性
            candidates:  (B, N, K) 候选集属性
            target_idx:  (B,) 目标在候选集中的位置
        """
        target = self.sample_object(batch_size, held_out=held_out)
        distractors = self.sample_distractors(target)

        candidates = np.concatenate(
            [target[:, None, :], distractors], axis=1
        ).astype(np.int64)

        # 打乱候选顺序
        target_idx = np.zeros(batch_size, dtype=np.int64)
        for i in range(batch_size):
            perm = self.rng.permutation(self.n_candidates)
            candidates[i] = candidates[i, perm]
            target_idx[i] = int(np.where(perm == 0)[0][0])

        return {
            "target": target,
            "candidates": candidates,
            "target_idx": target_idx,
        }

    def to_onehot(self, attrs: np.ndarray) -> np.ndarray:
        """将属性索引编码为拼接的 one-hot 向量。"""
        b = attrs.shape[0]
        parts = []
        for d, c in enumerate(self.cardinalities):
            oh = np.zeros((b, c), dtype=np.float32)
            oh[np.arange(b), attrs[:, d]] = 1.0
            parts.append(oh)
        return np.concatenate(parts, axis=-1)

    def describe(self, attrs: np.ndarray) -> str:
        """将对象属性转为可读描述（用于日志）。"""
        return " ".join(
            f"{a.name}={attrs[i]}" for i, a in enumerate(self.attributes)
        )

    def __repr__(self) -> str:
        return (
            f"ReferentialGame(objects={self.n_objects}, "
            f"n_candidates={self.n_candidates}, "
            f"msg_len={self.message_length}, vocab={self.vocab_size}, "
            f"held_out={self.held_out_fraction})"
        )
