"""
规模化多智能体实验（Multi-Agent Scaling）

对应微软警告：「AI 系统将自主更新、寻找计算资源，并在庞大的智能体网络中使用
                人类无法理解的语言彼此沟通。」

实验设计：
    - 扩展到一个包含 N 个智能体的群体，每个智能体既是 Sender 也是 Receiver
    - 随机配对进行指代游戏，统计所有配对间的通信成功率
    - 构建通信网络图：节点=智能体，边权=两两通信成功率
    - 用图论指标量化涌现结构：
        * 度中心性（degree centrality）——谁是信息枢纽
        * 聚类系数（clustering coefficient）——是否形成小圈子
        * 模块度（modularity）——是否形成子群/派系

    若网络中出现明显的子群结构，说明智能体自发形成了「方言社群」——
    与文章所述「主动寻找同类协作」一致。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .agents import AgentPair, compute_accuracy
from .game import ReferentialGame
from .train import TrainConfig, cross_population_accuracy, evaluate_pair


@dataclass
class ScalingConfig:
    n_agents: int = 8
    n_epochs: int = 300
    batches_per_epoch: int = 40
    batch_size: int = 64
    lr: float = 1e-3
    hidden_dim: int = 128
    seed: int = 42
    log_every: int = 75
    device: str = "cpu"


@dataclass
class NetworkMetrics:
    matrix: np.ndarray  # (N, N) 通信成功率矩阵
    degree_centrality: np.ndarray
    clustering_coefficients: np.ndarray
    modularity: float
    n_communities: int
    mean_within: float
    mean_between: float


def train_population(
    game: ReferentialGame,
    config: ScalingConfig,
    n_tribes: int = 2,
) -> List[AgentPair]:
    """
    训练 N 个智能体，分为 n_tribes 个「同源部落」。

    同一部落的智能体共享接近的随机种子（模拟共同起源/初始接触），
    不同部落则完全独立演化。这样才能观察到社群结构的涌现。
    """
    device = torch.device(config.device)
    agents = []
    tribe_size = config.n_agents // n_tribes
    from .train import train_pair

    for tribe_id in range(n_tribes):
        # 每个部落先训练一个「共同祖先」协议
        seed = config.seed + tribe_id * 10000
        torch.manual_seed(seed)
        np.random.seed(seed)
        cfg = TrainConfig(
            n_epochs=config.n_epochs,
            batches_per_epoch=config.batches_per_epoch,
            batch_size=config.batch_size,
            lr=config.lr,
            hidden_dim=config.hidden_dim,
            seed=seed,
            log_every=10000,
            device=config.device,
        )
        ancestor, _ = train_pair(game, cfg)

        # 部落成员克隆祖先权重，加微小扰动（模拟「文化传承 + 个体变异」）
        for j in range(tribe_size):
            if j == 0:
                member = ancestor
            else:
                import copy
                member = copy.deepcopy(ancestor)
                with torch.no_grad():
                    for p in member.parameters():
                        p.add_(torch.randn_like(p) * 0.01)  # 微小变异
            agents.append(member)
        print(f"  部落 {tribe_id+1} 完成（{tribe_size} 个成员共享协议）")

    return agents


@torch.no_grad()
def build_communication_matrix(
    agents: List[AgentPair],
    game: ReferentialGame,
    n_samples: int = 512,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    """
    构建 N×N 通信成功率矩阵。
    matrix[i, j] = 智能体 i 作为 Sender、j 作为 Receiver 时的成功率。
    """
    N = len(agents)
    matrix = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i == j:
                acc, _ = evaluate_pair(agents[i], game, n_samples, device)
                matrix[i, j] = acc
            else:
                matrix[i, j] = cross_population_accuracy(
                    agents[i].sender, agents[j].receiver, game, n_samples, device
                )
    return matrix


def compute_degree_centrality(matrix: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """度中心性：每个节点与其他节点通信成功的比例。"""
    N = matrix.shape[0]
    adjacency = (matrix > threshold).astype(float)
    np.fill_diagonal(adjacency, 0)
    return adjacency.sum(axis=1) / (N - 1)


def compute_clustering_coefficients(matrix: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """聚类系数：一个节点的邻居之间也相互连接的比例。"""
    N = matrix.shape[0]
    adjacency = (matrix > threshold).astype(float)
    np.fill_diagonal(adjacency, 0)
    coefficients = np.zeros(N)
    for i in range(N):
        neighbors = np.where(adjacency[i] > 0)[0]
        k = len(neighbors)
        if k < 2:
            coefficients[i] = 0.0
            continue
        # 邻居之间的实际连接数
        links = adjacency[np.ix_(neighbors, neighbors)].sum() / 2
        possible = k * (k - 1) / 2
        coefficients[i] = links / possible if possible > 0 else 0.0
    return coefficients


def compute_modularity(matrix: np.ndarray, threshold: float = 0.5) -> Tuple[float, int, np.ndarray]:
    """
    用谱聚类（基于图的拉普拉斯矩阵）检测社群结构，计算模块度。
    返回 (modularity, n_communities, labels)。
    """
    N = matrix.shape[0]
    adjacency = (matrix > threshold).astype(float)
    np.fill_diagonal(adjacency, 0)

    # 度
    degree = adjacency.sum(axis=1)
    # 拉普拉斯矩阵
    L = np.diag(degree) - adjacency
    # 特征分解
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    # Fiedler 向量（第二小特征值）用于二分割
    fiedler = eigenvectors[:, 1]
    labels = (fiedler > 0).astype(int)

    # 计算模块度
    m = adjacency.sum() / 2
    if m == 0:
        return 0.0, 1, labels

    modularity = 0.0
    for c in np.unique(labels):
        nodes = np.where(labels == c)[0]
        internal = adjacency[np.ix_(nodes, nodes)].sum() / 2
        expected = (degree[nodes].sum() ** 2) / (4 * m)
        modularity += (internal / m) - (expected / m)
    return float(modularity), len(np.unique(labels)), labels


def auto_threshold(matrix: np.ndarray) -> float:
    """根据随机基线自动确定建图阈值。"""
    off_diag = matrix[~np.eye(len(matrix), dtype=bool)]
    baseline = np.median(off_diag)
    return max(baseline + 0.1 * (off_diag.max() - baseline), 0.25)


def analyze_network(matrix: np.ndarray, threshold: float = 0.5) -> NetworkMetrics:
    """综合分析通信网络的拓扑性质。"""
    N = matrix.shape[0]
    degree = compute_degree_centrality(matrix, threshold)
    clustering = compute_clustering_coefficients(matrix, threshold)
    modularity, n_comm, _ = compute_modularity(matrix, threshold)

    # 社群内 vs 社群间通信成功率
    _, _, labels = compute_modularity(matrix, threshold)
    within, between = [], []
    for i in range(N):
        for j in range(i + 1, N):
            if labels[i] == labels[j]:
                within.append(matrix[i, j])
            else:
                between.append(matrix[i, j])

    return NetworkMetrics(
        matrix=matrix,
        degree_centrality=degree,
        clustering_coefficients=clustering,
        modularity=modularity,
        n_communities=n_comm,
        mean_within=float(np.mean(within)) if within else 0.0,
        mean_between=float(np.mean(between)) if between else 0.0,
    )
