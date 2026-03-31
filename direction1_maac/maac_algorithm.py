"""
================================================================================
方向一：群体智能与注意力机制 (Swarm Intelligence & Attention)
多智能体注意力机制 Actor-Critic (MAAC) 算法

作者：则青
日期：2026 年 3 月
================================================================================

【算法核心理念】

在多智能体系统 (Multi-Agent System, MAS) 中，当智能体数量 N 激增时，传统 
MADDPG 算法的全连接 Critic 网络会面临"维度爆炸"问题：
- 输入维度 = N × (观测维度 + 动作维度)
- 当 N=10 时，输入可能达到数百维，导致网络参数激增

MAAC (Multi-Agent Actor-Critic with Attention) 通过引入自注意力机制 
(Self-Attention) 解决这一问题：
1. 每个智能体的观测/动作信息作为 Token
2. 通过注意力权重动态聚焦关键队友/对手的信息
3. 计算复杂度从 O(N²) 优化为可学习的稀疏注意力

【数学推导：注意力权重分配】

Q 值计算中的注意力机制：
    
    1. 输入编码：
       对于智能体 i，其观测 o_i 和动作 a_i 编码为：
       h_i = Encoder(o_i, a_i) ∈ R^d
    
    2. 注意力分数计算：
       对于查询向量 q (当前智能体的表示)，键向量 k_j (其他智能体的表示)：
       Attention(q, k_j) = (q · k_j) / √d
    
    3. 注意力权重（Softmax 归一化）：
       α_j = exp(Access(q, k_j)) / Σ_k exp(Access(q, k_k))
    
    4. 加权聚合：
       Context = Σ_j α_j · v_j  (v_j 为值向量)
    
    5. 多头注意力 (Multi-Head)：
       MultiHead(q, K, V) = Concat(head_1, ..., head_h) · W^O
       其中 head_i = Attention(q·W_i^Q, K·W_i^K, V·W_i^V)

【算力受限环境优化建议】
针对 8GB 内存、无强力 GPU 的环境：
- Batch Size: 64-128 (平衡梯度稳定性和内存占用)
- Attention Heads: 2-4 头 (减少参数量的同时保持表达能力)
- Hidden Dim: 64-128 (降低网络宽度)
- Sequence Length: 限制参与注意力的智能体数量

================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import List, Tuple, Dict, Optional
import numpy as np
import math


# =============================================================================
# 配置类：超参数定义
# =============================================================================

class MAACConfig:
    """
    MAAC 算法配置类
    
    【内存受限环境优化参数】
    针对 8GB 内存、无强力 GPU 加速的算力受限环境：
    
    1. batch_size = 64
       - 理由：较大的 batch 能提供更稳定的梯度估计，但会占用更多内存
       - 64 是内存与稳定性的平衡点，若内存紧张可降至 32
    
    2. attention_heads = 2
       - 理由：多头注意力允许模型关注不同子空间的信息
       - 2 头是最小有效配置，可减少 50% 的注意力参数
       - 若有剩余算力可增至 4 头
    
    3. hidden_dim = 64
       - 理由：隐藏层维度直接影响参数量
       - 64 维能在表达能力和内存占用间取得平衡
       - 对于简单任务可降至 32 维
    
    4. embed_dim = 32
       - 理由：智能体编码后的嵌入维度
       - 较低的维度减少注意力计算的内存开销
    
    5. tau = 0.005
       - 理由：目标网络软更新系数
       - 较小的值使目标网络更稳定，适合小 batch 训练
    """
    
    def __init__(self):
        # ==================== 核心架构参数 ====================
        self.obs_dim = None           # 观测空间维度（运行时设置）
        self.action_dim = None        # 动作空间维度（运行时设置）
        self.num_agents = None        # 智能体数量（运行时设置）
        
        # ==================== 注意力机制参数 ====================
        self.embed_dim = 32           # 智能体嵌入维度
        self.attention_heads = 2      # 注意力头数（内存受限建议 2-4）
        self.head_dim = None          # 每头维度 = embed_dim / heads
        
        # ==================== 网络结构参数 ====================
        self.hidden_dim = 64          # 隐藏层维度（内存受限建议 64-128）
        
        # ==================== 训练超参数 ====================
        self.batch_size = 64          # 批次大小（内存受限建议 32-128）
        self.buffer_size = 50000      # 经验回放缓冲区大小
        self.gamma = 0.95             # 折扣因子
        self.tau = 0.005              # 目标网络软更新系数
        self.actor_lr = 3e-4          # Actor 学习率
        self.critic_lr = 3e-4         # Critic 学习率
        self.alpha = 0.1              # 熵正则化系数
        self.target_entropy = None    # 目标熵（自动调整）
        
        # ==================== 梯度裁剪 ====================
        self.grad_clip = 0.5          # 梯度裁剪阈值，防止梯度爆炸


# =============================================================================
# 注意力机制模块
# =============================================================================

class ScaledDotProductAttention(nn.Module):
    """
    缩放点积注意力 (Scaled Dot-Product Attention)
    
    【数学原理】
    
    输入：
    - Query (Q): 查询向量，形状 [batch_size, num_heads, seq_len, head_dim]
    - Key (K): 键向量，形状 [batch_size, num_heads, seq_len, head_dim]
    - Value (V): 值向量，形状 [batch_size, num_heads, seq_len, head_dim]
    
    计算过程：
    1. 计算注意力分数：scores = Q · K^T / √d_k
       - √d_k 缩放因子防止点积过大导致 softmax 梯度消失
    
    2. 可选的掩码操作（用于屏蔽无效位置）
    
    3. Softmax 归一化：attention_weights = softmax(scores)
    
    4. 加权求和：output = attention_weights · V
    
    输出：
    - output: 形状 [batch_size, num_heads, seq_len, head_dim]
    - attention_weights: 形状 [batch_size, num_heads, seq_len, seq_len]
    
    【为什么需要缩放因子 1/√d_k？】
    
    当 d_k 较大时，Q·K 的点积结果会非常大，导致 softmax 后梯度接近 0。
    通过除以 √d_k，可以保持方差稳定，确保训练稳定性。
    
    证明：
    假设 Q 和 K 的元素独立同分布，均值为 0，方差为 1
    则 Q·K = Σ(q_i · k_i)，其方差为 d_k
    除以 √d_k 后，方差恢复为 1
    """
    
    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale  # 缩放因子 = 1 / √head_dim
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(
        self, 
        query: torch.Tensor, 
        key: torch.Tensor, 
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        参数:
            query: [batch, heads, seq_len, head_dim]
            key: [batch, heads, seq_len, head_dim]
            value: [batch, heads, seq_len, head_dim]
            mask: 可选的掩码矩阵
        
        返回:
            output: 注意力输出
            attention_weights: 注意力权重（可用于可视化分析）
        """
        # Step 1: 计算 Q·K^T
        # transpose(-2, -1) 交换最后两个维度，实现矩阵转置
        scores = torch.matmul(query, key.transpose(-2, -1))  # [batch, heads, seq_len, seq_len]
        
        # Step 2: 缩放
        scores = scores * self.scale
        
        # Step 3: 应用掩码（如果有）
        if mask is not None:
            # 将掩码位置设为负无穷，softmax 后变为 0
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Step 4: Softmax 归一化得到注意力权重
        attention_weights = self.softmax(scores)
        
        # Step 5: 加权求和 V
        output = torch.matmul(attention_weights, value)  # [batch, heads, seq_len, head_dim]
        
        return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制 (Multi-Head Attention)
    
    【设计理念】
    
    单一注意力头可能只能关注某一类型的信息。多头注意力允许模型：
    1. 将嵌入空间划分为多个子空间
    2. 每个头学习不同的注意力模式
    3. 最后拼接所有头的输出，获得更丰富的表示
    
    【参数计算】
    
    假设 embed_dim = 64, num_heads = 4:
    - 每头维度 head_dim = 64 / 4 = 16
    - 每个头的 Q/K/V 投影矩阵：16 × 16 = 256 参数
    - 3 个投影 × 4 个头 = 3072 参数
    - 输出投影：64 × 64 = 4096 参数
    - 总计约 7K 参数，相比全连接层大幅减少
    
    【内存优化】
    在内存受限环境下，减少头数可以线性降低参数量：
    - 4 头 → 2 头：减少 50% 注意力参数
    - 同时保持 embed_dim 不变，维持表达能力
    """
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        # 计算每头的维度
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim 必须能被 num_heads 整除"
        
        # 缩放因子
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
        # 注意力机制
        self.attention = ScaledDotProductAttention(self.scale)
        
        # Q, K, V 的线性投影（所有头共享）
        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)
        
        # 输出投影
        self.W_o = nn.Linear(embed_dim, embed_dim)
        
        # Dropout 防止过拟合
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self, 
        query: torch.Tensor, 
        key: torch.Tensor, 
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        参数:
            query: [batch_size, seq_len, embed_dim]
            key: [batch_size, seq_len, embed_dim]
            value: [batch_size, seq_len, embed_dim]
            mask: 可选的掩码
        
        返回:
            output: [batch_size, seq_len, embed_dim]
            attention_weights: [batch_size, num_heads, seq_len, seq_len]
        """
        batch_size = query.size(0)
        seq_len = query.size(1)
        
        # Step 1: 线性投影并重塑为多头格式
        # [batch, seq_len, embed_dim] -> [batch, seq_len, num_heads, head_dim]
        q = self.W_q(query).view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.W_k(key).view(batch_size, seq_len, self.num_heads, self.head_dim)
        v = self.W_v(value).view(batch_size, seq_len, self.num_heads, self.head_dim)
        
        # Step 2: 转置为 [batch, num_heads, seq_len, head_dim] 以便并行计算
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # Step 3: 应用缩放点积注意力
        # attention_output: [batch, num_heads, seq_len, head_dim]
        # attention_weights: [batch, num_heads, seq_len, seq_len]
        attention_output, attention_weights = self.attention(q, k, v, mask)
        
        # Step 4: 重塑回 [batch, seq_len, embed_dim]
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.embed_dim
        )
        
        # Step 5: Dropout 和输出投影
        attention_output = self.dropout(attention_output)
        output = self.W_o(attention_output)
        
        return output, attention_weights


# =============================================================================
# MAAC 网络架构
# =============================================================================

class AttentionCritic(nn.Module):
    """
    基于注意力的中心化 Critic 网络
    
    【架构设计】
    
    传统 MADDPG Critic:
        输入：所有智能体的观测 + 动作（拼接）
        问题：输入维度随智能体数量线性增长
    
    MAAC Attention Critic:
        输入：每个智能体的 (观测，动作) 对作为独立 Token
        处理：通过自注意力层动态聚合信息
        优势：输入是序列形式，维度固定，不受智能体数量影响
    
    【Q 值计算流程】
    
    1. 对每个智能体 i，编码其观测 o_i 和动作 a_i：
       h_i = ReLU(W_1 · [o_i; a_i] + b_1)
    
    2. 自注意力层计算智能体间的关系：
       h'_i = MultiHeadAttention(h_1, ..., h_N)
    
    3. 聚合所有智能体信息（平均池化）：
       h_global = Mean(h'_1, ..., h'_N)
    
    4. 输出 Q 值：
       Q = W_2 · ReLU(W_3 · h_global + b_3) + b_2
    
    【注意力权重的物理解释】
    
    在 multi-agent 环境中，注意力权重 α_ij 表示：
    - 智能体 i 在决策时关注智能体 j 的程度
    - 高权重可能意味着：协作关系、竞争关系、或信息依赖
    - 可用于分析智能体间的 emergent communication
    """
    
    def __init__(self, config: MAACConfig):
        super().__init__()
        self.config = config
        
        # 每个智能体的编码网络
        # 输入：obs_dim + action_dim, 输出：embed_dim
        self.agent_encoder = nn.Sequential(
            nn.Linear(config.obs_dim + config.action_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.embed_dim)
        )
        
        # 多头自注意力层
        self.attention = MultiHeadAttention(
            embed_dim=config.embed_dim,
            num_heads=config.attention_heads,
            dropout=0.1
        )
        
        # Critic 输出网络
        # 输入：embed_dim（聚合后的全局表示）
        # 输出：标量 Q 值
        self.q_network = nn.Sequential(
            nn.Linear(config.embed_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1)
        )
    
    def forward(
        self, 
        obs: torch.Tensor,      # [batch, num_agents, obs_dim]
        actions: torch.Tensor   # [batch, num_agents, action_dim]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算 Q 值
        
        参数:
            obs: 所有智能体的观测
            actions: 所有智能体的动作
        
        返回:
            q_values: 每个智能体的 Q 值 [batch, num_agents, 1]
            attention_weights: 注意力权重（用于分析）
        """
        batch_size = obs.size(0)
        num_agents = obs.size(1)
        
        # Step 1: 拼接观测和动作，编码每个智能体
        # [batch, num_agents, obs_dim + action_dim]
        obs_action = torch.cat([obs, actions], dim=-1)
        
        # 重塑为 [batch * num_agents, obs_dim + action_dim] 以便批量处理
        obs_action_flat = obs_action.view(-1, self.config.obs_dim + self.config.action_dim)
        
        # 编码：[batch * num_agents, embed_dim]
        encoded = self.agent_encoder(obs_action_flat)
        
        # 重塑回 [batch, num_agents, embed_dim]
        encoded = encoded.view(batch_size, num_agents, self.config.embed_dim)
        
        # Step 2: 自注意力层
        # 每个智能体关注其他智能体的信息
        attended, attention_weights = self.attention(encoded, encoded, encoded)
        # attended: [batch, num_agents, embed_dim]
        # attention_weights: [batch, num_heads, num_agents, num_agents]
        
        # Step 3: 全局聚合（平均池化）
        # 也可以使用求和或最大池化
        global_repr = attended.mean(dim=1)  # [batch, embed_dim]
        
        # Step 4: 计算 Q 值（每个智能体一个 Q 值）
        # 这里我们为每个智能体计算独立的 Q 值
        q_values = self.q_network(global_repr)  # [batch, 1]
        
        # 如果需要每个智能体的独立 Q 值，可以这样：
        q_values_per_agent = self.q_network(attended)  # [batch, num_agents, 1]
        
        return q_values_per_agent, attention_weights


class AttentionActor(nn.Module):
    """
    基于注意力的 Actor 网络
    
    【设计思路】
    
    Actor 网络同样可以使用注意力机制，但通常采用更轻量的设计：
    1. 编码自身观测
    2. 通过注意力聚合队友信息（可选）
    3. 输出动作分布的参数（均值和标准差）
    
    【与 Critic 的区别】
    
    - Critic 是中心化的，可以访问所有智能体信息
    - Actor 是分布式的，每个智能体独立决策
    - Actor 的注意力主要用于选择性关注队友行为
    """
    
    def __init__(self, config: MAACConfig):
        super().__init__()
        self.config = config
        
        # 自身观测编码
        self.obs_encoder = nn.Sequential(
            nn.Linear(config.obs_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.embed_dim)
        )
        
        # 轻量级注意力（可选，用于关注队友）
        self.attention = MultiHeadAttention(
            embed_dim=config.embed_dim,
            num_heads=min(2, config.attention_heads),  # Actor 使用更少的头
            dropout=0.1
        )
        
        # 动作输出网络
        self.action_network = nn.Sequential(
            nn.Linear(config.embed_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.action_dim)
        )
        
        # 对数标准差（可学习参数）
        self.log_std = nn.Parameter(torch.zeros(config.action_dim))
    
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播，输出动作分布
        
        参数:
            obs: [batch, num_agents, obs_dim]
        
        返回:
            action_mean: 动作均值
            action_log_std: 动作对数标准差
        """
        batch_size = obs.size(0)
        num_agents = obs.size(1)
        
        # 编码自身观测
        # [batch * num_agents, obs_dim] -> [batch * num_agents, embed_dim]
        encoded = self.obs_encoder(obs.view(-1, self.config.obs_dim))
        encoded = encoded.view(batch_size, num_agents, self.config.embed_dim)
        
        # 自注意力聚合（可选）
        attended, _ = self.attention(encoded, encoded, encoded)
        
        # 输出动作均值
        action_mean = self.action_network(attended)
        
        # 广播对数标准差
        action_log_std = self.log_std.unsqueeze(0).unsqueeze(0).expand_as(action_mean)
        
        return action_mean, action_log_std
    
    def get_action(
        self, 
        obs: torch.Tensor, 
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        采样动作
        
        参数:
            obs: 观测
            deterministic: 是否使用确定性动作（仅用于评估）
        
        返回:
            action: 采样的动作
            log_prob: 动作的对数概率
        """
        action_mean, action_log_std = self.forward(obs)
        
        # 创建高斯分布
        std = action_log_std.exp()
        dist = Normal(action_mean, std)
        
        if deterministic:
            action = action_mean
        else:
            action = dist.rsample()  # 重参数化采样，支持反向传播
        
        # 计算对数概率
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        
        # 限制动作范围 [-1, 1]
        action = torch.tanh(action)
        
        return action, log_prob


# =============================================================================
# 经验回放缓冲区
# =============================================================================

class ReplayBuffer:
    """
    经验回放缓冲区 (Experience Replay Buffer)
    
    【作用】
    
    1. 打破数据的时间相关性，使训练更稳定
    2. 重用历史数据，提高样本效率
    3. 支持优先经验回放（Prioritized Experience Replay）
    
    【存储结构】
    
    每条经验包含：
    - obs: 所有智能体的观测 [num_agents, obs_dim]
    - actions: 所有智能体的动作 [num_agents, action_dim]
    - rewards: 所有智能体的奖励 [num_agents, 1]
    - next_obs: 下一时刻的观测
    - dones: 终止标志
    """
    
    def __init__(self, config: MAACConfig):
        self.config = config
        self.buffer_size = config.buffer_size
        self.batch_size = config.batch_size
        
        # 使用列表存储经验
        self.buffer = []
        self.position = 0
    
    def push(
        self, 
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        dones: np.ndarray
    ):
        """添加一条经验到缓冲区"""
        if len(self.buffer) < self.buffer_size:
            self.buffer.append(None)
        
        self.buffer[self.position] = (obs, actions, rewards, next_obs, dones)
        self.position = (self.position + 1) % self.buffer_size
    
    def sample(self) -> Tuple[torch.Tensor, ...]:
        """
        随机采样一个 batch
        
        返回:
            obs, actions, rewards, next_obs, dones
            形状均为 [batch_size, num_agents, ...]
        """
        batch = random.sample(self.buffer, self.batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        
        return (
            torch.FloatTensor(obs),
            torch.FloatTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(next_obs),
            torch.FloatTensor(dones)
        )
    
    def __len__(self):
        return len(self.buffer)


# 需要导入 random 模块
import random


# =============================================================================
# MAAC 算法主类
# =============================================================================

class MAAC:
    """
    多智能体注意力机制 Actor-Critic (MAAC) 算法
    
    【算法流程】
    
    1. 初始化：
       - 创建 Actor 和 Critic 网络
       - 克隆目标网络（用于稳定训练）
       - 初始化优化器
    
    2. 训练循环：
       a. 与环境交互，收集经验
       b. 从回放缓冲区采样 batch
       c. 计算 Critic 损失（TD 误差）
       d. 计算 Actor 损失（策略梯度 + 熵正则）
       e. 更新网络参数
       f. 软更新目标网络
    
    3. 注意力可视化（可选）：
       - 提取注意力权重矩阵
       - 分析智能体间的交互模式
    
    【关键公式推导】
    
    Critic 损失（TD 误差）：
        L(θ) = E[(Q(s, a) - y)^2]
        其中 y = r + γ · (Q_target(s', a') - α · log π(a'|s'))
    
    Actor 损失：
        J(π) = E[α · log π(a|s) - Q(s, a)]
    
    熵正则化：
        鼓励探索，防止过早收敛到次优策略
        H(π) = -E[log π(a|s)]
        目标熵 target_entropy = -dim(action)
    """
    
    def __init__(self, config: MAACConfig):
        self.config = config
        
        # 初始化网络
        self.actor = AttentionActor(config)
        self.critic = AttentionCritic(config)
        self.critic_target = AttentionCritic(config)
        
        # 复制参数到目标网络
        self._soft_update_target_network(1.0)
        
        # 初始化优化器
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_lr
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_lr
        )
        
        # 经验回放缓冲区
        self.replay_buffer = ReplayBuffer(config)
        
        # 目标熵（用于自动调整 alpha）
        if config.target_entropy is None:
            config.target_entropy = -config.action_dim
        
        # 可学习的温度参数 alpha
        self.log_alpha = torch.log(torch.tensor(config.alpha))
        self.alpha_optimizer = torch.optim.Adam(
            [self.log_alpha], lr=config.actor_lr
        )
    
    def _soft_update_target_network(self, tau: float):
        """
        软更新目标网络参数
        
        θ_target = τ · θ + (1-τ) · θ_target
        
        参数:
            tau: 更新系数（通常很小，如 0.005）
        """
        for target_param, param in zip(
            self.critic_target.parameters(), 
            self.critic.parameters()
        ):
            target_param.data.copy_(
                tau * param.data + (1 - tau) * target_param.data
            )
    
    def select_action(
        self, 
        obs: np.ndarray, 
        deterministic: bool = False
    ) -> np.ndarray:
        """
        选择动作
        
        参数:
            obs: 观测 [num_agents, obs_dim]
            deterministic: 是否使用确定性策略
        
        返回:
            action: [num_agents, action_dim]
        """
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0)  # [1, num_agents, obs_dim]
        
        with torch.no_grad():
            action, _ = self.actor.get_action(obs_tensor, deterministic)
        
        return action.squeeze(0).numpy()
    
    def update(self) -> Dict[str, float]:
        """
        执行一次训练更新
        
        返回:
            包含各项损失的字典
        """
        if len(self.replay_buffer) < self.config.batch_size:
            return None
        
        # 采样 batch
        obs, actions, rewards, next_obs, dones = self.replay_buffer.sample()
        
        # ==================== 更新 Critic ====================
        
        with torch.no_grad():
            # 计算下一时刻的动作和 Q 值
            next_action, next_log_prob = self.actor.get_action(next_obs)
            
            # 目标 Q 值
            next_q_values, _ = self.critic_target(next_obs, next_action)
            
            # TD 目标：r + γ · (Q_target - α · log π)
            # 这里使用了熵正则化的 Bellman 备份
            q_target = rewards + self.config.gamma * (
                next_q_values - self.log_alpha.exp() * next_log_prob
            )
        
        # 当前 Q 值
        current_q_values, attention_weights = self.critic(obs, actions)
        
        # Critic 损失（MSE）
        critic_loss = F.mse_loss(current_q_values, q_target)
        
        # 反向传播
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), 
            self.config.grad_clip
        )
        self.critic_optimizer.step()
        
        # ==================== 更新 Actor ====================
        
        # 采样新动作
        new_actions, new_log_prob = self.actor.get_action(obs)
        
        # 计算 Q 值
        q_values, _ = self.critic(obs, new_actions)
        
        # Actor 损失：-Q + α · log π
        actor_loss = (self.log_alpha.exp() * new_log_prob - q_values).mean()
        
        # 反向传播
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(), 
            self.config.grad_clip
        )
        self.actor_optimizer.step()
        
        # ==================== 更新 Alpha (温度参数) ====================
        
        # 自动调整 alpha 以维持目标熵
        alpha_loss = -(self.log_alpha.exp() * (
            new_log_prob + self.config.target_entropy
        ).detach()).mean()
        
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        
        # ==================== 软更新目标网络 ====================
        
        self._soft_update_target_network(self.config.tau)
        
        # 返回训练统计
        return {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss.item(),
            'alpha': self.log_alpha.exp().item(),
            'q_value_mean': current_q_values.mean().item(),
        }
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])


# =============================================================================
# 使用示例
# =============================================================================

if __name__ == "__main__":
    # 配置
    config = MAACConfig()
    config.num_agents = 4       # 4 个智能体
    config.obs_dim = 10         # 每个智能体 10 维观测
    config.action_dim = 2       # 每个智能体 2 维连续动作
    
    # 创建算法实例
    maac = MAAC(config)
    
    # 模拟训练循环
    print("=" * 70)
    print("MAAC 算法训练示例")
    print("=" * 70)
    print(f"智能体数量：{config.num_agents}")
    print(f"观测维度：{config.obs_dim}")
    print(f"动作维度：{config.action_dim}")
    print(f"批次大小：{config.batch_size}")
    print(f"注意力头数：{config.attention_heads}")
    print(f"隐藏层维度：{config.hidden_dim}")
    print("=" * 70)
    
    # 模拟一些数据
    num_agents = config.num_agents
    obs_dim = config.obs_dim
    action_dim = config.action_dim
    
    for episode in range(5):
        # 模拟观测
        obs = np.random.randn(num_agents, obs_dim).astype(np.float32)
        
        # 选择动作
        action = maac.select_action(obs)
        
        # 模拟环境响应
        next_obs = np.random.randn(num_agents, obs_dim).astype(np.float32)
        rewards = np.random.randn(num_agents, 1).astype(np.float32)
        dones = np.array([[0.0]] * num_agents)
        
        # 存储经验
        maac.replay_buffer.push(obs, action, rewards, next_obs, dones)
        
        # 训练
        if len(maac.replay_buffer) >= config.batch_size:
            stats = maac.update()
            if stats:
                print(f"Episode {episode + 1}: "
                      f"Critic Loss = {stats['critic_loss']:.4f}, "
                      f"Actor Loss = {stats['actor_loss']:.4f}, "
                      f"Q Value = {stats['q_value_mean']:.4f}")
    
    print("=" * 70)
    print("训练完成！")
    print("=" * 70)
