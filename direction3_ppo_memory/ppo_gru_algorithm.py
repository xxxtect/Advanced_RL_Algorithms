"""
================================================================================
方向三：智能体长期记忆系统 (Agent Memory Systems)
带 GRU/LSTM 的 PPO 强化学习算法 - 解决部分可观测马尔可夫决策过程 (POMDP)

作者：则青
日期：2026 年 3 月
================================================================================

【算法核心理念】

在真实世界中，智能体很少能获取完整的环境状态：
- 机器人传感器有噪声和盲区
- 扑克牌游戏中看不到对手的牌
- 导航任务中只能看到局部视野

这类问题称为部分可观测马尔可夫决策过程 (POMDP)：
- 观测 o_t ≠ 完整状态 s_t
- 最优决策需要历史信息

解决方案：引入循环神经网络 (RNN) 作为记忆模块
- GRU/LSTM 维护隐藏状态 h_t
- h_t 编码历史信息序列
- 基于 (o_t, h_t) 做决策

【Hidden State 传递逻辑】

Episode 内传递：
    Step 0: h_0 = 0 (零初始化)
    Step 1: h_1 = GRU(o_1, h_0)
    Step 2: h_2 = GRU(o_2, h_1)
    ...
    Step T: h_T = GRU(o_T, h_{T-1})

Episode 间传递：
    - 方案 1：每个 Episode 重置 h_0 = 0
      优点：Episode 独立，训练稳定
      缺点：丢失跨 Episode 的长期信息
    
    - 方案 2：保持 h_T 传递到下一 Episode
      优点：真正的长期记忆
      缺点：梯度累积，可能不稳定
    
    - 方案 3（推荐）：带重置条件的传递
      如果任务逻辑上连续：保持 h
      如果任务独立：重置 h

【BPTT 截断机制】

完整 BPTT (Backpropagation Through Time):
    - 对整个序列反向传播
    - 问题：梯度消失/爆炸，内存占用 O(T)

截断 BPTT (Truncated BPTT):
    - 每 K 步截断梯度流
    - h_k 作为"停止梯度"的边界
    - 实现：detach() 隐藏状态
    
    PyTorch 实现：
        hidden = hidden.detach()  # 截断梯度
        output, hidden = gru(input, hidden)
    
    PPO 中的特殊处理：
    - PPO 使用固定长度 rollout (如 2048 步)
    - 将 rollout 分为多个 segment (如 32 步/段)
    - 每段内完整 BPTT，段间 detach

================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import Tuple, Dict, Optional, List, NamedTuple
import numpy as np
from dataclasses import dataclass


# =============================================================================
# 配置类
# =============================================================================

@dataclass
class PPOGRUConfig:
    """
    PPO-GRU 配置类
    
    【记忆系统设计参数】
    
    1. hidden_dim = 128
       - GRU 隐藏层维度
       - 128 维能编码足够的历史信息
       - 对于简单任务可降至 64
    
    2. num_layers = 1
       - GRU 层数
       - 多层 GRU 可能过拟合
       - 优先增加 hidden_dim 而非层数
    
    3. segment_length = 32
       - BPTT 截断长度
       - 平衡梯度流和内存占用
       - 短序列 (32) 防止梯度消失
    
    4. reset_hidden_on_episode_end = True
       - Episode 结束时重置隐藏状态
       - 对于独立 Episode 任务必须重置
       - 对于连续任务可设为 False
    """
    
    # ==================== 环境参数 ====================
    obs_dim: int = 10           # 观测维度
    action_dim: int = 2         # 动作维度
    
    # ==================== GRU 参数 ====================
    hidden_dim: int = 128       # GRU 隐藏层维度
    num_layers: int = 1         # GRU 层数
    segment_length: int = 32    # BPTT 截断长度
    
    # ==================== PPO 超参数 ====================
    gamma: float = 0.99         # 折扣因子
    gae_lambda: float = 0.95    # GAE 参数
    clip_epsilon: float = 0.2   # PPO 裁剪范围
    ent_coef: float = 0.01      # 熵正则系数
    vf_coef: float = 0.5        # Value 函数损失权重
    max_grad_norm: float = 0.5  # 梯度裁剪
    
    # ==================== 训练参数 ====================
    lr: float = 3e-4            # 学习率
    epochs: int = 10            # 每次更新的 PPO 轮数
    batch_size: int = 64        # mini-batch 大小
    rollout_length: int = 2048  # rollout 总长度
    
    # ==================== 记忆系统参数 ====================
    reset_hidden_on_episode_end: bool = True  # Episode 结束重置隐藏状态


# =============================================================================
# GRU 核心模块
# =============================================================================

class GRUMemory(nn.Module):
    """
    GRU 记忆模块
    
    【GRU vs LSTM 选择】
    
    GRU (Gated Recurrent Unit):
        更新门 z_t = σ(W_z · [h_{t-1}, x_t])
        重置门 r_t = σ(W_r · [h_{t-1}, x_t])
        候选状态 h̃_t = tanh(W_h · [r_t ⊙ h_{t-1}, x_t])
        输出 h_t = (1-z_t) ⊙ h_{t-1} + z_t ⊙ h̃_t
        
        参数：3 × hidden × (hidden + input)
        优势：参数少，训练快，适合大多数 RL 任务
    
    LSTM (Long Short-Term Memory):
        遗忘门 f_t = σ(W_f · [h_{t-1}, x_t])
        输入门 i_t = σ(W_i · [h_{t-1}, x_t])
        输出门 o_t = σ(W_o · [h_{t-1}, x_t])
        细胞状态 c_t = f_t ⊙ c_{t-1} + i_t ⊙ tanh(...)
        隐藏状态 h_t = o_t ⊙ tanh(c_t)
        
        参数：4 × hidden × (hidden + input)
        优势：更长的记忆能力，适合超长序列
    
    【本实现选择 GRU 的原因】
    
    1. RL 任务通常不需要极长记忆（<100 步）
    2. GRU 参数更少，训练更快
    3. 经验表明 GRU 在 RL 中表现与 LSTM 相当
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 1):
        super().__init__()
        
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True  # 输入格式 [batch, seq, feature]
        )
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
    
    def forward(
        self, 
        x: torch.Tensor, 
        hidden: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        参数:
            x: [batch, seq_len, input_dim] 输入序列
            hidden: [num_layers, batch, hidden_dim] 初始隐藏状态
                   如果为 None，自动初始化为零
        
        返回:
            output: [batch, seq_len, hidden_dim] GRU 输出序列
            hidden: [num_layers, batch, hidden_dim] 最终隐藏状态
        
        【隐藏状态形状说明】
        
        PyTorch GRU 的 hidden 状态形状是 (num_layers, batch, hidden_dim)
        而不是 (batch, hidden_dim)，原因：
        
        1. 支持多层 GRU：每层有自己的隐藏状态
        2. 批量处理：batch 维度在中间
        
        单层 GRU 时，可以 squeeze 为 (batch, hidden_dim)
        """
        if hidden is None:
            hidden = self.init_hidden(x.size(0), x.device)
        
        output, hidden = self.gru(x, hidden)
        
        return output, hidden
    
    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """
        初始化零隐藏状态
        
        返回:
            [num_layers, batch_size, hidden_dim]
        """
        return torch.zeros(
            self.num_layers, 
            batch_size, 
            self.hidden_dim, 
            device=device
        )
    
    def detach_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        """
        截断隐藏状态的梯度流（BPTT 截断）
        
        【为什么需要 detach？】
        
        1. 防止梯度爆炸：长序列反向传播时梯度指数增长
        2. 减少内存：不需要存储整个历史计算图
        3. 近似一阶方法：类似 Adam 的动量，只考虑有限历史
        
        【何时调用？】
        
        - 每个 segment 开始时
        - Episode 结束时
        - 内存受限时定期调用
        """
        return hidden.detach()


# =============================================================================
# PPO-GRU 网络架构
# =============================================================================

class ActorCriticGRU(nn.Module):
    """
    带 GRU 的 Actor-Critic 网络
    
    【架构设计】
    
    输入：观测序列 [o_1, o_2, ..., o_T]
    
    1. 观测编码：
       obs_encoder: obs_dim -> hidden_dim
    
    2. GRU 记忆：
       GRU: [obs_encoded] -> [h_1, h_2, ..., h_T]
    
    3. Actor 输出：
       actor: h_t -> 动作分布参数 (mean, std)
    
    4. Critic 输出：
       critic: h_t -> 状态价值 V(s_t)
    
    【参数共享策略】
    
    方案 1：完全共享（本实现）
        GRU 和编码器参数共享
        优点：参数效率高，表征一致
        缺点：Actor 和 Critic 可能互相干扰
    
    方案 2：部分共享
        共享 GRU，独立输出层
        平衡性能和效率
    
    方案 3：完全独立
        Actor 和 Critic 完全独立
        优点：无干扰
        缺点：参数量翻倍
    """
    
    def __init__(self, config: PPOGRUConfig):
        super().__init__()
        self.config = config
        
        # ==================== 观测编码器 ====================
        self.obs_encoder = nn.Sequential(
            nn.Linear(config.obs_dim, config.hidden_dim),
            nn.Tanh()
        )
        
        # ==================== GRU 记忆层 ====================
        self.gru = GRUMemory(
            input_dim=config.hidden_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers
        )
        
        # ==================== Actor 输出层 ====================
        self.actor_mean = nn.Linear(config.hidden_dim, config.action_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(config.action_dim))
        
        # ==================== Critic 输出层 ====================
        self.critic = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.Tanh(),
            nn.Linear(config.hidden_dim, 1)
        )
    
    def forward(
        self, 
        obs_seq: torch.Tensor, 
        hidden: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播（序列模式）
        
        参数:
            obs_seq: [batch, seq_len, obs_dim] 观测序列
            hidden: [num_layers, batch, hidden_dim] 初始隐藏状态
        
        返回:
            action_mean: [batch, seq_len, action_dim] 动作均值
            action_log_std: [batch, seq_len, action_dim] 动作对数标准差
            values: [batch, seq_len, 1] 状态价值
            hidden: [num_layers, batch, hidden_dim] 最终隐藏状态
        """
        batch_size, seq_len, _ = obs_seq.shape
        
        # Step 1: 编码观测
        encoded = self.obs_encoder(obs_seq)  # [batch, seq_len, hidden_dim]
        
        # Step 2: GRU 处理序列
        gru_output, hidden = self.gru(encoded, hidden)  # [batch, seq_len, hidden_dim]
        
        # Step 3: Actor 输出
        action_mean = self.actor_mean(gru_output)  # [batch, seq_len, action_dim]
        action_log_std = self.actor_log_std.unsqueeze(0).unsqueeze(0).expand(
            batch_size, seq_len, self.config.action_dim
        )
        
        # Step 4: Critic 输出
        values = self.critic(gru_output)  # [batch, seq_len, 1]
        
        return action_mean, action_log_std, values, hidden
    
    def get_action(
        self, 
        obs: torch.Tensor, 
        hidden: Optional[torch.Tensor] = None,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        单步动作选择（用于环境交互）
        
        参数:
            obs: [batch, obs_dim] 当前观测
            hidden: [num_layers, batch, hidden_dim] 隐藏状态
            deterministic: 是否确定性选择
        
        返回:
            action: [batch, action_dim]
            log_prob: [batch, 1] 对数概率
            hidden: [num_layers, batch, hidden_dim] 更新后的隐藏状态
        """
        # 增加序列维度
        if obs.dim() == 2:
            obs = obs.unsqueeze(1)  # [batch, 1, obs_dim]
        
        # 前向传播
        action_mean, action_log_std, values, hidden = self.forward(obs, hidden)
        
        # 移除序列维度
        action_mean = action_mean.squeeze(1)  # [batch, action_dim]
        action_log_std = action_log_std.squeeze(1)
        values = values.squeeze(1)
        
        # 创建分布
        std = action_log_std.exp()
        dist = Normal(action_mean, std)
        
        if deterministic:
            action = action_mean
            log_prob = torch.zeros_like(action_mean)
        else:
            action = dist.rsample()
            log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        
        return action, log_prob, hidden
    
    def evaluate_actions(
        self, 
        obs_seq: torch.Tensor, 
        actions: torch.Tensor,
        hidden: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        评估动作（用于 PPO 更新）
        
        参数:
            obs_seq: [batch, seq_len, obs_dim]
            actions: [batch, seq_len, action_dim]
            hidden: 初始隐藏状态
        
        返回:
            log_probs: [batch, seq_len, 1]
            values: [batch, seq_len, 1]
            entropy: [batch, seq_len, 1]
        """
        action_mean, action_log_std, values, _ = self.forward(obs_seq, hidden)
        
        # 计算对数概率
        std = action_log_std.exp()
        dist = Normal(action_mean, std)
        log_probs = dist.log_prob(actions).sum(dim=-1, keepdim=True)
        
        # 计算熵
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        
        return log_probs, values, entropy


# =============================================================================
# 经验缓冲区（带 GRU 支持）
# =============================================================================

@dataclass
class RolloutBuffer:
    """
    PPO Rollout 缓冲区（支持序列数据）
    
    【存储结构】
    
    对于 PPO-GRU，需要存储：
    - obs_seq: 观测序列
    - actions: 动作序列
    - rewards: 奖励序列
    - dones: 终止标志（用于重置隐藏状态）
    - log_probs: 旧策略的对数概率
    - values: 状态价值（用于 GAE 计算）
    
    【隐藏状态处理】
    
    隐藏状态不存储在 buffer 中，而是：
    1. 在 rollout 收集时动态维护
    2. 在 PPO 更新时重新计算
    3. 使用 segment 方式截断梯度
    """
    
    obs: List[np.ndarray]
    actions: List[np.ndarray]
    rewards: List[float]
    dones: List[bool]
    log_probs: List[float]
    values: List[float]
    hidden_states: List[np.ndarray]  # 可选：存储关键隐藏状态
    
    def clear(self):
        """清空缓冲区"""
        self.obs.clear()
        self.actions.clear()
        self.rewards.clear()
        self.dones.clear()
        self.log_probs.clear()
        self.values.clear()
        self.hidden_states.clear()
    
    def __len__(self) -> int:
        return len(self.obs)


# =============================================================================
# PPO-GRU 算法
# =============================================================================

class PPOGRU:
    """
    带 GRU 记忆的 PPO 算法
    
    【完整训练流程】
    
    1. Rollout 收集：
       for t in range(rollout_length):
           action, log_prob, value, hidden = policy(obs, hidden)
           next_obs, reward, done, _ = env.step(action)
           store(obs, action, reward, done, log_prob, value)
           if done: hidden = reset()
    
    2. GAE 优势计算：
       δ_t = r_t + γ·V(s_{t+1}) - V(s_t)
       A_t = δ_t + γ·λ·A_{t+1}
    
    3. PPO 更新（多轮）：
       for epoch in range(epochs):
           for batch in mini_batches:
               # 重新计算 GRU 隐藏状态
               log_probs_new, values_new, entropy = policy.evaluate(batch)
               
               # PPO-Clip 损失
               ratio = exp(log_probs_new - log_probs_old)
               L_clip = min(ratio·A, clip(ratio, 1-ε, 1+ε)·A)
               
               # Value 损失
               L_vf = (values_new - V_target)²
               
               # 总损失
               L = -L_clip + c1·L_vf - c2·entropy
    
    【BPTT 截断实现】
    
    在 PPO 更新中：
    
    # 将 rollout 分为多个 segment
    segment_length = 32
    num_segments = rollout_length // segment_length
    
    for seg_idx in range(num_segments):
        # 获取 segment 数据
        obs_seg = obs[seg_start:seg_end]
        
        # 获取或初始化隐藏状态
        if seg_idx == 0:
            hidden = init_hidden()
        else:
            hidden = prev_hidden.detach()  # 截断梯度
        
        # 前向传播
        output, hidden = gru(obs_seg, hidden)
        
        # 计算损失...
    
    【与外部记忆系统交互】
    
    在大型自动智能体框架中：
    
    class ExternalMemorySystem:
        def __init__(self):
            self.long_term_memory = []  # 长期记忆
            self.working_memory = {}    # 工作记忆
        
        def store(self, experience):
            # 存储经验到长期记忆
            pass
        
        def retrieve(self, query):
            # 根据查询检索相关记忆
            pass
    
    # PPO-GRU 与外部记忆交互
    class PPOWithExternalMemory(PPOGRU):
        def select_action(self, obs, memory_system):
            # 从外部记忆检索
            relevant_memories = memory_system.retrieve(obs)
            
            # 拼接观测和记忆
            augmented_obs = concat(obs, relevant_memories)
            
            # 通过 GRU
            action, _, hidden = policy(augmented_obs, hidden)
            
            return action
    """
    
    def __init__(self, config: PPOGRUConfig):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 网络
        self.policy = ActorCriticGRU(config).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=config.lr
        )
        
        # Rollout 缓冲区
        self.buffer = self._create_empty_buffer()
        
        # 当前隐藏状态
        self.current_hidden = None
    
    def _create_empty_buffer(self) -> RolloutBuffer:
        return RolloutBuffer(
            obs=[],
            actions=[],
            rewards=[],
            dones=[],
            log_probs=[],
            values=[],
            hidden_states=[]
        )
    
    def reset_hidden(self, batch_size: int = 1):
        """重置隐藏状态（Episode 开始时调用）"""
        self.current_hidden = torch.zeros(
            self.config.num_layers,
            batch_size,
            self.config.hidden_dim,
            device=self.device
        )
    
    def select_action(
        self, 
        obs: np.ndarray, 
        deterministic: bool = False
    ) -> Tuple[np.ndarray, float, float]:
        """
        选择动作
        
        参数:
            obs: [obs_dim] 当前观测
            deterministic: 是否确定性选择
        
        返回:
            action: [action_dim]
            log_prob: 对数概率
            value: 状态价值
        """
        # 初始化隐藏状态（如果未初始化）
        if self.current_hidden is None:
            self.reset_hidden()
        
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action, log_prob, value, self.current_hidden = \
                self.policy.get_action(obs_tensor, self.current_hidden, deterministic)
            
            # 检查是否终止（用于隐藏状态重置）
            # 在实际使用中，需要在环境 step 后检查 done
        
        return (
            action.squeeze(0).cpu().numpy(),
            log_prob.squeeze(0).cpu().item(),
            value.squeeze(0).cpu().item()
        )
    
    def store_transition(
        self, 
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
        log_prob: float,
        value: float
    ):
        """存储转移"""
        self.buffer.obs.append(obs.copy())
        self.buffer.actions.append(action.copy())
        self.buffer.rewards.append(reward)
        self.buffer.dones.append(done)
        self.buffer.log_probs.append(log_prob)
        self.buffer.values.append(value)
    
    def compute_gae(
        self, 
        rewards: np.ndarray, 
        values: np.ndarray, 
        dones: np.ndarray,
        next_value: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算 GAE (Generalized Advantage Estimation) 优势
        
        【GAE 公式推导】
        
        TD 误差：
            δ_t = r_t + γ·V(s_{t+1}) - V(s_t)
        
        n 步优势：
            A_t^(n) = δ_t + γ·λ·δ_{t+1} + ... + γ^{n-1}·λ^{n-1}·δ_{t+n-1}
        
        GAE(γ, λ):
            A_t^GAE = (1-λ)·(A_t^(1) + λ·A_t^(2) + λ²·A_t^(3) + ...)
                    = Σ_{l=0}^{∞} (γ·λ)^l · δ_{t+l}
        
        参数:
            rewards: [T]
            values: [T]
            dones: [T]
            next_value: V(s_{T+1})
        
        返回:
            advantages: [T]
            returns: [T]
        """
        gamma = self.config.gamma
        gae_lambda = self.config.gae_lambda
        
        # 添加 next_value
        values = np.append(values, next_value)
        
        advantages = []
        gae = 0
        
        # 反向计算优势
        for t in reversed(range(len(rewards))):
            # TD 误差
            delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
            
            # GAE 累积
            gae = delta + gamma * gae_lambda * (1 - dones[t]) * gae
            
            advantages.insert(0, gae)
        
        advantages = np.array(advantages)
        
        # 计算回报（returns = advantages + values）
        returns = advantages + values[:-1]
        
        return advantages, returns
    
    def update(self, next_value: float) -> Dict[str, float]:
        """
        执行 PPO 更新
        
        返回:
            训练统计信息
        """
        # 转换为 numpy 数组
        obs = np.array(self.buffer.obs)
        actions = np.array(self.buffer.actions)
        rewards = np.array(self.buffer.rewards)
        dones = np.array(self.buffer.dones, dtype=np.float32)
        log_probs = np.array(self.buffer.log_probs)
        values = np.array(self.buffer.values)
        
        # 计算 GAE 优势
        advantages, returns = self.compute_gae(rewards, values, dones, next_value)
        
        # 标准化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 转换为 PyTorch 张量
        obs_tensor = torch.FloatTensor(obs).to(self.device)
        actions_tensor = torch.FloatTensor(actions).to(self.device)
        old_log_probs_tensor = torch.FloatTensor(log_probs).to(self.device)
        advantages_tensor = torch.FloatTensor(advantages).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        
        # 创建数据集
        dataset_size = len(obs)
        
        # PPO 更新（多轮）
        total_losses = []
        
        for epoch in range(self.config.epochs):
            # 打乱数据
            indices = np.random.permutation(dataset_size)
            
            # Mini-batch 更新
            for start in range(0, dataset_size, self.config.batch_size):
                end = start + self.config.batch_size
                batch_indices = indices[start:end]
                
                # 获取 batch 数据
                batch_obs = obs_tensor[batch_indices]
                batch_actions = actions_tensor[batch_indices]
                batch_old_log_probs = old_log_probs_tensor[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]
                
                # 重新计算隐藏状态（关键！）
                # 对于 GRU，需要在 batch 内维护隐藏状态
                # 这里简化处理：假设 batch 内样本独立
                
                # 评估当前策略
                new_log_probs, values_pred, entropy = self.policy.evaluate_actions(
                    batch_obs.unsqueeze(1),  # 添加序列维度
                    batch_actions.unsqueeze(1)
                )
                
                new_log_probs = new_log_probs.squeeze(1)
                values_pred = values_pred.squeeze(1)
                entropy = entropy.squeeze(1)
                
                # PPO-Clip 损失
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(
                    ratio, 
                    1 - self.config.clip_epsilon, 
                    1 + self.config.clip_epsilon
                ) * batch_advantages
                
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value 损失
                value_loss = F.mse_loss(values_pred, batch_returns)
                
                # 熵损失（鼓励探索）
                entropy_loss = -entropy.mean()
                
                # 总损失
                loss = (
                    policy_loss +
                    self.config.vf_coef * value_loss +
                    self.config.ent_coef * entropy_loss
                )
                
                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(),
                    self.config.max_grad_norm
                )
                
                self.optimizer.step()
                
                total_losses.append(loss.item())
        
        # 清空缓冲区
        self.buffer = self._create_empty_buffer()
        
        # 重置隐藏状态
        self.reset_hidden()
        
        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy': entropy_loss.item(),
            'total_loss': np.mean(total_losses),
            'clip_fraction': (torch.abs(ratio - 1) > self.config.clip_epsilon).float().mean().item()
        }
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'policy': self.policy.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path)
        self.policy.load_state_dict(checkpoint['policy'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])


# =============================================================================
# 外部记忆系统接口示例
# =============================================================================

class MemorySystem:
    """
    外部记忆系统接口示例
    
    【设计目的】
    
    在大型自动智能体框架中，PPO-GRU 模块可以与外部记忆系统交互：
    
    1. 长期记忆 (Long-term Memory):
       - 存储历史经验
       - 支持检索和回放
    
    2. 工作记忆 (Working Memory):
       - 临时存储当前任务相关信息
       - 类似人类的"短期记忆"
    
    3. 情景记忆 (Episodic Memory):
       - 存储特定 episode 的完整轨迹
       - 支持"回忆"过去经历
    
    【与 GRU 的关系】
    
    GRU 隐藏状态 h_t 是"隐式记忆"：
    - 优点：端到端训练，无需手动设计
    - 缺点：容量有限，难以解释
    
    外部记忆系统是"显式记忆"：
    - 优点：容量大，可解释，可手动操作
    - 缺点：需要额外的检索机制
    
    最佳实践：结合两者
    - GRU 处理短期时序依赖
    - 外部记忆存储长期知识
    """
    
    def __init__(self, capacity: int = 1000):
        self.capacity = capacity
        self.memories = []
    
    def store(self, key: str, value: dict):
        """存储记忆"""
        if len(self.memories) >= self.capacity:
            self.memories.pop(0)  # FIFO 移除
        self.memories.append({'key': key, 'value': value, 'timestamp': len(self.memories)})
    
    def retrieve(self, query: str, top_k: int = 5) -> List[dict]:
        """
        检索记忆
        
        简单实现：基于关键词匹配
        实际使用：可以用向量相似度检索
        """
        # 简单匹配
        matched = [m for m in self.memories if query.lower() in m['key'].lower()]
        return matched[-top_k:]  # 返回最近的
    
    def clear(self):
        """清空记忆"""
        self.memories.clear()


class PPOWithExternalMemory(PPOGRU):
    """
    带外部记忆的 PPO-GRU 示例
    
    展示如何将强化学习模块与外部记忆系统集成
    """
    
    def __init__(self, config: PPOGRUConfig, memory_capacity: int = 100):
        super().__init__(config)
        self.memory_system = MemorySystem(capacity=memory_capacity)
    
    def select_action_with_memory(
        self, 
        obs: np.ndarray,
        context: str = "",
        deterministic: bool = False
    ) -> Tuple[np.ndarray, float, float]:
        """
        带记忆检索的动作选择
        
        参数:
            obs: 当前观测
            context: 用于检索记忆的上下文
            deterministic: 是否确定性选择
        
        返回:
            action, log_prob, value
        """
        # 从外部记忆检索相关信息
        relevant_memories = self.memory_system.retrieve(context)
        
        # 将记忆编码为向量（简化：随机投影）
        if relevant_memories:
            memory_vector = np.random.randn(self.config.hidden_dim) * 0.1
        else:
            memory_vector = np.zeros(self.config.hidden_dim)
        
        # 增强观测（拼接记忆）
        augmented_obs = np.concatenate([obs, memory_vector[:self.config.obs_dim]])
        
        # 通过策略网络
        return self.select_action(augmented_obs[:self.config.obs_dim], deterministic)
    
    def store_experience_in_memory(
        self, 
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool
    ):
        """将重要经验存储到外部记忆"""
        if reward > 1.0:  # 高奖励经验值得记住
            self.memory_system.store(
                key=f"obs_{len(self.memory_system.memories)}",
                value={
                    'obs': obs.tolist(),
                    'action': action.tolist(),
                    'reward': reward
                }
            )


# =============================================================================
# 使用示例
# =============================================================================

if __name__ == "__main__":
    # 配置
    config = PPOGRUConfig(
        obs_dim=10,
        action_dim=2,
        hidden_dim=64,       # 小一点便于演示
        rollout_length=128,  # 短一点便于演示
        epochs=4,
        batch_size=32
    )
    
    # 创建算法实例
    ppo_gru = PPOGRU(config)
    
    print("=" * 70)
    print("PPO-GRU 算法示例（带记忆系统）")
    print("=" * 70)
    print(f"观测维度：{config.obs_dim}")
    print(f"动作维度：{config.action_dim}")
    print(f"GRU 隐藏维度：{config.hidden_dim}")
    print(f"GRU 层数：{config.num_layers}")
    print(f"BPTT 截断长度：{config.segment_length}")
    print(f"Rollout 长度：{config.rollout_length}")
    print("=" * 70)
    
    # 模拟训练
    num_episodes = 3
    steps_per_episode = 50
    
    for episode in range(num_episodes):
        # Episode 开始：重置隐藏状态
        ppo_gru.reset_hidden()
        
        episode_reward = 0
        
        for step in range(steps_per_episode):
            # 模拟观测
            obs = np.random.randn(config.obs_dim).astype(np.float32)
            
            # 选择动作
            action, log_prob, value = ppo_gru.select_action(obs)
            
            # 模拟环境响应
            reward = np.random.randn() * 0.1
            done = (step == steps_per_episode - 1)
            
            # 存储转移
            ppo_gru.store_transition(obs, action, reward, done, log_prob, value)
            
            episode_reward += reward
            
            if done:
                # Episode 结束：重置隐藏状态
                ppo_gru.reset_hidden()
                break
        
        # 更新策略（如果收集了足够的经验）
        if len(ppo_gru.buffer) >= config.rollout_length // 4:
            # 估计 next_value
            next_obs = np.random.randn(config.obs_dim).astype(np.float32)
            _, _, next_value = ppo_gru.select_action(next_obs)
            
            stats = ppo_gru.update(next_value)
            
            print(f"Episode {episode + 1}: "
                  f"Reward = {episode_reward:.2f}, "
                  f"Total Loss = {stats['total_loss']:.4f}")
    
    print("=" * 70)
    print("训练完成！")
    print("=" * 70)
    
    # 外部记忆系统示例
    print("\n外部记忆系统示例:")
    print("-" * 40)
    
    ppo_memory = PPOWithExternalMemory(config, memory_capacity=50)
    
    # 存储一些经验
    for i in range(5):
        obs = np.random.randn(config.obs_dim)
        action = np.random.randn(config.action_dim)
        reward = np.random.randn()
        
        ppo_memory.store_experience_in_memory(obs, action, reward, done=False)
    
    # 检索记忆
    memories = ppo_memory.memory_system.retrieve("obs", top_k=3)
    print(f"检索到 {len(memories)} 条记忆")
    
    print("=" * 70)
