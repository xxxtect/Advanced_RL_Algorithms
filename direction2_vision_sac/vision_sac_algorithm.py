"""
================================================================================
方向二：视觉表征与端到端控制 (Vision-Based RL)
卷积神经网络 (CNN) 编码器 + SAC 端到端强化学习智能体

作者：则青
日期：2026 年 3 月
================================================================================

【算法核心理念】

端到端强化学习 (End-to-End RL) 是机器人视觉控制的终极形态：
- 输入：原始像素图像（如 84×84×3）
- 输出：连续动作（如关节力矩、速度命令）
- 核心挑战：如何从高维视觉输入中提取有效的状态表征

本实现结合：
1. 轻量化 CNN 编码器（使用深度可分离卷积）
2. SAC (Soft Actor-Critic) 算法
3. 表征学习与决策控制的端到端训练

【网络架构设计】

传统 CNN 编码器 (如 Nature DQN):
    Conv(32) -> Conv(64) -> Conv(64) -> FC(512) -> Latent
    参数量：~2M，计算量大

深度可分离卷积 (Depthwise Separable Conv):
    将标准卷积分解为：
    1. Depthwise Conv: 每个通道独立卷积
    2. Pointwise Conv: 1×1 卷积融合通道
    
    参数量减少：约 8-9 倍
    计算量减少：约 3-5 倍

【梯度反向传播路径】

SAC 的双 Q 网络 -> CNN 编码器的梯度流：

    1. 计算 Critic 损失：L_critic = (Q - Q_target)²
    2. 梯度从 Q 值反向传播：
       ∂L/∂Q -> ∂L/∂FC -> ∂L/∂CNN_Layer3 -> ∂L/∂CNN_Layer2 -> ∂L/∂CNN_Layer1
    3. 编码器参数更新：θ_encoder = θ_encoder - lr · ∂L/∂θ_encoder

    关键点：
    - 梯度通过 ReLU 激活函数时会稀疏化（负值区域梯度为 0）
    - 池化层会放大梯度（max pooling 的梯度为 1 或 0）
    - BatchNorm 有助于梯度稳定流动

【内存优化策略】

针对 8GB 内存、无强力 GPU 的环境：

1. 深度可分离卷积：
   - 标准 3×3 Conv(32 通道): 3×3×3×32 = 864 参数
   - Depthwise(32) + Pointwise(32): 3×3×32 + 1×1×32×32 = 1312 参数
   - 但输出通道相同时，总参数量减少约 8 倍

2. 减少通道数：
   - 第一层从 32 降至 16 通道
   - 最大通道数限制为 64

3. 小图像尺寸：
   - 输入 64×64 而非 84×84
   - 减少 40% 的像素处理量

4. 批次大小：
   - Batch Size = 32-64
   - 平衡梯度稳定性和内存占用

================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import Tuple, Dict, Optional, List
import numpy as np
import math


# =============================================================================
# 配置类
# =============================================================================

class VisionSACConfig:
    """
    Vision-Based SAC 配置类
    
    【内存受限环境优化参数】
    
    1. image_size = 64
       - 标准尺寸为 84×84（Atari 惯例）
       - 64×64 减少 48% 的像素，显著降低计算量
       - 对于简单任务足够有效
    
    2. conv_channels = [16, 32, 64]
       - 标准配置：[32, 64, 64]
       - 减少第一层通道数，因为早期特征较简单
       - 最大通道数限制为 64
    
    3. use_depthwise_conv = True
       - 启用深度可分离卷积
       - 减少 8-9 倍参数量
    
    4. latent_dim = 128
       - 表征向量维度
       - 256 维对于大多数任务过于冗余
       - 128 维在表达能力和效率间平衡
    
    5. batch_size = 32
       - 图像输入占用更多内存
       - 32 是推荐的最小批次
    """
    
    def __init__(self):
        # ==================== 图像输入参数 ====================
        self.image_height = 64        # 图像高度（内存受限建议 64）
        self.image_width = 64         # 图像宽度
        self.image_channels = 3       # RGB 三通道
        
        # ==================== CNN 架构参数 ====================
        self.conv_channels = [16, 32, 64]  # 每层通道数（从 16 开始）
        self.use_depthwise_conv = True     # 启用深度可分离卷积
        self.latent_dim = 128              # 表征向量维度
        
        # ==================== SAC 超参数 ====================
        self.hidden_dim = 128              # Q 网络和 Actor 隐藏层维度
        self.batch_size = 32               # 批次大小（图像输入建议 32-64）
        self.buffer_size = 50000           # 回放缓冲区大小
        self.gamma = 0.99                  # 折扣因子
        self.tau = 0.005                   # 目标网络软更新系数
        self.actor_lr = 3e-4               # Actor 学习率
        self.critic_lr = 3e-4              # Critic 学习率
        self.alpha = 0.2                   # 熵正则化系数（视觉任务需要更多探索）
        self.target_entropy = None         # 目标熵
        
        # ==================== 梯度裁剪 ====================
        self.grad_clip = 1.0               # 梯度裁剪（CNN 梯度可能较大）


# =============================================================================
# 深度可分离卷积模块
# =============================================================================

class DepthwiseSeparableConv(nn.Module):
    """
    深度可分离卷积 (Depthwise Separable Convolution)
    
    【原理详解】
    
    标准卷积 vs 深度可分离卷积：
    
    标准卷积 (Standard Convolution):
        输入：H×W×C_in
        卷积核：K×K×C_in×C_out
        输出：H'×W'×C_out
        参数量：K² × C_in × C_out
        计算量：K² × C_in × C_out × H' × W'
    
    深度可分离卷积 (Depthwise Separable Conv):
        Step 1 - Depthwise Conv:
            每个通道独立卷积
            卷积核：K×K×C_in×1
            参数量：K² × C_in
        
        Step 2 - Pointwise Conv:
            1×1 卷积融合通道
            卷积核：1×1×C_in×C_out
            参数量：C_in × C_out
        
        总参数量：K² × C_in + C_in × C_out
        减少比例：(K² × C_in × C_out) / (K² × C_in + C_in × C_out)
                ≈ C_out / (K² + C_out)  当 C_out >> K²
                ≈ 8-9 倍 (当 K=3, C_out=32)
    
    【为什么能减少计算量？】
    
    标准卷积同时学习：
    1. 空间特征（同一通道内的模式）
    2. 通道特征（跨通道的组合）
    
    深度可分离卷积分解这两个任务：
    - Depthwise: 专注空间特征
    - Pointwise: 专注通道组合
    
    这种分解在保持表达能力的同时大幅减少参数。
    
    【适用场景】
    
    ✓ 移动设备部署 (MobileNet)
    ✓ 实时视频处理
    ✓ 内存受限环境
    ✗ 需要极强空间建模的任务（如密集预测）
    """
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1
    ):
        super().__init__()
        
        # Depthwise 卷积：每个输入通道独立卷积
        # groups=in_channels 实现通道独立
        self.depthwise = nn.Conv2d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,  # 关键：分组卷积，每组一个通道
            bias=False
        )
        
        # Pointwise 卷积：1×1 卷积融合通道
        self.pointwise = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False
        )
        
        # BatchNorm 加速训练
        self.bn = nn.BatchNorm2d(out_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: [batch, in_channels, height, width]
        
        返回:
            [batch, out_channels, height', width']
        """
        # Depthwise 卷积
        x = self.depthwise(x)
        
        # Pointwise 卷积
        x = self.pointwise(x)
        
        # BatchNorm
        x = self.bn(x)
        
        return x


# =============================================================================
# CNN 编码器
# =============================================================================

class CNNEncoder(nn.Module):
    """
    轻量化 CNN 图像编码器
    
    【架构设计】
    
    输入：[batch, 3, 64, 64] RGB 图像
    
    Layer 1:
        Conv(3 -> 16, 3×3, stride=2)  # 下采样
        -> [batch, 16, 32, 32]
        ReLU
    
    Layer 2:
        DepthwiseSeparableConv(16 -> 32, 3×3, stride=2)
        -> [batch, 32, 16, 16]
        ReLU
    
    Layer 3:
        DepthwiseSeparableConv(32 -> 64, 3×3, stride=2)
        -> [batch, 64, 8, 8]
        ReLU
    
    Flatten:
        -> [batch, 64 × 8 × 8] = [batch, 4096]
    
    FC Projection:
        Linear(4096 -> 128)
        -> [batch, 128] (Latent Vector)
    
    【参数量计算】
    
    Conv1: 3×3×3×16 = 432
    DWConv2: 3×3×16 + 1×1×16×32 = 656
    DWConv3: 3×3×32 + 1×1×32×64 = 2336
    FC: 4096×128 + 128 = 524,416
    
    总计：~528K 参数
    
    对比标准 CNN（无深度可分离）：
    Conv1: 432
    Conv2: 3×3×16×32 = 4608
    Conv3: 3×3×32×64 = 18432
    FC: 524,416
    
    总计：~548K 参数
    
    卷积层参数减少：(432+4608+18432) / (432+656+2336) ≈ 6.8 倍
    """
    
    def __init__(self, config: VisionSACConfig):
        super().__init__()
        self.config = config
        
        # 计算卷积输出尺寸
        # 假设输入 64×64，每层 stride=2
        h, w = config.image_height, config.image_width
        for _ in range(3):
            h = (h - 1) // 2 + 1
            w = (w - 1) // 2 + 1
        self.flat_dim = config.conv_channels[-1] * h * w
        
        # ==================== 卷积层 ====================
        
        # 第一层：标准卷积（处理 RGB 输入）
        self.conv1 = nn.Sequential(
            nn.Conv2d(
                in_channels=config.image_channels,
                out_channels=config.conv_channels[0],
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(config.conv_channels[0]),
            nn.ReLU()
        )
        
        # 第二层：深度可分离卷积（可选）
        if config.use_depthwise_conv:
            self.conv2 = nn.Sequential(
                DepthwiseSeparableConv(
                    in_channels=config.conv_channels[0],
                    out_channels=config.conv_channels[1],
                    kernel_size=3,
                    stride=2
                ),
                nn.ReLU()
            )
            
            self.conv3 = nn.Sequential(
                DepthwiseSeparableConv(
                    in_channels=config.conv_channels[1],
                    out_channels=config.conv_channels[2],
                    kernel_size=3,
                    stride=2
                ),
                nn.ReLU()
            )
        else:
            # 标准卷积备选
            self.conv2 = nn.Sequential(
                nn.Conv2d(
                    in_channels=config.conv_channels[0],
                    out_channels=config.conv_channels[1],
                    kernel_size=3,
                    stride=2,
                    padding=1
                ),
                nn.BatchNorm2d(config.conv_channels[1]),
                nn.ReLU()
            )
            
            self.conv3 = nn.Sequential(
                nn.Conv2d(
                    in_channels=config.conv_channels[1],
                    out_channels=config.conv_channels[2],
                    kernel_size=3,
                    stride=2,
                    padding=1
                ),
                nn.BatchNorm2d(config.conv_channels[2]),
                nn.ReLU()
            )
        
        # ==================== 全连接投影层 ====================
        # 将卷积特征映射到潜在空间
        self.latent_projection = nn.Sequential(
            nn.Linear(self.flat_dim, config.latent_dim),
            nn.LayerNorm(config.latent_dim)  # LayerNorm 更稳定
        )
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        编码图像为潜在向量
        
        【梯度流动说明】
        
        假设损失为 L，潜在向量为 z，输入图像为 x：
        
        1. 前向传播：
           z = FC(Flatten(Conv3(Conv2(Conv1(x)))))
        
        2. 反向传播（链式法则）：
           ∂L/∂Conv1_weight = ∂L/∂z · ∂z/∂Conv1_weight
                           = ∂L/∂z · ∂z/∂FC_out · ∂FC_out/∂Flat · ∂Flat/∂Conv3_out
                             · ∂Conv3_out/∂Conv2_out · ∂Conv2_out/∂Conv1_out
                             · ∂Conv1_out/∂Conv1_weight
        
        3. 关键观察：
           - ReLU 的梯度：输入>0 时为 1，否则为 0（稀疏梯度）
           - MaxPool 的梯度：最大值位置为 1，其余为 0
           - BatchNorm 的梯度：标准化后缩放
        
        参数:
            images: [batch, channels, height, width]
        
        返回:
            latent: [batch, latent_dim]
        """
        # 卷积编码
        x = self.conv1(images)    # [batch, 16, 32, 32]
        x = self.conv2(x)         # [batch, 32, 16, 16]
        x = self.conv3(x)         # [batch, 64, 8, 8]
        
        # 展平
        x = x.view(x.size(0), -1)  # [batch, 4096]
        
        # 投影到潜在空间
        latent = self.latent_projection(x)  # [batch, 128]
        
        return latent


# =============================================================================
# SAC 网络架构
# =============================================================================

class QNetwork(nn.Module):
    """
    Q 网络（Critic）
    
    【双 Q 网络设计】
    
    SAC 使用两个独立的 Q 网络 Q1 和 Q2，取最小值：
    Q_target = min(Q1(s, a), Q2(s, a))
    
    原因：
    1. 单个 Q 网络倾向于高估（overestimation）
    2. 取最小值提供保守估计，防止 Q 值膨胀
    3. 类似 Double DQN 的思想
    
    【输入处理】
    
    输入：潜在向量 z（来自 CNN 编码器）+ 动作 a
    输出：标量 Q 值
    
    架构：
        [z; a] -> FC(128+action_dim) -> ReLU -> FC(128) -> ReLU -> FC(1)
    """
    
    def __init__(self, config: VisionSACConfig):
        super().__init__()
        
        # Q1 网络
        self.q1 = nn.Sequential(
            nn.Linear(config.latent_dim + config.conv_channels[-1], config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1)
        )
        
        # Q2 网络（独立初始化）
        self.q2 = nn.Sequential(
            nn.Linear(config.latent_dim + config.conv_channels[-1], config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1)
        )
    
    def forward(
        self, 
        latent: torch.Tensor, 
        action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算双 Q 值
        
        参数:
            latent: [batch, latent_dim] - CNN 编码的潜在向量
            action: [batch, action_dim] - 动作
        
        返回:
            q1, q2: 两个 Q 网络的输出
        """
        # 拼接潜在向量和动作
        x = torch.cat([latent, action], dim=-1)
        
        q1 = self.q1(x)
        q2 = self.q2(x)
        
        return q1, q2


class ActorNetwork(nn.Module):
    """
    Actor 网络（策略网络）
    
    【输出分布】
    
    输出高斯分布的参数：
    - mean: 动作均值
    - log_std: 动作对数标准差（可学习或固定）
    
    动作采样：
    a ~ N(mean, std)
    a = tanh(a)  # 限制在 [-1, 1]
    
    【重参数化技巧】
    
    直接采样不可导，使用重参数化：
    a = mean + std · ε,  其中 ε ~ N(0, 1)
    
    这样梯度可以通过 mean 和 std 反向传播。
    """
    
    def __init__(self, config: VisionSACConfig, action_dim: int):
        super().__init__()
        self.action_dim = action_dim
        
        self.network = nn.Sequential(
            nn.Linear(config.latent_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, action_dim)
        )
        
        # 可学习的对数标准差
        self.log_std = nn.Parameter(torch.zeros(action_dim))
    
    def forward(
        self, 
        latent: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        输出动作分布参数
        
        参数:
            latent: [batch, latent_dim]
        
        返回:
            mean: 动作均值
            log_std: 动作对数标准差
        """
        mean = self.network(latent)
        log_std = self.log_std.unsqueeze(0).expand_as(mean)
        
        return mean, log_std
    
    def get_action(
        self, 
        latent: torch.Tensor, 
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        采样动作
        
        参数:
            latent: 潜在向量
            deterministic: 是否使用确定性动作（评估时用）
        
        返回:
            action: [batch, action_dim]
            log_prob: 动作的对数概率
        """
        mean, log_std = self.forward(latent)
        std = log_std.exp()
        
        # 创建高斯分布
        dist = Normal(mean, std)
        
        if deterministic:
            action = mean
            log_prob = torch.zeros_like(mean)
        else:
            # 重参数化采样（可导）
            action = dist.rsample()
            # 计算对数概率
            log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        
        # Tanh  squashing
        action = torch.tanh(action)
        
        # 修正对数概率（Tanh 变换的 Jacobian）
        # log p(tanh(a)) = log p(a) - Σ log(1 - tanh(a)²)
        log_prob = log_prob - (2 * (math.log(2) - action - F.softplus(-2 * action))).sum(
            dim=-1, keepdim=True
        )
        
        return action, log_prob


# =============================================================================
# Vision-Based SAC 算法
# =============================================================================

class VisionSAC:
    """
    视觉端到端 SAC 算法
    
    【完整训练流程】
    
    1. 输入处理：
       图像 (84×84×3) -> CNN 编码器 -> 潜在向量 z (128 维)
    
    2. Actor 更新：
       z -> Actor -> 动作分布 π(a|z)
       采样动作 a，计算 Q(z, a)
       损失：J(π) = E[α·log π(a|z) - Q(z, a)]
    
    3. Critic 更新：
       Q_target = r + γ·(min(Q1', Q2') - α·log π')
       损失：L(Q) = (Q - Q_target)²
    
    4. 梯度反向传播：
       ∂L/∂Q -> ∂L/∂z -> ∂L/∂CNN
       编码器与 Q 网络联合训练
    
    【端到端训练的关键】
    
    - CNN 编码器没有独立的监督信号
    - 梯度完全来自 SAC 的 Q 值和策略损失
    - 编码器学习"对决策有用"的表征
    - 这是一个自监督的表征学习过程
    """
    
    def __init__(self, config: VisionSACConfig, action_dim: int):
        self.config = config
        self.action_dim = action_dim
        
        # ==================== 网络初始化 ====================
        
        # CNN 编码器
        self.encoder = CNNEncoder(config)
        
        # Q 网络（双网络）
        self.q_network = QNetwork(config)
        self.q_network_target = QNetwork(config)
        
        # Actor 网络
        self.actor = ActorNetwork(config, action_dim)
        
        # 复制参数到目标网络
        self._soft_update_target_network(1.0)
        
        # ==================== 优化器 ====================
        
        # 编码器使用较小的学习率（微调）
        self.encoder_optimizer = torch.optim.Adam(
            self.encoder.parameters(), lr=config.critic_lr * 0.5
        )
        
        self.q_optimizer = torch.optim.Adam(
            self.q_network.parameters(), lr=config.critic_lr
        )
        
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_lr
        )
        
        # 经验回放缓冲区
        self.replay_buffer = VisionReplayBuffer(config)
        
        # 目标熵
        if config.target_entropy is None:
            config.target_entropy = -action_dim
        
        # 可学习的 alpha
        self.log_alpha = torch.log(torch.tensor(config.alpha))
        self.alpha_optimizer = torch.optim.Adam(
            [self.log_alpha], lr=config.actor_lr
        )
    
    def _soft_update_target_network(self, tau: float):
        """软更新目标网络"""
        for target_param, param in zip(
            self.q_network_target.parameters(),
            self.q_network.parameters()
        ):
            target_param.data.copy_(
                tau * param.data + (1 - tau) * target_param.data
            )
    
    def select_action(
        self, 
        image: np.ndarray, 
        deterministic: bool = False
    ) -> np.ndarray:
        """
        选择动作
        
        参数:
            image: [H, W, 3] RGB 图像
            deterministic: 是否确定性选择
        
        返回:
            action: [action_dim]
        """
        # 预处理图像
        image_tensor = self._preprocess_image(image).unsqueeze(0)
        
        with torch.no_grad():
            # 编码
            latent = self.encoder(image_tensor)
            # 选择动作
            action, _ = self.actor.get_action(latent, deterministic)
        
        return action.squeeze(0).numpy()
    
    def _preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """
        图像预处理
        
        1. 调整尺寸到配置大小
        2. 归一化到 [0, 1]
        3. 转换为 PyTorch 格式 (C, H, W)
        """
        from torchvision import transforms
        
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.config.image_height, self.config.image_width)),
            transforms.ToTensor(),
        ])
        
        return transform(image.astype(np.uint8))
    
    def update(self) -> Dict[str, float]:
        """
        执行一次训练更新
        
        【梯度流动详解】
        
        从 Critic 损失到 CNN 编码器的梯度路径：
        
        1. Critic 损失：
           L_critic = (Q1 - Q_target)² + (Q2 - Q_target)²
        
        2. 梯度计算：
           ∂L/∂Q1 = 2(Q1 - Q_target)
           ∂L/∂z = ∂L/∂Q1 · ∂Q1/∂z
           ∂L/∂θ_encoder = ∂L/∂z · ∂z/∂θ_encoder
        
        3. 具体到每一层：
           - FC 层：∂z/∂W_FC = x (输入激活)
           - Conv3: ∂x/∂W3 = 上游梯度 · input_feature_map
           - Conv2: ∂feature2/∂W2 = 上游梯度 · input_feature_map
           - Conv1: ∂feature1/∂W1 = 上游梯度 · input_image
        
        4. 关键点：
           - 梯度大小随层数递减（梯度消失风险）
           - ReLU 导致稀疏梯度
           - BatchNorm 帮助梯度流动
        
        返回:
            训练统计信息
        """
        if len(self.replay_buffer) < self.config.batch_size:
            return None
        
        # 采样 batch
        images, actions, rewards, next_images, dones = self.replay_buffer.sample()
        
        # ==================== 编码当前状态 ====================
        
        latent = self.encoder(images)          # [batch, latent_dim]
        next_latent = self.encoder(next_images)
        
        # ==================== 更新 Critic ====================
        
        with torch.no_grad():
            # 下一时刻的动作和 Q 值
            next_action, next_log_prob = self.actor.get_action(next_latent)
            
            # 双 Q 目标网络
            next_q1, next_q2 = self.q_network_target(next_latent, next_action)
            next_q = torch.min(next_q1, next_q2)
            
            # TD 目标
            q_target = rewards + self.config.gamma * (
                next_q - self.log_alpha.exp() * next_log_prob
            )
        
        # 当前 Q 值
        q1, q2 = self.q_network(latent, actions)
        
        # Critic 损失
        critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)
        
        # 反向传播（梯度流经编码器）
        self.q_optimizer.zero_grad()
        self.encoder_optimizer.zero_grad()
        critic_loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(
            list(self.q_network.parameters()) + list(self.encoder.parameters()),
            self.config.grad_clip
        )
        
        self.q_optimizer.step()
        self.encoder_optimizer.step()
        
        # ==================== 更新 Actor ====================
        
        # 新动作
        new_action, new_log_prob = self.actor.get_action(latent)
        
        # Q 值
        q1, q2 = self.q_network(latent, new_action)
        q = torch.min(q1, q2)
        
        # Actor 损失
        actor_loss = (self.log_alpha.exp() * new_log_prob - q).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(), 
            self.config.grad_clip
        )
        self.actor_optimizer.step()
        
        # ==================== 更新 Alpha ====================
        
        alpha_loss = -(self.log_alpha.exp() * (
            new_log_prob + self.config.target_entropy
        ).detach()).mean()
        
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        
        # ==================== 软更新目标网络 ====================
        
        self._soft_update_target_network(self.config.tau)
        
        return {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss.item(),
            'alpha': self.log_alpha.exp().item(),
            'q1_mean': q1.mean().item(),
            'q2_mean': q2.mean().item(),
        }
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'encoder': self.encoder.state_dict(),
            'q_network': self.q_network.state_dict(),
            'q_network_target': self.q_network_target.state_dict(),
            'actor': self.actor.state_dict(),
            'q_optimizer': self.q_optimizer.state_dict(),
            'encoder_optimizer': self.encoder_optimizer.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path)
        self.encoder.load_state_dict(checkpoint['encoder'])
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.q_network_target.load_state_dict(checkpoint['q_network_target'])
        self.actor.load_state_dict(checkpoint['actor'])
        self.q_optimizer.load_state_dict(checkpoint['q_optimizer'])
        self.encoder_optimizer.load_state_dict(checkpoint['encoder_optimizer'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])


# =============================================================================
# 经验回放缓冲区（视觉输入）
# =============================================================================

class VisionReplayBuffer:
    """
    视觉输入专用的经验回放缓冲区
    
    存储：(图像，动作，奖励，下一图像，终止标志)
    """
    
    def __init__(self, config: VisionSACConfig):
        self.config = config
        self.buffer_size = config.buffer_size
        self.batch_size = config.batch_size
        self.buffer = []
        self.position = 0
    
    def push(
        self, 
        image: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_image: np.ndarray,
        done: bool
    ):
        """添加经验"""
        if len(self.buffer) < self.buffer_size:
            self.buffer.append(None)
        
        self.buffer[self.position] = (image, action, reward, next_image, done)
        self.position = (self.position + 1) % self.buffer_size
    
    def sample(self) -> Tuple[torch.Tensor, ...]:
        """采样 batch"""
        import random
        batch = random.sample(self.buffer, self.batch_size)
        images, actions, rewards, next_images, dones = zip(*batch)
        
        # 图像预处理
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.config.image_height, self.config.image_width)),
            transforms.ToTensor(),
        ])
        
        images_tensor = torch.stack([
            transform(img.astype(np.uint8)) for img in images
        ])
        next_images_tensor = torch.stack([
            transform(img.astype(np.uint8)) for img in next_images
        ])
        
        return (
            images_tensor,
            torch.FloatTensor(np.array(actions)),
            torch.FloatTensor(rewards).unsqueeze(-1),
            next_images_tensor,
            torch.FloatTensor(dones).unsqueeze(-1)
        )
    
    def __len__(self):
        return len(self.buffer)


# 导入 transforms
from torchvision import transforms


# =============================================================================
# 使用示例
# =============================================================================

if __name__ == "__main__":
    # 配置
    config = VisionSACConfig()
    action_dim = 2  # 2 维连续动作
    
    # 创建算法实例
    sac = VisionSAC(config, action_dim)
    
    print("=" * 70)
    print("Vision-Based SAC 算法示例")
    print("=" * 70)
    print(f"图像尺寸：{config.image_height}×{config.image_width}×{config.image_channels}")
    print(f"CNN 通道：{config.conv_channels}")
    print(f"深度可分离卷积：{config.use_depthwise_conv}")
    print(f"潜在维度：{config.latent_dim}")
    print(f"批次大小：{config.batch_size}")
    print("=" * 70)
    
    # 模拟训练
    for episode in range(5):
        # 模拟图像输入
        image = np.random.randn(84, 84, 3).astype(np.float32) * 0.5 + 0.5
        image = np.clip(image, 0, 1)
        
        # 选择动作
        action = sac.select_action(image)
        
        # 模拟环境响应
        next_image = np.random.randn(84, 84, 3).astype(np.float32) * 0.5 + 0.5
        next_image = np.clip(next_image, 0, 1)
        reward = np.random.randn() * 0.1
        done = False
        
        # 存储经验
        sac.replay_buffer.push(image, action, reward, next_image, done)
        
        # 训练
        if len(sac.replay_buffer) >= config.batch_size:
            stats = sac.update()
            if stats:
                print(f"Episode {episode + 1}: "
                      f"Critic Loss = {stats['critic_loss']:.4f}, "
                      f"Actor Loss = {stats['actor_loss']:.4f}")
    
    print("=" * 70)
    print("训练完成！")
    print("=" * 70)
