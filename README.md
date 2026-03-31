# Advanced Reinforcement Learning Algorithms
# 高级强化学习算法库

本仓库包含四个前沿方向的强化学习算法实现，每个实现都带有详细的中文教科书级注释。

## 📁 目录结构

```
D:\Advanced_RL_Algorithms\
├── direction1_maac/          # 方向一：群体智能与注意力机制
│   └── maac_algorithm.py     # MAAC 算法（多智能体注意力 Actor-Critic）
│
├── direction2_vision_sac/    # 方向二：视觉表征与端到端控制
│   └── vision_sac_algorithm.py  # Vision-Based SAC 算法
│
├── direction3_ppo_memory/    # 方向三：智能体长期记忆系统
│   └── ppo_gru_algorithm.py  # PPO-GRU 算法（部分可观测 RL）
│
├── direction4_iql/           # 方向四：极致轻量化的离线强化学习
│   └── iql_algorithm.py      # IQL 算法（隐式 Q 学习）
│
├── requirements.txt          # 依赖包列表
└── README.md                 # 本文件
```

---

## 🚀 方向一：群体智能与注意力机制 (Swarm Intelligence & Attention)

**文件**: `direction1_maac/maac_algorithm.py`

### 算法概述

MAAC (Multi-Agent Actor-Critic with Attention) 通过引入自注意力机制解决多智能体系统中的维度爆炸问题。

### 核心创新

- **自注意力 Critic**: 智能体动态提取并聚焦关键队友/对手的观测信息
- **多头注意力**: 允许模型关注不同子空间的信息
- **维度不变性**: 计算复杂度不随智能体数量线性增长

### 关键公式

```
注意力权重：α_j = exp(q·k_j/√d) / Σ_k exp(q·k_k/√d)
Q 值计算：Q(s,a) = MLP(MultiHeadAttention(h_1, ..., h_N))
```

### 算力受限环境优化建议

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| Batch Size | 64 | 平衡梯度稳定性和内存 |
| Attention Heads | 2-4 | 减少参数量 |
| Hidden Dim | 64-128 | 降低网络宽度 |

---

## 🚀 方向二：视觉表征与端到端控制 (Vision-Based RL)

**文件**: `direction2_vision_sac/vision_sac_algorithm.py`

### 算法概述

结合 CNN 编码器和 SAC 算法，实现从像素输入到连续动作输出的端到端强化学习。

### 核心创新

- **深度可分离卷积**: 减少 8-9 倍参数量
- **轻量化设计**: 针对 8GB 内存环境优化
- **端到端训练**: 梯度从 SAC 双 Q 网络反向传播穿过 CNN 编码器

### 网络架构

```
输入：84×84×3 RGB 图像
  ↓
Conv(3→16, stride=2) + BN + ReLU
  ↓
DepthwiseSeparableConv(16→32) + ReLU
  ↓
DepthwiseSeparableConv(32→64) + ReLU
  ↓
Flatten → FC(4096→128) → Latent Vector
  ↓
SAC Actor/Critic
```

### 梯度流动路径

```
L_critic → ∂L/∂Q → ∂L/∂latent → ∂L/∂CNN_Layer3 → ... → ∂L/∂CNN_Layer1
```

---

## 🚀 方向三：智能体长期记忆系统 (Agent Memory Systems)

**文件**: `direction3_ppo_memory/ppo_gru_algorithm.py`

### 算法概述

带 GRU/LSTM 的 PPO 算法，用于解决部分可观测马尔可夫决策过程 (POMDP)。

### 核心创新

- **GRU 记忆模块**: 维护隐藏状态编码历史信息
- **BPTT 截断**: 每 32 步截断梯度流，防止梯度消失
- **外部记忆接口**: 展示如何与外部记忆系统集成

### Hidden State 传递逻辑

```
Episode 内：h_t = GRU(o_t, h_{t-1})
Episode 间：h_0 = 0 (重置) 或 h_0 = h_T (保持)
BPTT 截断：h_k = h_k.detach()
```

### 与外部记忆系统交互

```python
class PPOWithExternalMemory(PPOGRU):
    def select_action_with_memory(self, obs, context):
        memories = self.memory_system.retrieve(context)
        augmented_obs = concat(obs, encode(memories))
        return self.select_action(augmented_obs)
```

---

## 🚀 方向四：极致轻量化的离线强化学习 (Efficient Offline RL)

**文件**: `direction4_iql/iql_algorithm.py`

### 算法概述

IQL (Implicit Q-Learning) 通过期望回归和优势加权回归实现高效的离线强化学习。

### 核心创新

- **期望回归 (Expectile Regression)**: 学习 Value 函数，无需 max 操作
- **优势加权回归 (AWR)**: 从数据集中提取最优策略
- **无 OOD 采样**: 完全避免分布外动作问题

### 为什么 IQL 不需要 OOD 采样？

| 方法 | CQL | IQL |
|------|-----|-----|
| Value 估计 | 显式压低 OOD 动作 Q 值 | 期望回归隐式估计 |
| 策略提取 | 需要在线优化 max_a Q(s,a) | 优势加权回归 |
| 计算开销 | 高（需采样 OOD 动作） | 低（纯回归） |
| 推断延迟 | ~5ms | ~0.1ms |

### 核心算法

```python
# 1. Value 更新（期望回归）
L_V = E[|τ - 1{Q<V}| · (Q-V)²]

# 2. Q 更新（使用 V 作为目标）
L_Q = E[(Q(s,a) - (r + γ·V(s')))²]

# 3. 策略更新（优势加权回归）
A(s,a) = Q(s,a) - V(s)
L_π = -E[exp(β·A(s,a)) · log π(a|s)]
```

---

## 📦 安装依赖

```bash
pip install -r requirements.txt
```

### 最低配置要求

- 内存：8GB
- GPU：可选（CPU 可运行）
- Python: 3.8+
- PyTorch: 1.9+

---

## 💻 使用示例

### MAAC 算法

```python
from direction1_maac.maac_algorithm import MAAC, MAACConfig

config = MAACConfig()
config.num_agents = 4
config.obs_dim = 10
config.action_dim = 2

maac = MAAC(config)
action = maac.select_action(obs)
```

### Vision-Based SAC

```python
from direction2_vision_sac.vision_sac_algorithm import VisionSAC, VisionSACConfig

config = VisionSACConfig()
sac = VisionSAC(config, action_dim=2)
action = sac.select_action(image)  # image: 84×84×3
```

### PPO-GRU

```python
from direction3_ppo_memory.ppo_gru_algorithm import PPOGRU, PPOGRUConfig

config = PPOGRUConfig(obs_dim=10, action_dim=2)
ppo_gru = PPOGRU(config)
ppo_gru.reset_hidden()  # Episode 开始
action, log_prob, value = ppo_gru.select_action(obs)
```

### IQL

```python
from direction4_iql.iql_algorithm import IQL, IQLConfig, OfflineDataset

config = IQLConfig()
config.obs_dim = 10
config.action_dim = 2

iql = IQL(config)
batch = dataset.sample(config.batch_size)
stats = iql.update(batch)
action = iql.select_action(obs)
```

---

## 📚 注释说明

所有代码文件都包含详细的中文注释，涵盖：

1. **数学推导**: 公式的完整推导过程
2. **设计原理**: 为什么选择这种架构
3. **参数说明**: 每个超参数的作用和推荐值
4. **梯度流动**: 反向传播的详细路径
5. **性能分析**: 内存占用和计算复杂度分析

---

## 🔧 故障排除

### CUDA Out of Memory

- 减小 `batch_size`
- 降低 `hidden_dim`
- 减少注意力头数（MAAC）
- 使用更小的图像尺寸（Vision SAC）

### 训练不稳定

- 降低学习率
- 增加梯度裁剪阈值
- 调整熵正则化系数
- 检查数据归一化

---

## 📝 许可证

MIT License

---

## 📧 联系

如有问题，请查看代码中的详细注释或提交 Issue。
