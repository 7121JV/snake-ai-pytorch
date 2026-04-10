# 🐍 Snake AI — Deep Q-Learning 实战项目

基于 **PyTorch + Pygame** 的强化学习贪吃蛇 AI，从零实现 DQN 及其改进变体，对比不同算法的训练效果。

## 📺 演示

| 基础 DQN | 距离奖励 DQN | Double DQN | Dueling DQN | PER DQN |
|:---------:|:-----------:|:----------:|:-----------:|:-------:|
| [▶ 视频](demo_videos/dqn_basic.mp4) | [▶ 视频](demo_videos/dqn_improved.mp4) | [▶ 视频](demo_videos/double_dqn.mp4) | [▶ 视频](demo_videos/dueling_dqn.mp4) | [▶ 视频](demo_videos/per_dqn.mp4) |

> 🎬 [全模型对比视频](demo_videos/comparison_all_models.mp4)

## ✨ 项目亮点

- **5 种 DQN 变体**：基础 DQN → 距离奖励 → Double DQN → Dueling DQN → 优先经验回放
- **从零构建**：游戏引擎、神经网络、训练循环全部手写，无第三方 RL 框架
- **完整实验对比**：每种算法均有训练曲线、模型权重和演示视频
- **中文注释**：所有核心代码均有详细中文注释，适合学习

## 🏗️ 项目结构

```
snake-ai-pytorch/
├── game.py                  # 贪吃蛇游戏引擎（Pygame）
├── model.py                 # 神经网络定义（Linear Q-Network + Dueling Q-Network）
├── agent.py                 # 基础 DQN 训练脚本（原始版）
├── agent_baseline.py        # 基础 DQN（带训练数据记录）
├── agent_improved.py        # 距离奖励 DQN
├── agent_improved_v2.py     # 距离奖励 DQN v2（不同超参数）
├── agent_double_dqn.py      # Double DQN（双网络架构）
├── agent_dueling_dqn.py     # Dueling DQN（状态价值 + 动作优势分离）
├── agent_per.py             # 优先经验回放 DQN
├── record_demos.py          # 批量录制 AI 演示视频
├── requirements.txt
├── LICENSE
│
├── tools/                   # 工具脚本
│   ├── watch_ai_demo.py     # 观看 AI 多局演示（支持暂停/变速）
│   ├── watch_ai_play.py     # 观看 AI 单局游戏
│   ├── watch_ai_debug.py    # 调试模式（显示 Q 值和决策过程）
│   ├── test_all_models.py   # 全模型自动测试对比
│   ├── helper.py            # 训练曲线可视化
│   ├── snake_game_human.py  # 人类可玩版本
│   ├── start_training.bat   # 一键启动训练
│   └── run_baseline.bat     # 运行基线测试
│
├── model/                   # 训练好的模型权重（.gitignore 排除，通过 Releases 下载）
├── demo_videos/             # AI 演示视频（MP4）
└── experiments/             # 实验数据和报告（.gitignore 排除）
```

## 🧠 算法说明

### 基础 DQN
经典 Deep Q-Network，使用经验回放和目标网络，通过 11 维状态向量判断方向危险、自身朝向和食物方位。

### 距离奖励 DQN
在基础 DQN 上优化奖励函数：
- 靠近食物：**+0.1**
- 远离食物：**-0.1**
- 吃到食物：**+10**
- 撞墙/自身：**-10**

解决了基线模型「原地打转、不主动找食物」的问题。

### Double DQN
使用 **双网络架构**（Policy Net + Target Net）解决 Q 值过估计问题：
```
target_Q = r + γ × target_net(s', argmax(policy_net(s')))
```
目标网络每 1000 步同步一次 Policy Net 权重。

### Dueling DQN
将 Q(s,a) 分解为 **状态价值 V(s)** 和 **动作优势 A(s,a)**：
```
Q(s,a) = V(s) + A(s,a) - mean(A)
```
网络结构：共享特征层(256) → V 头(256→1) + A 头(256→3) → 合并。

### 优先经验回放 (PER)
按 TD 误差大小对经验采样加权，让网络更频繁地学习「出乎意料」的经验，加速收敛。

## 📊 模型对比

| 模型 | 平均得分 | 最高分 | 训练局数 | 关键改进 |
|:-----|:--------:|:------:|:--------:|:---------|
| 基础 DQN | 17.9 | 59 | 500 | 基线 |
| 距离奖励 DQN | **21.7** | 64 | 600 | 优化奖励函数 |
| Double DQN | 20.7 | **71** | 500 | 双网络抗过估计 |
| Dueling DQN | 18.3 | 52 | 400 | 价值-优势分离 |

> 测试条件：每个模型 20 局取平均。Dueling DQN 使用 11 维标准状态。

## 🚀 快速开始

### 环境要求
- Python 3.10+
- Windows / macOS / Linux
- （可选）NVIDIA GPU + CUDA

### 安装依赖
```bash
pip install -r requirements.txt
```

### 训练模型

```bash
# 基础 DQN（入门推荐）
python agent_baseline.py

# 距离奖励 DQN（推荐）
python agent_improved.py

# Double DQN
python agent_double_dqn.py

# Dueling DQN（带实时训练曲线，按 H 切换无头模式）
python agent_dueling_dqn.py

# 优先经验回放 DQN
python agent_per.py
```

### 观看 AI 演示

```bash
# 多局演示（支持暂停、变速）
python tools/watch_ai_demo.py

# 调试模式（显示 Q 值决策过程）
python tools/watch_ai_debug.py

# 人类自己玩
python tools/snake_game_human.py
```

### 模型测试对比

```bash
# 自动测试所有模型（每个 20 局）
python tools/test_all_models.py
```

## 🎮 游戏控制

| 按键 | 功能 |
|:-----|:-----|
| 方向键 / WASD | 控制蛇的移动方向（人类模式） |
| Space | 暂停 / 继续 |
| 1-9 | 调整游戏速度 |
| N | 跳到下一局 |
| H | 切换无头模式（Dueling DQN 训练） |
| Q | 退出 |

## 🔧 技术细节

### 状态空间（11 维）
| 维度 | 含义 |
|:----:|:-----|
| 0-2 | 前方/右方/左方是否有危险 |
| 3-6 | 当前移动方向（左/右/上/下） |
| 7-10 | 食物的相对方位（左/右/上/下） |

### 动作空间（3 维 One-Hot）
| 动作 | 含义 |
|:----:|:-----|
| [1,0,0] | 直行 |
| [0,1,0] | 右转 |
| [0,0,1] | 左转 |

### 网络架构
```
输入(11) → Linear(256) → ReLU → Linear(256) → ReLU → Linear(3) → 输出(Q值)
```

### 主要超参数
| 参数 | 值 |
|:-----|:---|
| 学习率 | 0.001 |
| 折扣因子 γ | 0.99 |
| 经验回放容量 | 100,000 |
| 批量大小 | 1,000 |
| 探索率 ε | 1.0 → 0.01（线性衰减） |

## 📚 学习资源

本项目基于 [Patrick Loeber 的教程](https://www.youtube.com/playlist?list=PLqnslRFeH2UrDh7vUmJ60YrmWd64mTTKV) 进行扩展开发，在原始 DQN 基础上增加了以下改进：
- Double DQN / Dueling DQN / PER 三种变体
- 距离奖励优化
- 完整的实验对比框架
- 演示录制和可视化工具

## 📄 License

MIT License - 详见 [LICENSE](LICENSE) 文件。
