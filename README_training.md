# Snake AI - 训练指南

基于 PyTorch + Pygame 的贪吃蛇 AI，使用 Deep Q-Learning 及其变体训练智能体。

---

## 📁 项目结构

```
snake-ai-pytorch-main/
├── 核心引擎
│   ├── game.py              # 贪吃蛇游戏环境
│   └── model.py             # 神经网络定义 (Linear_QNet, Dueling_QNet)
│
├── 训练脚本（根目录）
│   ├── agent.py             # 原始 DQN 训练
│   ├── agent_baseline.py    # 基线 DQN（含数据记录）
│   ├── agent_improved.py    # 距离奖励 DQN v1（256 网络）⭐ 当前最优
│   ├── agent_improved_v2.py # 距离奖励 DQN v2（512 网络）
│   ├── agent_double_dqn.py  # Double DQN（双网络）
│   ├── agent_dueling_dqn.py # Dueling DQN（分离 V/A）
│   └── agent_per.py         # 优先经验回放 (PER)
│
├── tools/                    # 观战、测试、辅助工具
│   ├── watch_ai_demo.py     # 观看 AI 连续玩多局（推荐）
│   ├── watch_ai_debug.py    # 调试模式（显示 Q 值）
│   ├── watch_ai_play.py     # 简单观战（单局）
│   ├── test_all_models.py   # 多模型对比测试
│   ├── snake_game_human.py  # 人类可玩版本
│   ├── helper.py            # Jupyter 实时绘图
│   ├── start_training.bat   # 快速启动训练
│   └── run_baseline.bat     # 运行基线训练
│
├── experiments/              # 训练数据和报告
│   ├── baseline/            # 基线 DQN 数据
│   ├── improved_600/        # v1 距离奖励 (600 局) ⭐
│   ├── improved_v2/         # v2 512 网络 (600 局)
│   ├── improved_v2_gamma0995/ # v2 gamma=0.995 崩塌实验
│   ├── double_dqn/          # Double DQN 数据 + 分析报告
│   ├── dueling_dqn/         # Dueling DQN 数据
│   ├── per/                 # PER 数据
│   ├── comparison/          # 模型对比报告
│   └── scripts/             # 已运行的一次性分析脚本
│
├── model/                    # 训练好的模型权重 (.pth)
│
├── README.md                # 项目简介（原版）
├── README_training.md       # 本文件（训练指南）
└── requirements.txt         # Python 依赖
```

---

## 🏆 模型对比结果

| 模型 | 文件 | 训练局数 | 平均分 | 最高分 | 后期平均 |
|------|------|---------|--------|--------|---------|
| **距离奖励 DQN v1** | `agent_improved.py` | 600 | **28.92** | **86** | 34.20 |
| PER 优先经验回放 | `agent_per.py` | 600 | 28.03 | 74 | 33.60 |
| 改进 DQN v2 (512) | `agent_improved_v2.py` | 600 | 22.24 | 74 | 34.20 |
| Double DQN | `agent_double_dqn.py` | 500 | 20.70 | 71 | 34.70 |
| 基线 DQN | `agent_baseline.py` | 200 | 17.89 | 59 | 28.44 |
| Dueling DQN | `agent_dueling_dqn.py` | 400 | 22.1 | 46 | — |

**结论**：在贪吃蛇环境中，简单的**距离奖励 + 标准 DQN** 效果最好，更复杂的算法（Double/Dueling/PER）没有带来实质性提升。

---

## 🧪 实验结论

### gamma 折扣因子实验
| gamma | 网络 | 平均分 | 结论 |
|-------|------|--------|------|
| **0.9** | 256 | **28.92** | ✅ 最优 |
| 0.9 | 512 | 22.24 | ✅ 正常 |
| 0.99 | 512 | 0.20 | ❌ 训练崩塌 |
| 0.995 | 512 | 0.07 | ❌ 训练崩塌 |
| 0.995 | 256 | 0.03 | ❌ 训练崩塌 |

**结论**：单网络 DQN 中 gamma>0.9 会导致训练崩塌，与网络大小无关。

### 状态维度实验（Dueling DQN）
- 11 维标准状态 vs 20 维扩展状态：11 维更优
- 简单环境中更多特征引入噪声而非帮助

---

## 🚀 快速开始

```bash
# 激活虚拟环境
.\venv\Scripts\Activate.ps1

# 训练最优模型（距离奖励 v1）
python agent_improved.py

# 观看 AI 表现
python tools\watch_ai_demo.py

# 对比所有模型
python tools\test_all_models.py
```

---

## 📝 常用命令

| 命令 | 说明 |
|------|------|
| `python agent_improved.py` | 训练距离奖励 DQN（推荐） |
| `python agent_per.py` | 训练优先经验回放 DQN |
| `python agent_double_dqn.py` | 训练 Double DQN |
| `python agent_dueling_dqn.py` | 训练 Dueling DQN |
| `python tools\watch_ai_demo.py` | 观看 AI 多局表现 |
| `python tools\watch_ai_debug.py` | 调试模式（显示 Q 值） |
| `python tools\snake_game_human.py` | 人类可玩版本 |
| `python tools\test_all_models.py` | 多模型对比测试 |
| `tools\start_training.bat` | 快速启动训练（双击） |
