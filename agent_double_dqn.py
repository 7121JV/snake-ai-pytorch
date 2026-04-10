"""
Double DQN: 用两个网络解决 Q 值过高估计问题

核心改进：
1. 主网络 (policy_net): 选择动作 + 被训练更新
2. 目标网络 (target_net): 只用于评估 Q 值，定期同步
3. 目标 Q 值 = reward + gamma * target_net(next_state, main_net选出的动作)

对比标准 DQN：
  标准 DQN: target_Q = r + gamma * max(main_net(next_state))       ← 同一网络选+评
  Double DQN: target_Q = r + gamma * target_net(next_state, argmax(main_net(next_state)))  ← 选评分离
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
import numpy as np
from collections import deque
import json
import os
from datetime import datetime
from game import SnakeGameAI, Direction, Point
from model import Linear_QNet
from helper import plot

MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001


class DoubleDQNAgent:
    """Double DQN 智能体"""

    def __init__(self):
        self.n_games = 0
        self.epsilon = 0
        self.gamma = 0.99
        self.memory = deque(maxlen=MAX_MEMORY)
        self.total_steps = 0  # 记录总步数，用于控制目标网络同步频率

        # === 核心改动 1: 两个网络 ===
        # 主网络 (policy network): 选择动作 + 被训练
        self.policy_net = Linear_QNet(11, 256, 3)
        # 目标网络 (target network): 只做评估，不参与训练
        self.target_net = Linear_QNet(11, 256, 3)
        # 初始化：目标网络 = 主网络的完全拷贝
        self.target_net.load_state_dict(self.policy_net.state_dict())

        # 主网络的优化器（只训练主网络）
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.criterion = nn.MSELoss()

        # 目标网络同步频率（每训练 TARGET_UPDATE 步同步一次）
        self.target_update_freq = 1000

        # 记录训练数据
        self.training_data = {
            'games': [],
            'scores': [],
            'records': [],
            'epsilon_history': [],
            'target_sync_history': []
        }

    def get_state(self, game):
        """获取当前状态（11维特征向量）"""
        head = game.snake[0]
        point_l = Point(head.x - 20, head.y)
        point_r = Point(head.x + 20, head.y)
        point_u = Point(head.x, head.y - 20)
        point_d = Point(head.x, head.y + 20)

        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        state = [
            # Danger straight
            (dir_r and game.is_collision(point_r)) or
            (dir_l and game.is_collision(point_l)) or
            (dir_u and game.is_collision(point_u)) or
            (dir_d and game.is_collision(point_d)),

            # Danger right
            (dir_u and game.is_collision(point_r)) or
            (dir_d and game.is_collision(point_l)) or
            (dir_l and game.is_collision(point_u)) or
            (dir_r and game.is_collision(point_d)),

            # Danger left
            (dir_d and game.is_collision(point_r)) or
            (dir_u and game.is_collision(point_l)) or
            (dir_r and game.is_collision(point_u)) or
            (dir_l and game.is_collision(point_d)),

            # Move direction
            dir_l,
            dir_r,
            dir_u,
            dir_d,

            # Food location
            game.food.x < game.head.x,  # food left
            game.food.x > game.head.x,  # food right
            game.food.y < game.head.y,  # food up
            game.food.y > game.head.y   # food down
        ]

        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done):
        """存储经验到回放池"""
        self.memory.append((state, action, reward, next_state, done))

    def _sync_target_network(self):
        """将主网络的权重复制到目标网络"""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def train_step(self, states, actions, rewards, next_states, dones):
        """
        Double DQN 的核心训练步骤

        对比标准 DQN:
        标准: Q_target = r + gamma * max(policy_net(next_state))
        Double: Q_target = r + gamma * target_net(next_state, argmax(policy_net(next_state)))
        """
        state = torch.tensor(np.array(states, dtype=np.float32))
        next_state = torch.tensor(np.array(next_states, dtype=np.float32))
        action = torch.tensor(np.array(actions, dtype=np.int64) if not isinstance(actions[0], int) else actions, dtype=torch.long)
        reward = torch.tensor(np.array(rewards, dtype=np.float32))

        if len(state.shape) == 1:
            # 单条经验，扩展为 batch 维度
            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            dones = (dones,)
        else:
            dones = tuple(dones)

        # === 核心改动 2: Double DQN 目标计算 ===
        # 步骤 1: 用主网络选择下一状态的最优动作
        with torch.no_grad():
            next_q_policy = self.policy_net(next_state)       # 主网络预测 Q 值
            best_actions = torch.argmax(next_q_policy, dim=1) # 主网络选择动作

            # 步骤 2: 用目标网络评估这些动作的 Q 值
            next_q_target = self.target_net(next_state)       # 目标网络预测 Q 值
            # gather: 根据主网络选出的动作，从目标网络的输出中提取对应 Q 值
            next_q_values = next_q_target.gather(1, best_actions.unsqueeze(1)).squeeze(1)

        # 步骤 3: 计算目标 Q 值
        target = reward.clone().float()
        for idx in range(len(dones)):
            if not dones[idx]:
                target[idx] = reward[idx] + self.gamma * next_q_values[idx]

        # 步骤 4: 计算当前网络对实际采取动作的预测值
        pred = self.policy_net(state)
        # 只关心我们实际采取的那个动作的 Q 值
        action_indices = torch.tensor([torch.argmax(a).item() for a in action]) if action.dim() > 1 else torch.tensor([torch.argmax(action).item()])
        pred_values = pred.gather(1, action_indices.unsqueeze(1)).squeeze(1)

        # 步骤 5: 计算损失并更新主网络
        self.optimizer.zero_grad()
        loss = self.criterion(pred_values, target)
        loss.backward()
        self.optimizer.step()

        # === 核心改动 3: 定期同步目标网络 ===
        self.total_steps += 1
        if self.total_steps % self.target_update_freq == 0:
            self._sync_target_network()

        return loss.item()

    def train_long_memory(self):
        """批量训练（从经验回放池随机采样）"""
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        return self.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        """单步训练（即时学习）"""
        return self.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        """Epsilon-Greedy 策略选择动作"""
        self.epsilon = max(0, 80 - self.n_games)
        final_move = [0, 0, 0]
        if random.randint(0, 200) < self.epsilon:
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            # 使用主网络选择动作
            prediction = self.policy_net(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1

        return final_move

    def save_data(self):
        """保存训练数据到 JSON"""
        data = {
            'training_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_games': self.n_games,
            'total_steps': self.total_steps,
            'target_sync_count': self.total_steps // self.target_update_freq,
            'target_update_freq': self.target_update_freq,
            'scores': self.training_data['scores'],
            'records': self.training_data['records'],
            'epsilon_history': self.training_data['epsilon_history'],
            'target_sync_history': self.training_data['target_sync_history']
        }

        stats = {
            'algorithm': 'Double DQN',
            'training_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_games': self.n_games,
            'total_score': sum(self.training_data['scores']),
            'average_score': sum(self.training_data['scores']) / self.n_games,
            'highest_score': max(self.training_data['scores']),
            'last_10_avg': sum(self.training_data['scores'][-10:]) / 10,
            'last_50_avg': sum(self.training_data['scores'][-50:]) / 50 if self.n_games >= 50 else 0,
            'target_sync_count': self.total_steps // self.target_update_freq
        }

        os.makedirs('experiments/double_dqn', exist_ok=True)

        with open('experiments/double_dqn/training_data.json', 'w') as f:
            json.dump(data, f, indent=2)

        with open('experiments/double_dqn/statistics.json', 'w') as f:
            json.dump(stats, f, indent=2)

        print(f"\n{'='*50}")
        print(f"Training Data Saved to: experiments/double_dqn/")
        print(f"{'='*50}")
        print(f"Algorithm: Double DQN")
        print(f"Total Games: {stats['total_games']}")
        print(f"Total Steps: {self.total_steps}")
        print(f"Target Network Syncs: {stats['target_sync_count']}")
        print(f"Average Score: {stats['average_score']:.2f}")
        print(f"Highest Score: {stats['highest_score']}")
        print(f"Last 10 Avg: {stats['last_10_avg']:.2f}")
        print(f"Last 50 Avg: {stats['last_50_avg']:.2f}")


def calculate_distance_reward(game):
    """
    距离奖励：鼓励 AI 主动找食物
    靠近食物 +0.1，远离食物 -0.1
    """
    head = game.head
    food = game.food

    if not hasattr(game, 'last_distance'):
        game.last_distance = abs(head.x - food.x) + abs(head.y - food.y)
        return 0

    current_distance = abs(head.x - food.x) + abs(head.y - food.y)

    if current_distance < game.last_distance:
        reward = 0.1
    elif current_distance > game.last_distance:
        reward = -0.1
    else:
        reward = 0

    game.last_distance = current_distance
    return reward


def train():
    """训练循环"""
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    agent = DoubleDQNAgent()
    game = SnakeGameAI()

    os.makedirs('model', exist_ok=True)

    while agent.n_games < 500:
        # 获取当前状态
        state_old = agent.get_state(game)

        # 选择动作
        final_move = agent.get_action(state_old)

        # 执行动作
        reward, done, score = game.play_step(final_move)

        # 添加距离奖励（复用改进版的有效机制）
        if not done:
            distance_reward = calculate_distance_reward(game)
            reward += distance_reward

        # 获取新状态
        state_new = agent.get_state(game)

        # 训练短期记忆
        agent.train_short_memory(state_old, final_move, reward, state_new, done)

        # 存储经验
        agent.remember(state_old, final_move, reward, state_new, done)

        if done:
            # 训练长期记忆
            game.reset()
            agent.n_games += 1
            loss = agent.train_long_memory()

            if score > record:
                record = score
                # 保存主网络（save 方法自动加 ./model/ 前缀）
                agent.policy_net.save('double_dqn_policy.pth')

            print(f'\nGame {agent.n_games}')
            print(f'Score: {score}')
            print(f'Record: {record}')

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            plot(plot_scores, plot_mean_scores)

            # 记录数据
            agent.training_data['games'].append(agent.n_games)
            agent.training_data['scores'].append(score)
            agent.training_data['records'].append(record)
            agent.training_data['epsilon_history'].append(max(0, 80 - agent.n_games))
            agent.training_data['target_sync_history'].append(agent.total_steps // agent.target_update_freq)

            # 每 50 局保存一次
            if agent.n_games % 50 == 0:
                agent.save_data()

    # 最终保存
    agent.save_data()
    print("\n" + "="*50)
    print("Double DQN Training Complete!")
    print("="*50)


if __name__ == '__main__':
    print("="*50)
    print("Double DQN Training (500 games)")
    print("="*50)
    print("Algorithm: Double Deep Q-Network")
    print("Key Changes:")
    print("  1. Policy network + Target network")
    print("  2. Target network synced every 1000 steps")
    print("  3. Action selection: policy_net (exploitation)")
    print("  4. Action evaluation: target_net (objective)")
    print("  5. + Distance reward (from improved version)")
    print("="*50)
    print("\nCompare with:")
    print("  Standard DQN:    same network selects AND evaluates")
    print("  Double DQN:      separate networks for selection vs evaluation")
    print("="*50 + "\n")

    train()
