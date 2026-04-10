"""
优先经验回放 (Prioritized Experience Replay, PER) DQN

基于 agent_improved.py（距离奖励 v1），唯一改动：用 PER 替换标准经验回放。

PER 核心思想：
  - 不是均匀随机采样，而是让"教训深刻"的经验（TD误差大）被更频繁地采样
  - 类比：标准回放 = 随机翻题，PER = 专挑错题本里的题

改动清单（不修改任何原有文件）：
  - 新增 SumTree 数据结构（O(log N) 采样/更新）
  - 新增 PrioritizedMemory（替代 deque）
  - 新增 PER_QTrainer（训练后返回 TD 误差用于更新优先级）
  - 新增重要性采样权重（补偿非均匀采样偏差）

保留不变：
  - 256 网络、11 维状态、gamma=0.9、距离奖励、可视化、快捷键

训练局数：600
模型保存：model/per_dqn.pth
数据保存：experiments/per/
"""
import torch
import torch.nn.functional as F
import random
import numpy as np
from collections import deque
import json
import os
import time
from datetime import datetime
import pygame
from game import SnakeGameAI, Direction, Point
from model import Linear_QNet, QTrainer

MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001
TOTAL_GAMES = 600

# === PER 超参数 ===
ALPHA = 0.6       # 优先级指数：0=均匀采样，1=完全按优先级
BETA_START = 0.4  # 重要性采样初始值（渐增到 1.0）
BETA_FRAMES = 300 # beta 从 BETA_START 线性增到 1.0 的训练局数
EPSILON = 1e-4    # TD误差下界，避免优先级为 0
MAX_PRIORITY = 10.0  # 优先级上限，防止数值溢出


# ========================
# SumTree（求和树）
# ========================
class SumTree:
    """求和树：叶子节点存优先级，父节点 = 子节点之和

    用于 O(log N) 的优先级采样和更新。
    """

    def __init__(self, capacity):
        self.capacity = capacity
        # 树的节点数：capacity 个叶子 + (capacity-1) 个内部节点
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        # 叶子节点起始位置
        self.data_pointer = 0
        # 实际存储的经验数
        self.n_entries = 0

    def _propagate(self, idx, change):
        """向上更新父节点"""
        parent = (idx - 1) // 2
        self.tree[parent] += change
        # 数值保护：裁剪防止溢出
        if not np.isfinite(self.tree[parent]):
            self.tree[parent] = MAX_PRIORITY
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        """从根节点向下，根据采样值找到对应的叶子节点"""
        left = 2 * idx + 1
        right = left + 1

        if left >= len(self.tree):
            return idx

        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    @property
    def total_priority(self):
        """所有优先级之和"""
        return self.tree[0]

    def add(self, priority, data):
        """添加新经验"""
        tree_idx = self.data_pointer + self.capacity - 1

        self.data_pointer += 1
        if self.data_pointer >= self.capacity:
            self.data_pointer = 0  # 环形覆盖

        # 如果是新位置，更新计数
        if self.n_entries < self.capacity:
            self.n_entries += 1

        self.update(tree_idx, priority)

    def update(self, tree_idx, priority):
        """更新某条经验的优先级（有上限保护）"""
        priority = min(priority, MAX_PRIORITY)
        change = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        self._propagate(tree_idx, change)

    def get(self, s):
        """根据随机值 s 采样一条经验，返回 (tree_idx, priority, data_idx)"""
        tree_idx = self._retrieve(0, s)
        data_idx = tree_idx - self.capacity + 1
        return tree_idx, self.tree[tree_idx], data_idx


# ========================
# PrioritizedMemory
# ========================
class PrioritizedMemory:
    """优先经验回放缓冲区

    用 SumTree 实现按优先级采样，新经验初始优先级设为最大值
    （确保新经验至少被采样一次）。
    """

    def __init__(self, capacity):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        # 缓存经验数据（和树的叶子一一对应）
        self.data = np.zeros(capacity, dtype=object)
        self.data_pointer = 0

    def push(self, priority, experience):
        """存储经验，experience = (state, action, reward, next_state, done)"""
        self.tree.add(priority, experience)

        self.data[self.data_pointer] = experience
        self.data_pointer += 1
        if self.data_pointer >= self.capacity:
            self.data_pointer = 0

    def sample(self, batch_size, beta=0.4):
        """按优先级采样 batch_size 条经验

        返回：
            tree_indices: 树中位置（用于更新优先级）
            batch: 经验列表
            weights: 重要性采样权重（用于加权 loss）
        """
        batch = []
        tree_indices = []
        priorities = []

        total_pri = self.tree.total_priority
        # 数值保护：如果总优先级异常，回退到均匀采样
        if not np.isfinite(total_pri) or total_pri <= 0:
            # 从已有数据中均匀采样
            valid_indices = np.arange(self.tree.n_entries)
            chosen = np.random.choice(valid_indices, size=min(batch_size, len(valid_indices)), replace=False)
            for data_idx in chosen:
                tree_idx = data_idx + self.capacity - 1
                if self.data[data_idx] is not None and self.data[data_idx] != 0:
                    batch.append(self.data[data_idx])
                    tree_indices.append(tree_idx)
                    priorities.append(EPSILON)
            # 返回均匀权重
            N = self.tree.n_entries
            weights = np.ones(len(batch), dtype=np.float32)
            return tree_indices, batch, weights

        segment = total_pri / batch_size

        # 为了稳定性，限制最小 segment
        self.beta = beta

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = np.random.uniform(a, b)

            tree_idx, priority, data_idx = self.tree.get(s)

            # 处理新经验（data 可能还没写入）
            if data_idx < len(self.data) and self.data[data_idx] is not None and self.data[data_idx] != 0:
                batch.append(self.data[data_idx])
                tree_indices.append(tree_idx)
                priorities.append(priority)

        # 计算重要性采样权重
        priorities = np.array(priorities, dtype=np.float64)
        # 概率 = 优先级 / 总优先级
        probs = priorities / self.tree.total_priority
        # N = 实际存储的经验数
        N = self.tree.n_entries
        # 权重 = (1/N * 1/P)^beta
        weights = (N * probs) ** (-beta)
        # 归一化（除以最大权重，使更新步长不变大）
        weights = weights / weights.max()
        weights = np.array(weights, dtype=np.float32)

        return tree_indices, batch, weights

    def update_priorities(self, tree_indices, priorities):
        """训练后，用新的 TD 误差更新优先级"""
        for tree_idx, priority in zip(tree_indices, priorities):
            self.tree.update(tree_idx, priority)

    def __len__(self):
        return self.tree.n_entries


# ========================
# PER QTrainer
# ========================
class PER_QTrainer(QTrainer):
    """继承 QTrainer，训练后返回 TD 误差

    PER 需要 TD 误差来更新经验优先级。
    """

    def train_step_with_td(self, states, actions, rewards, next_states, dones, weights=None):
        """带 TD 误差返回的训练步骤

        参数：
            weights: 重要性采样权重 (batch_size,)，PER 时传入

        返回：
            td_errors: 每条经验的 TD 误差绝对值
        """
        state = torch.tensor(states, dtype=torch.float)
        next_state = torch.tensor(next_states, dtype=torch.float)
        action = torch.tensor(actions, dtype=torch.long)
        reward = torch.tensor(rewards, dtype=torch.float)

        if len(state.shape) == 1:
            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            dones = (dones,)

        # 预测 Q 值
        pred = self.model(state)
        target = pred.clone()

        td_errors = np.zeros(len(dones))

        for idx in range(len(dones)):
            Q_new = reward[idx]
            if not dones[idx]:
                Q_new = reward[idx] + self.gamma * torch.max(self.model(next_state[idx]))

            # 记录 TD 误差
            action_idx = torch.argmax(action[idx]).item()
            td_errors[idx] = abs(Q_new.item() - pred[idx][action_idx].item())

            target[idx][action_idx] = Q_new

        # 加权 MSE loss
        self.optimizer.zero_grad()
        loss = self.criterion(target, pred)

        if weights is not None:
            # 将权重转为 tensor 并应用到 loss
            weight_tensor = torch.tensor(weights, dtype=torch.float)
            # 逐样本加权：先算逐样本误差再乘权重
            per_sample_loss = F.mse_loss(target, pred, reduction='none')  # (batch, 3)
            # 取实际被更新动作的 loss
            action_indices = torch.argmax(action, dim=1)  # (batch,)
            gathered_loss = per_sample_loss.gather(1, action_indices.unsqueeze(1)).squeeze(1)  # (batch,)
            weighted_loss = (gathered_loss * weight_tensor).mean()
            weighted_loss.backward()
        else:
            loss.backward()

        self.optimizer.step()

        # 返回 TD 误差 + epsilon（防止为 0）
        return np.array(td_errors) + EPSILON


# ========================
# Agent（PER 版本）
# ========================
class Agent:
    def __init__(self):
        self.n_games = 0
        self.epsilon = 0
        self.gamma = 0.9
        # 用 PER 替换标准 deque
        self.memory = PrioritizedMemory(MAX_MEMORY)
        self.model = Linear_QNet(11, 256, 3)
        self.trainer = PER_QTrainer(self.model, lr=LR, gamma=self.gamma)

        self.training_data = {
            'games': [],
            'scores': [],
            'records': [],
            'epsilon_history': []
        }

    def get_state(self, game):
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
            dir_l, dir_r, dir_u, dir_d,

            # Food location
            game.food.x < game.head.x,
            game.food.x > game.head.x,
            game.food.y < game.head.y,
            game.food.y > game.head.y
        ]
        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done):
        """存入经验，新经验给最大优先级"""
        # 新经验优先级 = max(当前所有优先级)，保证至少被采样一次
        max_priority = self.memory.tree.total_priority
        if max_priority == 0:
            max_priority = 1.0
        self.memory.push(max_priority, (state, action, reward, next_state, done))

    def train_long_memory(self):
        """用 PER 采样训练，并更新优先级"""
        if len(self.memory) < BATCH_SIZE:
            return

        # 计算 beta（线性从 BETA_START 增长到 1.0）
        beta = min(1.0, BETA_START + (1.0 - BETA_START) * self.n_games / BETA_FRAMES)

        # 按优先级采样
        tree_indices, batch, weights = self.memory.sample(BATCH_SIZE, beta=beta)

        states, actions, rewards, next_states, dones = zip(*batch)

        # 训练并获取 TD 误差
        td_errors = self.trainer.train_step_with_td(
            states, actions, rewards, next_states, dones, weights=weights
        )

        # 用 TD 误差更新优先级
        priorities = td_errors ** ALPHA
        self.memory.update_priorities(tree_indices, priorities)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        self.epsilon = 80 - self.n_games
        final_move = [0, 0, 0]
        if random.randint(0, 200) < self.epsilon:
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1
        return final_move

    def save_data(self):
        """保存训练数据和统计"""
        data = {
            'training_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_games': self.n_games,
            'scores': self.training_data['scores'],
            'records': self.training_data['records'],
            'epsilon_history': self.training_data['epsilon_history']
        }

        stats = {
            'total_games': self.n_games,
            'total_score': sum(self.training_data['scores']),
            'average_score': sum(self.training_data['scores']) / self.n_games,
            'highest_score': max(self.training_data['scores']),
            'last_10_avg': sum(self.training_data['scores'][-10:]) / min(10, len(self.training_data['scores'])),
            'last_50_avg': sum(self.training_data['scores'][-50:]) / min(50, len(self.training_data['scores']))
        }

        os.makedirs('experiments/per', exist_ok=True)

        with open('experiments/per/training_data.json', 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)

        with open('experiments/per/statistics.json', 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2)

        print(f"\n数据已保存到 experiments/per/")
        print(f"总局数: {stats['total_games']}  平均分: {stats['average_score']:.2f}  "
              f"最高: {stats['highest_score']}  近10局: {stats['last_10_avg']:.2f}")


def calculate_distance_reward(game):
    """距离奖励：靠近食物 +0.1，远离 -0.1"""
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


class TrainingVisualizer:
    """训练可视化窗口：左侧游戏画面 + 右侧训练曲线"""

    WINDOW_W = 1020
    WINDOW_H = 520
    GAME_W = 640
    GAME_H = 480
    CHART_W = WINDOW_W - GAME_W
    INFO_H = 48

    SPEED_LEVELS = {1: 1, 2: 3, 3: 8, 4: 30, 5: 100}

    # 颜色
    BG_COLOR = (30, 30, 40)
    CHART_BG = (20, 20, 30)
    GRID_COLOR = (50, 50, 65)
    SCORE_COLOR = (0, 230, 118)
    MEAN_COLOR = (255, 193, 7)
    RECORD_COLOR = (255, 82, 82)
    TEXT_COLOR = (220, 220, 220)
    ACCENT_COLOR = (100, 180, 255)
    HEADLESS_COLOR = (255, 165, 0)

    def __init__(self):
        self.screen = pygame.display.set_mode((self.WINDOW_W, self.WINDOW_H))
        pygame.display.set_caption('DQN PER (优先经验回放) - 训练可视化')
        self.clock = pygame.time.Clock()
        self.font_lg = pygame.font.SysFont('microsoftyahei', 22, bold=True)
        self.font_md = pygame.font.SysFont('microsoftyahei', 18)
        self.font_sm = pygame.font.SysFont('microsoftyahei', 14)
        self.font_title = pygame.font.SysFont('microsoftyahei', 28, bold=True)

        self.speed_level = 1
        self.paused = False
        self.headless = False
        self.scores = []
        self.mean_scores = []
        self.record = 0

        self.mode_flash = ''
        self.mode_flash_timer = 0

        self.chart_bg_surface = pygame.Surface((self.CHART_W, self.WINDOW_H))
        self.chart_bg_surface.fill(self.CHART_BG)
        pygame.draw.line(self.chart_bg_surface, (60, 60, 80), (0, 0), (0, self.WINDOW_H), 2)

    def get_steps_per_frame(self):
        return self.SPEED_LEVELS[self.speed_level]

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q or event.key == pygame.K_ESCAPE:
                    return False
                elif event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                    self._flash('已暂停' if self.paused else '继续训练')
                elif event.key == pygame.K_h:
                    self.headless = not self.headless
                    self._flash('无头模式 ON' if self.headless else '正常模式')
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5):
                    self.speed_level = event.key - pygame.K_0
                    self._flash(f'速度: {self.speed_level}/5  (每帧{self.SPEED_LEVELS[self.speed_level]}步)')
        return True

    def _flash(self, text):
        self.mode_flash = text
        self.mode_flash_timer = time.time()

    def _draw_flash_overlay(self):
        if not self.mode_flash:
            return
        elapsed = time.time() - self.mode_flash_timer
        if elapsed > 2.0:
            self.mode_flash = ''
            return
        alpha = 255 if elapsed < 1.5 else int(255 * (2.0 - elapsed) / 0.5)
        overlay = pygame.Surface((self.GAME_W, 60), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, min(alpha, 180)))
        self.screen.blit(overlay, (0, self.GAME_H // 2 - 30))
        flash_surf = self.font_title.render(self.mode_flash, True, self.HEADLESS_COLOR)
        flash_surf.set_alpha(alpha)
        fx = (self.GAME_W - flash_surf.get_width()) // 2
        fy = self.GAME_H // 2 - flash_surf.get_height() // 2
        self.screen.blit(flash_surf, (fx, fy))

    def draw_game_panel(self, game_display):
        if game_display is not None:
            self.screen.blit(game_display, (0, 0))

    def draw_headless_placeholder(self, game_num, score):
        pygame.draw.rect(self.screen, (15, 15, 25), (0, 0, self.GAME_W, self.GAME_H))
        font_big = pygame.font.SysFont('microsoftyahei', 40, bold=True)
        font_mid = pygame.font.SysFont('microsoftyahei', 20)

        title = font_big.render('无头模式', True, self.HEADLESS_COLOR)
        self.screen.blit(title, (self.GAME_W // 2 - title.get_width() // 2, self.GAME_H // 2 - 80))

        hint = font_mid.render('按 [H] 切换回正常模式观看游戏画面', True, (120, 120, 140))
        self.screen.blit(hint, (self.GAME_W // 2 - hint.get_width() // 2, self.GAME_H // 2 - 10))

        speed_hint = font_mid.render(f'当前: 第 {game_num} 局  分数: {score}', True, (100, 100, 120))
        self.screen.blit(speed_hint, (self.GAME_W // 2 - speed_hint.get_width() // 2, self.GAME_H // 2 + 30))

    def draw_chart_panel(self, game_num, score, steps_per_sec):
        chart_x = self.GAME_W
        chart_w = self.CHART_W

        self.screen.blit(self.chart_bg_surface, (chart_x, 0))

        # === 底部信息栏 ===
        info_y = self.WINDOW_H - self.INFO_H
        pygame.draw.rect(self.screen, (25, 25, 35), (chart_x, info_y, chart_w, self.INFO_H))
        pygame.draw.line(self.screen, (60, 60, 80), (chart_x, info_y), (chart_x + chart_w, info_y), 1)

        if self.headless:
            mode_text = '>> 无头模式 <<'
            mode_color = self.HEADLESS_COLOR
        else:
            mode_text = '正常模式'
            mode_color = (150, 150, 170)

        steps_text = self.font_sm.render(
            f'{mode_text}  |  速度:{self.speed_level}/5 ({self.SPEED_LEVELS[self.speed_level]}步/帧)  |  {steps_per_sec:.0f}步/秒',
            True, mode_color
        )
        self.screen.blit(steps_text, (chart_x + 10, info_y + 8))

        key_hint = self.font_sm.render('[H]切换模式  [1-5]速度  [空格]暂停  [Q]退出', True, (80, 80, 100))
        self.screen.blit(key_hint, (chart_x + 10, info_y + 28))

        # === 标题 ===
        title = self.font_lg.render('训练进度', True, self.ACCENT_COLOR)
        self.screen.blit(title, (chart_x + 15, 8))

        algo_text = self.font_sm.render('DQN + PER (优先经验回放)', True, (180, 130, 255))
        self.screen.blit(algo_text, (chart_x + chart_w - algo_text.get_width() - 15, 12))

        # === 统计数据 ===
        stats_y = 38
        avg_score = np.mean(self.scores) if self.scores else 0
        last_10_avg = np.mean(self.scores[-10:]) if len(self.scores) >= 10 else avg_score

        info_lines = [
            (f'局数: {game_num}/{TOTAL_GAMES}', self.TEXT_COLOR),
            (f'本局: {score}  |  最高: {self.record}', self.SCORE_COLOR),
            (f'平均: {avg_score:.1f}  |  近10局: {last_10_avg:.1f}', self.MEAN_COLOR),
            (f'探索率: {max(0, 80 - game_num)}/200 ({max(0, (80 - game_num) / 200 * 100):.0f}%)',
             self.ACCENT_COLOR),
        ]
        for i, (text, color) in enumerate(info_lines):
            surf = self.font_sm.render(text, True, color)
            self.screen.blit(surf, (chart_x + 15, stats_y + i * 22))

        # === 训练曲线图 ===
        margin_top = 140
        margin_bottom = 25
        margin_left = 45
        margin_right = 15
        plot_x = chart_x + margin_left
        plot_y = margin_top
        plot_w = chart_w - margin_left - margin_right
        plot_h = self.WINDOW_H - margin_top - margin_bottom - self.INFO_H

        pygame.draw.rect(self.screen, (15, 15, 25), (plot_x, plot_y, plot_w, plot_h))

        if len(self.scores) < 2:
            hint = self.font_md.render('收集中...', True, (100, 100, 120))
            self.screen.blit(hint, (chart_x + chart_w // 2 - 40, plot_y + plot_h // 2))
            return

        max_val = max(max(self.scores), 10)
        max_mean = max(self.mean_scores) if self.mean_scores else 10
        y_max = max(max_val, max_mean) * 1.15
        y_max = max(y_max, 10)

        # 网格线 + Y 轴标签
        num_grid_y = 5
        for i in range(num_grid_y + 1):
            y = plot_y + plot_h - (i / num_grid_y) * plot_h
            val = (i / num_grid_y) * y_max
            pygame.draw.line(self.screen, self.GRID_COLOR, (plot_x, int(y)), (plot_x + plot_w, int(y)), 1)
            label = self.font_sm.render(f'{val:.0f}', True, (100, 100, 120))
            self.screen.blit(label, (chart_x + 5, int(y) - 8))

        # X 轴标签
        num_grid_x = 4
        for i in range(num_grid_x + 1):
            x = plot_x + (i / num_grid_x) * plot_w
            val = int((i / num_grid_x) * len(self.scores))
            pygame.draw.line(self.screen, self.GRID_COLOR, (int(x), plot_y), (int(x), plot_y + plot_h), 1)
            label = self.font_sm.render(str(val), True, (100, 100, 120))
            self.screen.blit(label, (int(x) - 10, plot_y + plot_h + 4))

        # 最高分基准线（红色虚线）
        if self.record > 0:
            record_y = plot_y + plot_h - (self.record / y_max) * plot_h
            record_y = max(plot_y, min(plot_y + plot_h, record_y))
            for x in range(plot_x, plot_x + plot_w, 8):
                pygame.draw.line(self.screen, self.RECORD_COLOR, (x, int(record_y)), (x + 4, int(record_y)), 1)

        def data_to_points(data):
            points = []
            for i, val in enumerate(data):
                x = plot_x + (i / max(len(data) - 1, 1)) * plot_w
                y = plot_y + plot_h - (val / y_max) * plot_h
                y = max(plot_y, min(plot_y + plot_h, y))
                points.append((int(x), int(y)))
            return points

        # 平均线（黄色）
        mean_pts = data_to_points(self.mean_scores)
        if len(mean_pts) >= 2:
            pygame.draw.lines(self.screen, self.MEAN_COLOR, False, mean_pts, 2)

        # 分数线（绿色）
        score_pts = data_to_points(self.scores)
        if len(score_pts) >= 2:
            pygame.draw.lines(self.screen, self.SCORE_COLOR, False, score_pts, 1)

        # 图例
        legend_x = chart_x + chart_w - 130
        legend_y = 75
        pygame.draw.line(self.screen, self.SCORE_COLOR, (legend_x, legend_y + 6), (legend_x + 20, legend_y + 6), 2)
        self.screen.blit(self.font_sm.render('分数', True, self.SCORE_COLOR), (legend_x + 25, legend_y))
        pygame.draw.line(self.screen, self.MEAN_COLOR, (legend_x, legend_y + 24), (legend_x + 20, legend_y + 24), 2)
        self.screen.blit(self.font_sm.render('平均', True, self.MEAN_COLOR), (legend_x + 25, legend_y + 18))

        # 暂停提示
        if self.paused:
            pause_surf = self.font_title.render('|| 已暂停', True, (255, 100, 100))
            px = chart_x + chart_w // 2 - pause_surf.get_width() // 2
            py = plot_y + plot_h // 2 - pause_surf.get_height() // 2
            bg_rect = pygame.Rect(px - 20, py - 10, pause_surf.get_width() + 40, pause_surf.get_height() + 20)
            pygame.draw.rect(self.screen, (40, 20, 20), bg_rect)
            pygame.draw.rect(self.screen, (255, 100, 100), bg_rect, 2)
            self.screen.blit(pause_surf, (px, py))

    def draw_all(self, game_display, game_num, score, steps_per_sec):
        if self.headless:
            self.draw_headless_placeholder(game_num, score)
        else:
            self.draw_game_panel(game_display)
        self.draw_chart_panel(game_num, score, steps_per_sec)
        self._draw_flash_overlay()
        pygame.display.flip()


def train():
    """可视化训练循环"""
    agent = Agent()
    game = SnakeGameAI()
    vis = TrainingVisualizer()

    os.makedirs('model', exist_ok=True)

    plot_scores = []
    plot_mean_scores = []
    total_score = 0

    steps_per_sec = 0.0
    step_count = 0
    fps_timer = time.time()

    print("训练开始！按 [H] 切无头模式加速，按 [1-5] 调速度")

    running = True
    while running and agent.n_games < TOTAL_GAMES:
        running = vis.handle_events()
        if not running:
            break

        if vis.paused:
            vis.clock.tick(30)
            vis.draw_all(game.display, agent.n_games, game.score, steps_per_sec)
            continue

        # === 每帧跑 N 步 ===
        steps_this_frame = vis.get_steps_per_frame()
        for _ in range(steps_this_frame):
            state_old = agent.get_state(game)
            final_move = agent.get_action(state_old)

            if vis.headless:
                reward, done, score = game.play_step(final_move, render=False)
            else:
                reward, done, score = game.play_step(final_move, render=True, flip=False)

            # 距离奖励
            if not done:
                distance_reward = calculate_distance_reward(game)
                reward += distance_reward

            state_new = agent.get_state(game)
            agent.train_short_memory(state_old, final_move, reward, state_new, done)
            agent.remember(state_old, final_move, reward, state_new, done)

            step_count += 1

            if done:
                game.reset()
                agent.n_games += 1
                agent.train_long_memory()

                if score > vis.record:
                    vis.record = score
                    agent.model.save('per_dqn.pth')

                plot_scores.append(score)
                total_score += score
                mean_score = total_score / agent.n_games
                plot_mean_scores.append(mean_score)

                vis.scores = plot_scores
                vis.mean_scores = plot_mean_scores

                agent.training_data['games'].append(agent.n_games)
                agent.training_data['scores'].append(score)
                agent.training_data['records'].append(vis.record)
                agent.training_data['epsilon_history'].append(80 - agent.n_games)

                if agent.n_games % 50 == 0:
                    agent.save_data()

                print(f'Game {agent.n_games}/{TOTAL_GAMES}  Score: {score}  Record: {vis.record}  Avg: {mean_score:.1f}  Speed: {steps_per_sec:.0f}步/秒')

                if agent.n_games >= TOTAL_GAMES:
                    agent.save_data()
                    break

        # === 性能统计 ===
        now = time.time()
        elapsed = now - fps_timer
        if elapsed >= 1.0:
            steps_per_sec = step_count / elapsed
            step_count = 0
            fps_timer = now

        # === 绘制（每帧只画一次） ===
        vis.draw_all(game.display, agent.n_games, game.score, steps_per_sec)
        vis.clock.tick(60)

    # 最终保存
    agent.save_data()
    print(f"\n{'='*50}")
    print("DQN PER (优先经验回放) 训练完成！")
    print(f"最高分: {vis.record}")
    print(f"平均分: {total_score / max(agent.n_games, 1):.2f}")
    print(f"模型: model/per_dqn.pth")
    print(f"数据: experiments/per/")
    print(f"{'='*50}")

    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or event.type == pygame.KEYDOWN:
                waiting = False
        vis.clock.tick(30)


if __name__ == '__main__':
    print("=" * 60)
    print("  DQN + 优先经验回放 (PER)  |  可视化训练")
    print("=" * 60)
    print(f"  训练局数: {TOTAL_GAMES}")
    print(f"  网络: 11维 -> 256 -> 3（与 v1 相同）")
    print(f"  改进: 靠近食物 +0.1, 远离 -0.1")
    print(f"  PER: alpha={ALPHA}, beta={BETA_START}->{1.0}({BETA_FRAMES}局)")
    print("  快捷键: [H]无头  [空格]暂停  [Q]退出  [1-5]调速")
    print("=" * 60 + "\n")
    train()
