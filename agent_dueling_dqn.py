"""
Double Dueling DQN: Double DQN + Dueling 网络结构（可视化训练版）

改进 1 (Double DQN): 两个网络解决 Q 值过高估计
改进 2 (Dueling DQN): Q(s,a) = V(s) + A(s,a)，分离状态价值和动作优势
改进 3 (可视化): 左边看 AI 玩游戏，右边看训练曲线（常亮不闪烁）
改进 4 (GPU): 自动检测 CUDA，模型和数据自动放到显卡
改进 5 (无头模式): 按 [H] 切换，跳过游戏画面渲染，大幅加速

操作说明：
  [1-5]     速度档位（1=最慢，5=最快，所有模式生效）
  [H]       切换无头模式（极速训练）
  [空格]    暂停/继续
  [Q]       退出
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
import sys
import time
from datetime import datetime
import pygame
from game import SnakeGameAI, Direction, Point, BLOCK_SIZE, WHITE, RED, BLUE1, BLUE2, BLACK
from model import Dueling_QNet

# === 硬件配置 ===
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001
TOTAL_GAMES = 400


class DuelingDQNAgent:
    """Double Dueling DQN 智能体（支持 GPU）"""

    def __init__(self):
        self.n_games = 0
        self.epsilon = 0
        self.gamma = 0.99
        self.memory = deque(maxlen=MAX_MEMORY)
        self.total_steps = 0

        # Dueling 网络 → 放到 GPU（11维标准状态）
        self.policy_net = Dueling_QNet(11, 256, 3).to(DEVICE)
        self.target_net = Dueling_QNet(11, 256, 3).to(DEVICE)
        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.criterion = nn.MSELoss()

        self.target_update_freq = 1000

        self.training_data = {
            'games': [],
            'scores': [],
            'records': [],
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
            # 前方、左方、右方是否有障碍
            (dir_r and game.is_collision(point_r)) or
            (dir_l and game.is_collision(point_l)) or
            (dir_u and game.is_collision(point_u)) or
            (dir_d and game.is_collision(point_d)),

            (dir_u and game.is_collision(point_r)) or
            (dir_d and game.is_collision(point_l)) or
            (dir_l and game.is_collision(point_u)) or
            (dir_r and game.is_collision(point_d)),

            (dir_d and game.is_collision(point_r)) or
            (dir_u and game.is_collision(point_l)) or
            (dir_r and game.is_collision(point_u)) or
            (dir_l and game.is_collision(point_d)),

            # 当前朝向
            dir_l, dir_r, dir_u, dir_d,

            # 食物相对方向
            game.food.x < game.head.x,
            game.food.x > game.head.x,
            game.food.y < game.head.y,
            game.food.y > game.head.y,
        ]
        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def _sync_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def train_step(self, states, actions, rewards, next_states, dones):
        state = torch.tensor(np.array(states, dtype=np.float32)).to(DEVICE)
        next_state = torch.tensor(np.array(next_states, dtype=np.float32)).to(DEVICE)
        action = torch.tensor(np.array(actions, dtype=np.int64) if not isinstance(actions[0], int) else actions, dtype=torch.long).to(DEVICE)
        reward = torch.tensor(np.array(rewards, dtype=np.float32)).to(DEVICE)

        if len(state.shape) == 1:
            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            dones = (dones,)
        else:
            dones = tuple(dones)

        # Double DQN: 主网络选动作，目标网络评价值
        with torch.no_grad():
            next_q_policy = self.policy_net(next_state)
            best_actions = torch.argmax(next_q_policy, dim=1)
            next_q_target = self.target_net(next_state)
            next_q_values = next_q_target.gather(1, best_actions.unsqueeze(1)).squeeze(1)

        target = reward.clone().float()
        for idx in range(len(dones)):
            if not dones[idx]:
                target[idx] = reward[idx] + self.gamma * next_q_values[idx]

        pred = self.policy_net(state)
        action_indices = torch.tensor([torch.argmax(a).item() for a in action.cpu()]).to(DEVICE) if action.dim() > 1 else torch.tensor([torch.argmax(action).item()]).to(DEVICE)
        pred_values = pred.gather(1, action_indices.unsqueeze(1)).squeeze(1)

        self.optimizer.zero_grad()
        loss = self.criterion(pred_values, target)
        loss.backward()
        self.optimizer.step()

        self.total_steps += 1
        if self.total_steps % self.target_update_freq == 0:
            self._sync_target_network()

        return loss.item()

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_sample = self.memory
        states, actions, rewards, next_states, dones = zip(*mini_sample)
        return self.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        return self.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        self.epsilon = max(0, 80 - self.n_games)
        final_move = [0, 0, 0]
        if random.randint(0, 200) < self.epsilon:
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            state0 = torch.tensor(state, dtype=torch.float).to(DEVICE)
            prediction = self.policy_net(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1
        return final_move

    def save_data(self):
        stats = {
            'algorithm': 'Double Dueling DQN',
            'device': str(DEVICE),
            'training_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_games': self.n_games,
            'average_score': sum(self.training_data['scores']) / self.n_games,
            'highest_score': max(self.training_data['scores']),
            'last_10_avg': sum(self.training_data['scores'][-10:]) / 10,
            'last_50_avg': sum(self.training_data['scores'][-50:]) / 50 if self.n_games >= 50 else 0,
        }
        os.makedirs('experiments/dueling_dqn', exist_ok=True)
        with open('experiments/dueling_dqn/statistics.json', 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)


def calculate_distance_reward(game):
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
    """训练可视化窗口：左边游戏画面 + 右边训练曲线（常亮不闪烁）"""

    GAME_W, GAME_H = 640, 480
    CHART_W = 380
    INFO_H = 65
    WINDOW_W = GAME_W + CHART_W
    WINDOW_H = max(GAME_H, 520)

    # 速度档位：每帧跑几步游戏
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
    HEADLESS_COLOR = (255, 165, 0)  # 橙色 - 无头模式指示

    def __init__(self):
        self.screen = pygame.display.set_mode((self.WINDOW_W, self.WINDOW_H))
        pygame.display.set_caption('Double Dueling DQN - 训练可视化')
        self.clock = pygame.time.Clock()
        self.font_lg = pygame.font.SysFont('microsoftyahei', 22, bold=True)
        self.font_md = pygame.font.SysFont('microsoftyahei', 18)
        self.font_sm = pygame.font.SysFont('microsoftyahei', 14)
        self.font_title = pygame.font.SysFont('microsoftyahei', 28, bold=True)

        self.speed_level = 3
        self.paused = False
        self.headless = False
        self.scores = []
        self.mean_scores = []
        self.record = 0

        # 模式切换提示（显示 2 秒后消失）
        self.mode_flash = ''
        self.mode_flash_timer = 0

        # 预渲染右侧面板背景（避免每帧重绘闪烁）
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
        """显示操作反馈提示"""
        self.mode_flash = text
        self.mode_flash_timer = time.time()

    def _draw_flash_overlay(self, chart_x):
        """绘制操作反馈（居中显示 2 秒）"""
        if not self.mode_flash:
            return
        elapsed = time.time() - self.mode_flash_timer
        if elapsed > 2.0:
            self.mode_flash = ''
            return

        # 计算透明度（最后 0.5 秒淡出）
        alpha = 255 if elapsed < 1.5 else int(255 * (2.0 - elapsed) / 0.5)

        # 在左侧游戏区域中央绘制
        overlay = pygame.Surface((self.GAME_W, 60), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, min(alpha, 180)))
        self.screen.blit(overlay, (0, self.GAME_H // 2 - 30))

        flash_surf = self.font_title.render(self.mode_flash, True, self.HEADLESS_COLOR)
        flash_surf.set_alpha(alpha)
        fx = (self.GAME_W - flash_surf.get_width()) // 2
        fy = self.GAME_H // 2 - flash_surf.get_height() // 2
        self.screen.blit(flash_surf, (fx, fy))

    def draw_game_panel(self, game_display):
        """把游戏画面贴到左侧面板"""
        if game_display is not None:
            self.screen.blit(game_display, (0, 0))

    def draw_headless_placeholder(self, game_num, score):
        """无头模式下左侧显示占位信息"""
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
        """绘制右侧面板（训练曲线+信息）- 常亮不闪烁"""
        chart_x = self.GAME_W
        chart_w = self.CHART_W

        # 用预渲染背景覆盖，避免闪烁
        self.screen.blit(self.chart_bg_surface, (chart_x, 0))

        # === 底部信息栏 ===
        info_y = self.WINDOW_H - self.INFO_H
        pygame.draw.rect(self.screen, (25, 25, 35), (chart_x, info_y, chart_w, self.INFO_H))
        pygame.draw.line(self.screen, (60, 60, 80), (chart_x, info_y), (chart_x + chart_w, info_y), 1)

        # 模式+速度（用醒目颜色）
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

        device_short = 'GPU' if DEVICE.type == 'cuda' else 'CPU'
        device_text = self.font_sm.render(device_short, True, (100, 180, 255) if DEVICE.type == 'cuda' else (100, 100, 120))
        self.screen.blit(device_text, (chart_x + chart_w - device_text.get_width() - 15, 12))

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

        # 图表背景
        pygame.draw.rect(self.screen, (15, 15, 25), (plot_x, plot_y, plot_w, plot_h))

        if len(self.scores) < 2:
            hint = self.font_md.render('收集中...', True, (100, 100, 120))
            self.screen.blit(hint, (chart_x + chart_w // 2 - 40, plot_y + plot_h // 2))
            return

        max_val = max(max(self.scores), 10)
        max_mean = max(self.mean_scores) if self.mean_scores else 10
        y_max = max(max_val, max_mean) * 1.15
        y_max = max(y_max, 10)

        # 网格线和 Y 轴标签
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

        # 曲线数据转坐标点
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
        """一次性绘制所有内容"""
        # 左侧
        if self.headless:
            self.draw_headless_placeholder(game_num, score)
        else:
            self.draw_game_panel(game_display)
        # 右侧（常亮）
        self.draw_chart_panel(game_num, score, steps_per_sec)
        # 操作反馈
        self._draw_flash_overlay(self.GAME_W)
        pygame.display.flip()


def train():
    """可视化训练循环"""
    agent = DuelingDQNAgent()
    game = SnakeGameAI()
    vis = TrainingVisualizer()

    os.makedirs('model', exist_ok=True)

    plot_scores = []
    plot_mean_scores = []
    total_score = 0

    # 性能统计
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

            # 游戏画面由可视化窗口统一渲染（render=True 画到 surface，flip=False 不自己刷屏）
            if vis.headless:
                reward, done, score = game.play_step(final_move, render=False)
            else:
                reward, done, score = game.play_step(final_move, render=True, flip=False)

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

                plot_scores.append(score)
                total_score += score
                mean_score = total_score / agent.n_games
                plot_mean_scores.append(mean_score)

                vis.scores = plot_scores
                vis.mean_scores = plot_mean_scores

                agent.training_data['scores'].append(score)
                agent.training_data['records'].append(vis.record)

                if agent.n_games % 50 == 0:
                    # 每50局保存一次当前模型（保存收敛后的稳定模型）
                    agent.policy_net.save('dueling_dqn_policy.pth')
                    agent.save_data()

                print(f'Game {agent.n_games}/{TOTAL_GAMES}  Score: {score}  Record: {vis.record}  Avg: {mean_score:.1f}  Speed: {steps_per_sec:.0f}步/秒')

                if agent.n_games >= TOTAL_GAMES:
                    # 训练结束，保存最终收敛模型
                    agent.policy_net.save('dueling_dqn_policy.pth')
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

        # 限速
        if vis.headless:
            vis.clock.tick(60)
        else:
            vis.clock.tick(60)

    # 最终保存
    agent.save_data()
    print(f"\n{'='*50}")
    print("Double Dueling DQN 训练完成！")
    print(f"设备: {DEVICE}")
    print(f"最高分: {vis.record}")
    print(f"平均分: {total_score / agent.n_games:.2f}")
    print(f"{'='*50}")

    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or event.type == pygame.KEYDOWN:
                waiting = False
        vis.clock.tick(30)


if __name__ == '__main__':
    print("=" * 55)
    print("  Double Dueling DQN - 可视化训练")
    print("=" * 55)
    print(f"  设备: {DEVICE}")
    if DEVICE.type == 'cuda':
        print(f"  显卡: {torch.cuda.get_device_name(0)}")
    print(f"  算法: Double Dueling Deep Q-Network")
    print(f"  网络: Q(s,a) = V(s) + A(s,a) - mean(A)")
    print(f"  训练: {TOTAL_GAMES} 局  |  gamma=0.99")
    print("=" * 55)
    print("  [1-5] 速度  [H] 无头模式  [空格] 暂停  [Q] 退出")
    print("=" * 55 + "\n")

    train()
