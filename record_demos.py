"""
AI 模型演示录制脚本 —— 为每个模型录制 .avi 视频文件
用法：python record_demos.py
输出：demo_videos/ 目录下每个模型一个 .avi 文件 + 一个合并对比视频
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import pygame
import numpy as np
import cv2
import os
import sys
import io

# 修复 Windows 控制台编码问题
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 路径设置（从项目根目录运行）
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

from game import SnakeGameAI, Direction, Point
from model import Linear_QNet, Dueling_QNet

# ========== 网络定义 ==========

class Deep_QNet_512(nn.Module):
    """512-512 双隐藏层网络（agent_improved_v2 用）"""
    def __init__(self, input_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, output_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# ========== 模型配置 ==========
MODELS = [
    {
        'name': 'Basic DQN',
        'short_name': 'dqn_basic',
        'file': 'model/model.pth',
        'net_type': 'linear_256',    # Linear_QNet(11, 256, 3)
        'state_dim': 11,
        'color': (0, 100, 255),
    },
    {
        'name': 'Distance Reward DQN',
        'short_name': 'dqn_improved',
        'file': 'model/improved_dqn_600.pth',
        'net_type': 'linear_256',    # Linear_QNet(11, 256, 3)
        'state_dim': 11,
        'color': (0, 200, 100),
    },
    {
        'name': '512-Net DQN v2',
        'short_name': 'dqn_v2',
        'file': 'model/improved_dqn_v2.pth',
        'net_type': 'deep_512',      # Deep_QNet_512(12, 3)
        'state_dim': 12,             # 11维 + 曼哈顿距离
        'color': (255, 165, 0),
    },
    {
        'name': 'Double DQN',
        'short_name': 'double_dqn',
        'file': 'model/double_dqn_policy.pth',
        'net_type': 'linear_256',
        'state_dim': 11,
        'color': (200, 0, 200),
    },
    {
        'name': 'Dueling DQN',
        'short_name': 'dueling_dqn',
        'file': 'model/dueling_dqn_policy.pth',
        'net_type': 'dueling_20',    # Dueling_QNet(20, 256, 3) — 20维状态
        'state_dim': 20,
        'color': (0, 200, 200),
    },
    {
        'name': 'PER DQN',
        'short_name': 'per_dqn',
        'file': 'model/per_dqn.pth',
        'net_type': 'linear_256',
        'state_dim': 11,
        'color': (255, 200, 0),
    },
]

GAMES_PER_MODEL = 5       # 每个模型录制的局数
SPEED = 60                # 游戏速度
OUTPUT_DIR = 'demo_videos'

# v2 模型的曼哈顿距离归一化参数
BLOCK_SIZE = 20
GRID_W, GRID_H = 640, 480
GRID_COLS = GRID_W // BLOCK_SIZE
GRID_ROWS = GRID_H // BLOCK_SIZE
MAX_MANHATTAN = GRID_COLS + GRID_ROWS


# ========== 状态函数 ==========

def get_state_11(game):
    """标准 11 维状态"""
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

        dir_l, dir_r, dir_u, dir_d,

        game.food.x < game.head.x,
        game.food.x > game.head.x,
        game.food.y < game.head.y,
        game.food.y > game.head.y
    ]
    return torch.tensor(state, dtype=torch.float)


def get_state_12(game):
    """12 维状态（11维 + 曼哈顿距离）"""
    state_11 = get_state_11(game).tolist()
    head = game.snake[0]
    head_col = head.x // BLOCK_SIZE
    head_row = head.y // BLOCK_SIZE
    food_col = game.food.x // BLOCK_SIZE
    food_row = game.food.y // BLOCK_SIZE
    manhattan = abs(head_col - food_col) + abs(head_row - food_row)
    norm_distance = manhattan / MAX_MANHATTAN
    state_11.append(norm_distance)
    return torch.tensor(state_11, dtype=torch.float)


def get_state_20(game):
    """20 维状态（11维基础 + 9维扩展视野，Dueling DQN 备份版用）"""
    head = game.snake[0]
    point_l = Point(head.x - 20, head.y)
    point_r = Point(head.x + 20, head.y)
    point_u = Point(head.x, head.y - 20)
    point_d = Point(head.x, head.y + 20)
    point_l2 = Point(head.x - 40, head.y)
    point_r2 = Point(head.x + 40, head.y)
    point_u2 = Point(head.x, head.y - 40)
    point_d2 = Point(head.x, head.y + 40)
    point_ul = Point(head.x - 20, head.y - 20)
    point_ur = Point(head.x + 20, head.y - 20)
    point_dl = Point(head.x - 20, head.y + 20)
    point_dr = Point(head.x + 20, head.y + 20)

    dir_l = game.direction == Direction.LEFT
    dir_r = game.direction == Direction.RIGHT
    dir_u = game.direction == Direction.UP
    dir_d = game.direction == Direction.DOWN

    state = [
        # === 基础 11 维 ===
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

        dir_l, dir_r, dir_u, dir_d,

        game.food.x < game.head.x,
        game.food.x > game.head.x,
        game.food.y < game.head.y,
        game.food.y > game.head.y,

        # === 扩展 9 维 ===
        # 前方 2 格障碍
        (dir_r and game.is_collision(point_r2)) or
        (dir_l and game.is_collision(point_l2)) or
        (dir_u and game.is_collision(point_u2)) or
        (dir_d and game.is_collision(point_d2)),

        # 左前方对角线
        ((dir_u and game.is_collision(point_ul)) or
         (dir_d and game.is_collision(point_ur)) or
         (dir_l and game.is_collision(point_dl)) or
         (dir_r and game.is_collision(point_dr))),

        # 右前方对角线
        ((dir_u and game.is_collision(point_ur)) or
         (dir_d and game.is_collision(point_ul)) or
         (dir_l and game.is_collision(point_dr)) or
         (dir_r and game.is_collision(point_dl))),

        # 蛇身长度 > 15
        1 if len(game.snake) > 15 else 0,

        # 食物距离 > 10 格
        1 if abs(game.food.x - head.x) // 20 + abs(game.food.y - head.y) // 20 > 10 else 0,

        # 左侧 2 格连续障碍
        (dir_r and game.is_collision(point_r) and game.is_collision(point_r2)) or
        (dir_l and game.is_collision(point_l) and game.is_collision(point_l2)) or
        (dir_u and game.is_collision(point_u) and game.is_collision(point_u2)) or
        (dir_d and game.is_collision(point_d) and game.is_collision(point_d2)),

        # 右侧 2 格连续障碍
        (dir_u and game.is_collision(point_r) and game.is_collision(point_r2)) or
        (dir_d and game.is_collision(point_l) and game.is_collision(point_l2)) or
        (dir_r and game.is_collision(point_u) and game.is_collision(point_u2)) or
        (dir_l and game.is_collision(point_d) and game.is_collision(point_d2)),

        # 前方 3 格障碍
        (dir_r and game.is_collision(Point(head.x + 60, head.y))) or
        (dir_l and game.is_collision(Point(head.x - 60, head.y))) or
        (dir_u and game.is_collision(Point(head.x, head.y - 60))) or
        (dir_d and game.is_collision(Point(head.x, head.y + 60))),

        # 蛇尾是否在附近
        1 if abs(game.snake[-1].x - head.x) <= 60 and abs(game.snake[-1].y - head.y) <= 60 else 0,
    ]
    return torch.tensor(state, dtype=torch.float)


# ========== 模型加载 ==========

def load_model(model_cfg):
    """根据配置加载模型"""
    nt = model_cfg['net_type']
    if nt == 'linear_256':
        model = Linear_QNet(11, 256, 3)
    elif nt == 'deep_512':
        model = Deep_QNet_512(12, 3)
    elif nt == 'dueling' or nt == 'dueling_20':
        dim = 20 if nt == 'dueling_20' else 11
        model = Dueling_QNet(dim, 256, 3)
    else:
        raise ValueError(f"Unknown net_type: {nt}")

    model.load_state_dict(torch.load(model_cfg['file'], map_location='cpu', weights_only=True))
    model.eval()
    return model


# ========== 绘制 ==========

def draw_info_overlay(display, model_name, game_num, total_games, score, best_score, color):
    """在画面上绘制模型信息叠加层"""
    font_title = pygame.font.Font('arial.ttf', 22)
    font_small = pygame.font.Font('arial.ttf', 18)

    # 半透明黑色背景条
    overlay = pygame.Surface((280, 80), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 180))
    display.blit(overlay, (360, 0))

    text = font_title.render(model_name, True, color)
    display.blit(text, (365, 5))

    text2 = font_small.render(f"Game {game_num}/{total_games}", True, (180, 180, 180))
    display.blit(text2, (365, 32))

    text3 = font_small.render(f"Score: {score}  Best: {best_score}", True, (255, 255, 255))
    display.blit(text3, (365, 55))


def surface_to_cv2(display):
    """pygame Surface → OpenCV BGR numpy 数组"""
    frame = pygame.surfarray.array3d(display)
    frame = np.transpose(frame, (1, 0, 2))  # (w,h,c) → (h,w,c)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


# ========== 录制单个模型 ==========

def record_model(model_cfg, output_path):
    """录制单个模型的演示视频"""
    print(f"\n{'='*50}")
    print(f"  Recording: {model_cfg['name']}")
    print(f"  Model: {model_cfg['file']}")
    print(f"  Output: {output_path}")
    print(f"{'='*50}")

    import cv2

    model = load_model(model_cfg)

    pygame.init()
    game = SnakeGameAI(headless=False)
    game.display = pygame.display.set_mode((game.w, game.h))
    pygame.display.set_caption(f"Snake AI - {model_cfg['name']}")

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    fps = SPEED
    out = cv2.VideoWriter(output_path, fourcc, fps, (game.w, game.h))

    scores = []
    best_score = 0

    # 选择状态函数
    if model_cfg['state_dim'] == 11:
        get_state = get_state_11
    elif model_cfg['state_dim'] == 12:
        get_state = get_state_12
    elif model_cfg['state_dim'] == 20:
        get_state = get_state_20
    else:
        raise ValueError(f"Unknown state_dim: {model_cfg['state_dim']}")

    for game_num in range(1, GAMES_PER_MODEL + 1):
        game.reset()
        clock = pygame.time.Clock()

        while True:
            state_old = get_state(game)
            with torch.no_grad():
                prediction = model(state_old)
                # Dueling_QNet 会自动加 batch 维度，所以 squeeze
                if prediction.dim() > 1:
                    prediction = prediction.squeeze(0)
                move_idx = prediction.argmax(dim=0).item()
            # 将 int 转为 one-hot numpy 数组（game._move 需要）
            final_move = np.zeros(3, dtype=int)
            final_move[move_idx] = 1

            reward, done, score = game.play_step(final_move, render=True, flip=False)

            draw_info_overlay(game.display, model_cfg['name'],
                            game_num, GAMES_PER_MODEL, score, best_score, model_cfg['color'])

            pygame.display.flip()

            frame_bgr = surface_to_cv2(game.display)
            out.write(frame_bgr)

            clock.tick(SPEED)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    out.release()
                    pygame.quit()
                    return scores

            if done:
                scores.append(score)
                if score > best_score:
                    best_score = score
                print(f"  Game {game_num}: Score {score}, Best {best_score}")
                break

    out.release()
    print(f"  Average: {np.mean(scores):.1f}, Best: {best_score}")
    return scores


# ========== 对比视频 ==========

def create_comparison_video(model_scores, output_path):
    """创建合并对比视频"""
    print(f"\n{'='*50}")
    print(f"  Creating comparison video: {output_path}")
    print(f"{'='*50}")

    import cv2

    W, H = 640, 480
    fps = SPEED
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

    font_cn = 'arial.ttf'
    pygame.font.init()
    font_big = pygame.font.Font(font_cn, 32)
    font_mid = pygame.font.Font(font_cn, 22)
    font_small = pygame.font.Font(font_cn, 18)

    display = pygame.Surface((W, H))

    def write_frame():
        frame_bgr = surface_to_cv2(display)
        out.write(frame_bgr)

    # === 开场标题（4秒） ===
    display.fill((20, 20, 40))
    title = font_big.render("Snake AI - Model Comparison", True, (255, 255, 255))
    display.blit(title, (W // 2 - title.get_width() // 2, 80))

    sub = font_mid.render("Deep Q-Learning Variants Demo", True, (180, 180, 180))
    display.blit(sub, (W // 2 - sub.get_width() // 2, 130))

    y = 190
    for model_cfg, scores in zip(MODELS, model_scores):
        if scores:
            text = font_small.render(
                f"{model_cfg['name']}:  avg={np.mean(scores):.1f}  best={max(scores)}",
                True, model_cfg['color']
            )
            display.blit(text, (60, y))
            y += 30

    for _ in range(fps * 4):
        write_frame()

    # === 逐个模型展示（每个 2 秒标题 + 3 局游戏） ===
    for idx, (model_cfg, scores) in enumerate(zip(MODELS, model_scores)):
        if not scores:
            continue

        model = load_model(model_cfg)

        # 模型介绍画面（2秒）
        display.fill((20, 20, 40))
        name_text = font_big.render(model_cfg['name'], True, model_cfg['color'])
        display.blit(name_text, (W // 2 - name_text.get_width() // 2, 100))

        info = font_mid.render(
            f"Avg: {np.mean(scores):.1f}   Best: {max(scores)}",
            True, (220, 220, 220)
        )
        display.blit(info, (W // 2 - info.get_width() // 2, 160))

        bar = font_small.render(f"[{idx+1}/{sum(1 for s in model_scores if s)}]", True, (150, 150, 150))
        display.blit(bar, (W // 2 - bar.get_width() // 2, 200))

        for _ in range(fps * 2):
            write_frame()

        # 玩 3 局
        game = SnakeGameAI(headless=False)
        game.display = display
        pygame.display.set_caption(f"Comparison - {model_cfg['name']}")

        best_in_run = 0
        get_state = get_state_12 if model_cfg['state_dim'] == 12 else (get_state_20 if model_cfg['state_dim'] == 20 else get_state_11)

        for g in range(3):
            game.reset()

            while True:
                state_old = get_state(game)
                with torch.no_grad():
                    prediction = model(state_old)
                    if prediction.dim() > 1:
                        prediction = prediction.squeeze(0)
                    move_idx = prediction.argmax(dim=0).item()
                final_move = np.zeros(3, dtype=int)
                final_move[move_idx] = 1

                reward, done, score = game.play_step(final_move, render=True, flip=False)

                draw_info_overlay(game.display, model_cfg['name'],
                                g + 1, 3, score, best_in_run, model_cfg['color'])
                pygame.display.flip()

                frame_bgr = surface_to_cv2(game.display)
                out.write(frame_bgr)

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        out.release()
                        return

                if done:
                    if score > best_in_run:
                        best_in_run = score
                    print(f"  Comparison - {model_cfg['name']} Game {g+1}: {score}")
                    break

    # === 结尾（3秒） ===
    display.fill((20, 20, 40))
    end_text = font_big.render("End of Comparison", True, (255, 255, 255))
    display.blit(end_text, (W // 2 - end_text.get_width() // 2, 180))
    for _ in range(fps * 3):
        write_frame()

    out.release()
    print(f"  Comparison video saved: {output_path}")


# ========== 主函数 ==========

def main():
    try:
        import cv2
    except ImportError:
        print("需要安装 OpenCV: pip install opencv-python")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_scores = []

    for model_cfg in MODELS:
        model_file = os.path.join(PROJECT_ROOT, model_cfg['file'])
        if not os.path.exists(model_file):
            print(f"SKIP {model_cfg['name']}: file not found ({model_file})")
            all_scores.append([])
            continue

        output_path = os.path.join(OUTPUT_DIR, f"{model_cfg['short_name']}.avi")
        scores = record_model(model_cfg, output_path)
        all_scores.append(scores)

    # 汇总
    print(f"\n{'='*60}")
    print("  All recordings complete!")
    print(f"{'='*60}")
    print(f"{'Model':<25} {'Avg':>8} {'Best':>8} {'Worst':>8}")
    print("-" * 55)
    for model_cfg, scores in zip(MODELS, all_scores):
        if scores:
            print(f"{model_cfg['name']:<25} {np.mean(scores):>8.1f} {max(scores):>8} {min(scores):>8}")
    print("-" * 55)

    # 对比视频
    comparison_path = os.path.join(OUTPUT_DIR, "comparison_all_models.avi")
    create_comparison_video(all_scores, comparison_path)

    print(f"\nVideos saved to {OUTPUT_DIR}/:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        size_mb = os.path.getsize(os.path.join(OUTPUT_DIR, f)) / (1024 * 1024)
        print(f"  {f} ({size_mb:.1f} MB)")

    pygame.quit()


if __name__ == '__main__':
    main()
