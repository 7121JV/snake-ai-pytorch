import torch
import pygame
import numpy as np
from game import SnakeGameAI, Direction, Point
from model import Linear_QNet, Dueling_QNet

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def get_state_11(game):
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
        (dir_r and game.is_collision(point_r)) or (dir_l and game.is_collision(point_l)) or
        (dir_u and game.is_collision(point_u)) or (dir_d and game.is_collision(point_d)),
        (dir_u and game.is_collision(point_r)) or (dir_d and game.is_collision(point_l)) or
        (dir_l and game.is_collision(point_u)) or (dir_r and game.is_collision(point_d)),
        (dir_d and game.is_collision(point_r)) or (dir_u and game.is_collision(point_l)) or
        (dir_r and game.is_collision(point_u)) or (dir_l and game.is_collision(point_d)),
        dir_l, dir_r, dir_u, dir_d,
        game.food.x < game.head.x, game.food.x > game.head.x,
        game.food.y < game.head.y, game.food.y > game.head.y
    ]
    return np.array(state, dtype=int)


def get_state_20(game):
    """20维扩展状态（内联实现，避免导入 agent_dueling_dqn）"""
    head = game.snake[0]
    point_l = Point(head.x - 20, head.y)
    point_r = Point(head.x + 20, head.y)
    point_u = Point(head.x, head.y - 20)
    point_d = Point(head.x + 20, head.y)

    dir_l = game.direction == Direction.LEFT
    dir_r = game.direction == Direction.RIGHT
    dir_u = game.direction == Direction.UP
    dir_d = game.direction == Direction.DOWN

    state = [
        # 11维标准状态
        (dir_r and game.is_collision(point_r)) or (dir_l and game.is_collision(point_l)) or
        (dir_u and game.is_collision(point_u)) or (dir_d and game.is_collision(point_d)),
        (dir_u and game.is_collision(point_r)) or (dir_d and game.is_collision(point_l)) or
        (dir_l and game.is_collision(point_u)) or (dir_r and game.is_collision(point_d)),
        (dir_d and game.is_collision(point_r)) or (dir_u and game.is_collision(point_l)) or
        (dir_r and game.is_collision(point_u)) or (dir_l and game.is_collision(point_d)),
        dir_l, dir_r, dir_u, dir_d,
        game.food.x < game.head.x, game.food.x > game.head.x,
        game.food.y < game.head.y, game.food.y > game.head.y,
        # 20维扩展特征
        game.score,
        len(game.snake) / 100,
        game.head.x / game.w,
        game.head.y / game.h,
        game.food.x / game.w,
        game.food.y / game.h,
        1 if len(game.snake) > 10 else 0,
        1 if len(game.snake) > 20 else 0,
        (game.food.x - game.head.x) / game.w,
        (game.food.y - game.head.y) / game.h,
    ]
    return np.array(state, dtype=int)


def test_model(model, get_state_fn, n=20):
    scores = []
    for _ in range(n):
        game = SnakeGameAI()
        game.reset()
        while True:
            state_old = get_state_fn(game)
            state0 = torch.tensor(state_old, dtype=torch.float).to(DEVICE)
            with torch.no_grad():
                prediction = model(state0)
                move = torch.argmax(prediction).item()
                final_move = [0, 0, 0]
                final_move[move] = 1
            reward, done, score = game.play_step(final_move, render=False)
            if done:
                scores.append(score)
                break
    return scores


print('=' * 55)
print('  All Model Test (20 games each)')
print('=' * 55)

# 1
print('\n[1/3] loading baseline DQN...')
m1 = Linear_QNet(11, 256, 3).to(DEVICE)
m1.load_state_dict(torch.load('./model/model.pth', map_location=DEVICE, weights_only=True))
m1.eval()
s1 = test_model(m1, get_state_11)
print(f'  baseline DQN:      avg {np.mean(s1):.1f}  max {max(s1)}  min {min(s1)}  {s1}')

# 2
print('[2/3] loading Double DQN...')
m2 = Linear_QNet(11, 256, 3).to(DEVICE)
m2.load_state_dict(torch.load('./model/double_dqn_policy.pth', map_location=DEVICE, weights_only=True))
m2.eval()
s2 = test_model(m2, get_state_11)
print(f'  Double DQN:        avg {np.mean(s2):.1f}  max {max(s2)}  min {min(s2)}  {s2}')

# 3
print('[3/3] loading Dueling DQN (20-dim)...')
m3 = Dueling_QNet(20, 256, 3).to(DEVICE)
m3.load_state_dict(torch.load('./model/dueling_dqn_policy.pth', map_location=DEVICE, weights_only=True))
m3.eval()
s3 = test_model(m3, get_state_20)
print(f'  Dueling DQN (20d): avg {np.mean(s3):.1f}  max {max(s3)}  min {min(s3)}  {s3}')

print()
print('=' * 55)
print('  FINAL RANKING')
print('=' * 55)
results = [
    ('baseline DQN', s1),
    ('Double DQN', s2),
    ('Dueling DQN (20d)', s3),
]
results.sort(key=lambda x: np.mean(x[1]), reverse=True)
for i, (name, sc) in enumerate(results):
    print(f'  #{i+1} {name:20s}  avg {np.mean(sc):5.1f}  max {max(sc):3d}  min {min(sc):3d}')

pygame.quit()
