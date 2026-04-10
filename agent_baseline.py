import torch
import random
import numpy as np
from collections import deque
import json
import os
from datetime import datetime
from game import SnakeGameAI, Direction, Point
from model import Linear_QNet, QTrainer
from helper import plot

# 修复 OpenMP 库冲突问题
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001

class Agent:

    def __init__(self):
        self.n_games = 0
        self.epsilon = 0 # randomness
        self.gamma = 0.9 # discount rate
        self.memory = deque(maxlen=MAX_MEMORY) # popleft()
        self.model = Linear_QNet(11, 256, 3)
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)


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
            dir_l,
            dir_r,
            dir_u,
            dir_d,
            
            # Food location 
            game.food.x < game.head.x,  # food left
            game.food.x > game.head.x,  # food right
            game.food.y < game.head.y,  # food up
            game.food.y > game.head.y  # food down
            ]

        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done)) # popleft if MAX_MEMORY is reached

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE) # list of tuples
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)
        #for state, action, reward, nexrt_state, done in mini_sample:
        #    self.trainer.train_step(state, action, reward, next_state, done)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        # random moves: tradeoff exploration / exploitation
        self.epsilon = 80 - self.n_games
        final_move = [0,0,0]
        if random.randint(0, 200) < self.epsilon:
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1

        return final_move


def train_with_logging(max_games=200, log_dir='experiments/baseline'):
    """运行训练并记录数据"""
    
    # 创建日志目录
    os.makedirs(log_dir, exist_ok=True)
    
    # 训练数据记录
    training_data = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'max_games': max_games,
        'hyperparameters': {
            'learning_rate': LR,
            'batch_size': BATCH_SIZE,
            'gamma': 0.9,
            'memory_size': MAX_MEMORY,
            'hidden_size': 256
        },
        'games': []
    }
    
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    agent = Agent()
    game = SnakeGameAI()
    
    print(f"开始训练，目标局数: {max_games}")
    print(f"日志目录: {log_dir}")
    print("="*60)
    
    while agent.n_games < max_games:
        # get old state
        state_old = agent.get_state(game)

        # get move
        final_move = agent.get_action(state_old)

        # perform move and get new state
        reward, done, score = game.play_step(final_move)
        state_new = agent.get_state(game)

        # train short memory
        agent.train_short_memory(state_old, final_move, reward, state_new, done)

        # remember
        agent.remember(state_old, final_move, reward, state_new, done)

        if done:
            # train long memory, plot result
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            if score > record:
                record = score
                agent.model.save()

            # 记录本局数据
            game_info = {
                'game_number': agent.n_games,
                'score': score,
                'epsilon': max(0, 80 - agent.n_games),
                'is_new_record': score == record
            }
            training_data['games'].append(game_info)
            
            print(f'Game {agent.n_games}/{max_games} | Score: {score} | Record: {record} | Epsilon: {max(0, 80-agent.n_games):.1f}')

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            plot(plot_scores, plot_mean_scores)
    
    # 保存训练数据
    data_file = os.path.join(log_dir, 'training_data.json')
    with open(data_file, 'w') as f:
        json.dump(training_data, f, indent=2)
    
    # 保存最终统计数据
    stats = {
        'total_games': agent.n_games,
        'final_record': record,
        'final_mean_score': total_score / agent.n_games,
        'last_10_games_avg': np.mean(plot_scores[-10:]) if len(plot_scores) >= 10 else plot_scores[-1],
        'last_50_games_avg': np.mean(plot_scores[-50:]) if len(plot_scores) >= 50 else np.mean(plot_scores),
        'max_score_in_experiment': max(plot_scores)
    }
    
    stats_file = os.path.join(log_dir, 'statistics.json')
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print("="*60)
    print("训练完成！")
    print(f"最终最高分: {record}")
    print(f"平均得分: {stats['final_mean_score']:.2f}")
    print(f"最后10局平均: {stats['last_10_games_avg']:.2f}")
    print(f"数据已保存到: {log_dir}")
    
    return agent, plot_scores, plot_mean_scores


if __name__ == '__main__':
    # 运行200局训练
    agent, scores, mean_scores = train_with_logging(max_games=200)
