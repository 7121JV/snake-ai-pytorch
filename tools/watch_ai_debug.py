"""
调试版本：实时显示 AI 的决策过程
"""
import torch
from game import SnakeGameAI, Direction, Point
from model import Linear_QNet
import pygame
import sys
import io

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

def load_model():
    model = Linear_QNet(11, 256, 3)
    try:
        model.load_state_dict(torch.load('./model/model.pth', map_location=torch.device('cpu')))
        model.eval()
        return model
    except Exception as e:
        print(f"Error: {e}")
        return None

def get_state(game):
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

def debug_play():
    print("Loading model...")
    model = load_model()
    if model is None:
        return
    
    print("\nDebug Mode - Real-time decision analysis")
    print("Q values: [Straight, Right, Left]")
    print("\nPress [D] to toggle debug display")
    print("      [Q] to quit\n")
    
    game = SnakeGameAI()
    clock = pygame.time.Clock()
    game_speed = 40
    show_debug = True
    
    font_debug = pygame.font.Font('arial.ttf', 20)
    
    while True:
        # 获取状态
        state = get_state(game)
        
        # 模型预测
        with torch.no_grad():
            prediction = model(state)
            q_values = prediction.tolist()
            action = prediction.argmax(dim=0).item()

        # 转换为 one-hot 格式 [straight, right, left]
        final_move = [0, 0, 0]
        final_move[action] = 1

        # 调试输出
        if show_debug:
            print(f"\nStep: Action={['Straight','Right','Left'][action]} | Q-Values={q_values}")
            print(f"Score: {game.score} | Head: {game.head} | Food: {game.food}")
        
        # 执行动作
        reward, done, score = game.play_step(final_move)
        
        # 绘制调试信息
        if show_debug:
            q_text = font_debug.render(f"Q: [{q_values[0]:.2f}, {q_values[1]:.2f}, {q_values[2]:.2f}]", 
                                       True, (0, 255, 0))
            action_text = font_debug.render(f"Action: {['Straight','Right','Left'][action]}", 
                                          True, (255, 255, 0))
            game.display.blit(q_text, [10, 30])
            game.display.blit(action_text, [10, 55])
        
        pygame.display.flip()
        
        # 事件处理
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_q):
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN and event.key == pygame.K_d:
                show_debug = not show_debug
                print(f"\nDebug display: {'ON' if show_debug else 'OFF'}")
        
        clock.tick(game_speed)
        
        if done:
            print(f"\nGame Over! Final Score: {score}")
            pygame.time.delay(2000)
            game.reset()

if __name__ == '__main__':
    try:
        debug_play()
    except Exception as e:
        print(f"\nError: {e}")
        pygame.quit()
