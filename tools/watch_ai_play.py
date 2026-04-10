import torch
from game import SnakeGameAI, Direction, Point
from model import Linear_QNet
import pygame
import sys
import io

# 修复 Windows 控制台编码问题
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

def load_model():
    """加载训练好的模型"""
    model = Linear_QNet(11, 256, 3)
    model.load_state_dict(torch.load('./model/model.pth', map_location=torch.device('cpu')))
    model.eval()  # 设置为评估模式
    return model

def get_state(game):
    """获取当前游戏状态（11维向量）"""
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
    
    return torch.tensor(state, dtype=torch.float)

def play_one_game():
    """使用训练好的模型玩一局"""
    print("Loading trained model...")
    model = load_model()
    
    print("Starting game...")
    game = SnakeGameAI()
    
    clock = pygame.time.Clock()
    game_speed = 40  # 控制游戏速度（越大越快）
    
    while True:
        # 获取当前状态
        state_old = get_state(game)
        
        # 模型预测
        with torch.no_grad():
            prediction = model(state_old)
            move = prediction.argmax(dim=0).item()  # 选择 Q 值最大的动作

        # 转换为 one-hot 格式 [straight, right, left]
        final_move = [0, 0, 0]
        final_move[move] = 1

        # 执行动作
        reward, done, score = game.play_step(final_move)
        
        # 按键控制
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    # 按空格键加速
                    game_speed = 100
                elif event.key == pygame.K_s:
                    # 按 s 键减速
                    game_speed = 20
                elif event.key == pygame.K_q:
                    # 按 q 键退出
                    pygame.quit()
                    return
        
        clock.tick(game_speed)
        
        if done:
            print(f"\nGame Over! Final Score: {score}")
            print("Press R to restart or Q to quit...")
            
            # 游戏结束界面
            while True:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        return
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_r:
                            play_one_game()  # 重新开始
                            return
                        elif event.key == pygame.K_q:
                            pygame.quit()
                            return
                
                pygame.time.delay(100)

if __name__ == '__main__':
    try:
        play_one_game()
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure the model file exists at ./model/model.pth")
        pygame.quit()
