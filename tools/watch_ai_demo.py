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
    try:
        model.load_state_dict(torch.load('./model/model.pth', map_location=torch.device('cpu')))
        model.eval()  # 设置为评估模式
        print("Model loaded successfully!")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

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

def watch_ai_play():
    """观看 AI 玩多局游戏"""
    print("Loading trained model...")
    model = load_model()
    
    if model is None:
        print("Failed to load model. Exiting...")
        return
    
    print("\n" + "="*50)
    print("AI Demo - Watch the trained agent play!")
    print("="*50)
    print("\nControls:")
    print("  [SPACE] - Pause/Resume")
    print("  [1-9]   - Set speed (1=slow, 9=fast)")
    print("  [N]     - Next game")
    print("  [Q]     - Quit")
    print("="*50 + "\n")
    
    game_num = 1
    scores = []
    clock = pygame.time.Clock()
    game_speed = 40
    paused = False
    
    while True:
        print(f"\n--- Game #{game_num} ---")
        
        game = SnakeGameAI()
        game.reset()
        
        while True:
            # 处理事件
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    print("\nFinal Statistics:")
                    print(f"  Games played: {len(scores)}")
                    print(f"  Average score: {sum(scores)/len(scores):.2f}")
                    print(f"  Best score: {max(scores)}")
                    return
                
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        paused = not paused
                        print("Paused" if paused else "Resumed")
                    elif event.key in [pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5, 
                                     pygame.K_6, pygame.K_7, pygame.K_8, pygame.K_9]:
                        game_speed = int(event.unicode) * 10
                        print(f"Speed set to: {game_speed}")
                    elif event.key == pygame.K_n:
                        # 跳过当前游戏
                        scores.append(game.score)
                        print(f"Skipped! Score: {game.score}")
                        break
                    elif event.key == pygame.K_q:
                        pygame.quit()
                        print("\nFinal Statistics:")
                        print(f"  Games played: {len(scores)}")
                        print(f"  Average score: {sum(scores)/len(scores):.2f}")
                        print(f"  Best score: {max(scores)}")
                        return
            
            if paused:
                pygame.time.delay(100)
                continue
            
            # 获取当前状态
            state_old = get_state(game)
            
            # 模型预测
            with torch.no_grad():
                prediction = model(state_old)
                move = prediction.argmax(dim=0).item()

            # 转换为 one-hot 格式 [straight, right, left]
            final_move = [0, 0, 0]
            final_move[move] = 1

            # 执行动作
            reward, done, score = game.play_step(final_move)
            
            # 控制游戏速度
            clock.tick(game_speed)
            
            if done:
                scores.append(score)
                print(f"Game Over! Score: {score}")
                
                if len(scores) > 1:
                    avg_score = sum(scores) / len(scores)
                    print(f"Average: {avg_score:.2f} | Best: {max(scores)}")
                
                game_num += 1
                
                # 显示当前得分
                font = pygame.font.Font('arial.ttf', 30)
                text = font.render(f"Score: {score}  Avg: {sum(scores)/len(scores):.1f}  Press N for next game", 
                                  True, (255, 255, 255))
                game.display.blit(text, [game.w//2 - 300, game.h//2])
                pygame.display.flip()
                
                break

if __name__ == '__main__':
    try:
        watch_ai_play()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        pygame.quit()
    except Exception as e:
        print(f"\nError: {e}")
        pygame.quit()
