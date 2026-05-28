import pygame
import random
from collections import namedtuple
import numpy as np

# Coordinate structure
Point = namedtuple('Point', 'x, y')

# Colors (Sleek Dark Theme)
COLOR_BG = (26, 29, 36)        # Deep dark slate
COLOR_GRID = (36, 40, 50)      # Slightly lighter slate for grid lines
COLOR_SNAKE_HEAD = (0, 255, 102) # Glowing neon green
COLOR_SNAKE_BODY = (0, 180, 80) # Dimmer neon green
COLOR_FOOD = (255, 51, 102)    # Vibrant coral/red
COLOR_TEXT = (240, 240, 245)   # Off-white
COLOR_ACCENT = (0, 229, 255)   # Neon blue for borders and scores

# Game Directions
class Direction:
    RIGHT = 0
    DOWN = 1
    LEFT = 2
    UP = 3

BLOCK_SIZE = 20

class SnakeGameAI:
    def __init__(self, w=640, h=480, headless=False):
        self.w = w
        self.h = h
        self.headless = headless
        
        # Init pygame
        pygame.init()
        self.clock = pygame.time.Clock()
        
        if not self.headless:
            pygame.display.set_caption('Reinforcement Learning Snake AI')
            self.display = pygame.display.set_mode((self.w, self.h))
            self.font = pygame.font.SysFont('arial', 20)
            self.font_large = pygame.font.SysFont('arial', 24, bold=True)
        
        # Initial config
        self.speed = 60 # Default training speed (FPS)
        self.paused = False
        
        # Reset game state
        self.reset()
        
    def reset(self):
        # Init snake state (facing RIGHT at the middle of the board)
        self.direction = Direction.RIGHT
        
        self.head = Point(self.w / 2, self.h / 2)
        self.snake = [
            self.head,
            Point(self.head.x - BLOCK_SIZE, self.head.y),
            Point(self.head.x - (2 * BLOCK_SIZE), self.head.y)
        ]
        
        self.score = 0
        self.food = None
        self._place_food()
        
        # Track frames to detect infinite loops (stops snake spinning in circles)
        self.frame_iteration = 0
        
    def _place_food(self):
        # Spawns food at random grid coordinate, making sure it doesn't overlap the snake
        x = random.randint(0, (self.w - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        y = random.randint(0, (self.h - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        self.food = Point(x, y)
        if self.food in self.snake:
            self._place_food()
            
    def play_step(self, action):
        self.frame_iteration += 1
        
        if not self.headless:
            # 1. Listen for user keyboard inputs (Interactive Speed Controls & Pause)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    quit()
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        self.paused = not self.paused
                        print(f"[Game] {'Paused' if self.paused else 'Resumed'} training.")
                    elif event.key == pygame.K_UP:
                        self.speed = min(500, self.speed + 10)
                        print(f"[Game] Speed increased to {self.speed} FPS.")
                    elif event.key == pygame.K_DOWN:
                        self.speed = max(5, self.speed - 10)
                        print(f"[Game] Speed decreased to {self.speed} FPS.")
            
            # Keep waiting if paused
            while self.paused:
                self.clock.tick(10)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        quit()
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_SPACE:
                            self.paused = False
                            print("[Game] Resumed training.")
        
        # 2. Move snake according to action
        self._move(action) # Updates the head position
        self.snake.insert(0, self.head)
        
        # 3. Check for Game Over (collision or idle loop timeout)
        reward = 0
        game_over = False
        
        # Collision check
        if self.is_collision() or self.frame_iteration > 100 * len(self.snake):
            game_over = True
            reward = -10
            return reward, game_over, self.score
            
        # 4. Check if snake ate food
        if self.head == self.food:
            self.score += 1
            reward = 10
            self._place_food()
        else:
            # If food not eaten, pop tail to simulate movement
            self.snake.pop()
            # Scale down step penalty as the snake gets longer to prioritize safe survival over raw speed
            if len(self.snake) < 15:
                reward = -0.1
            elif len(self.snake) < 30:
                reward = -0.02
            else:
                reward = 0.0  # Safe perimeter pathing is fully valued for long snakes
            
        # 5. Render Pygame UI and update clock
        if not self.headless:
            self._update_ui()
            self.clock.tick(self.speed)
        
        # 6. Return reward, game over, score
        return reward, game_over, self.score
        
    def is_collision(self, pt=None):
        if pt is None:
            pt = self.head
            
        # Check boundary collision
        if pt.x > self.w - BLOCK_SIZE or pt.x < 0 or pt.y > self.h - BLOCK_SIZE or pt.y < 0:
            return True
            
        # Check self-collision
        if pt in self.snake[1:]:
            return True
            
        return False
        
    def _update_ui(self):
        # Draw background
        self.display.fill(COLOR_BG)
        
        # Draw subtle grid lines for precise styling
        for x in range(0, self.w, BLOCK_SIZE):
            pygame.draw.line(self.display, COLOR_GRID, (x, 0), (x, self.h))
        for y in range(0, self.h, BLOCK_SIZE):
            pygame.draw.line(self.display, COLOR_GRID, (0, y), (self.w, y))
            
        # Draw Snake
        for i, pt in enumerate(self.snake):
            color = COLOR_SNAKE_HEAD if i == 0 else COLOR_SNAKE_BODY
            # Draw outer block
            pygame.draw.rect(self.display, color, pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))
            # Draw inner block for segment texture
            pygame.draw.rect(self.display, COLOR_BG, pygame.Rect(pt.x + 2, pt.y + 2, BLOCK_SIZE - 4, BLOCK_SIZE - 4), 1)
            
        # Draw Food (smooth round shape or stylish diamond)
        pygame.draw.ellipse(self.display, COLOR_FOOD, pygame.Rect(self.food.x + 2, self.food.y + 2, BLOCK_SIZE - 4, BLOCK_SIZE - 4))
        
        # Render Text Panel (Top-left info card)
        score_text = self.font.render(f"Score: {self.score}", True, COLOR_TEXT)
        speed_text = self.font.render(f"Speed: {self.speed} FPS  [Up/Down Arrow to adjust]", True, COLOR_ACCENT)
        pause_text = self.font.render("[Space] to Pause/Resume", True, COLOR_TEXT)
        
        # Semi-transparent HUD overlay background
        hud_bg = pygame.Surface((300, 85))
        hud_bg.set_alpha(180)
        hud_bg.fill((15, 17, 22))
        self.display.blit(hud_bg, (10, 10))
        
        self.display.blit(score_text, (20, 15))
        self.display.blit(speed_text, (20, 38))
        self.display.blit(pause_text, (20, 61))
        
        pygame.display.flip()
        
    def _move(self, action):
        # Action formats:
        # [1, 0, 0] -> Straight
        # [0, 1, 0] -> Right Turn
        # [0, 0, 1] -> Left Turn
        
        # Directions cycle: [RIGHT, DOWN, LEFT, UP] (clockwise)
        # RIGHT (0) -> DOWN (1) -> LEFT (2) -> UP (3)
        
        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)
        
        if np.array_equal(action, [1, 0, 0]):
            # Go straight (direction index stays unchanged)
            new_dir = clock_wise[idx]
        elif np.array_equal(action, [0, 1, 0]):
            # Turn right (next index clockwise)
            next_idx = (idx + 1) % 4
            new_dir = clock_wise[next_idx]
        else: # [0, 0, 1]
            # Turn left (previous index clockwise / next index counter-clockwise)
            next_idx = (idx - 1) % 4
            new_dir = clock_wise[next_idx]
            
        self.direction = new_dir
        
        # Compute new head coordinate
        x = self.head.x
        y = self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE
            
        self.head = Point(x, y)
