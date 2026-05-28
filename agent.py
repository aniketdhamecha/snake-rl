import torch
import random
import numpy as np
from collections import deque
from game import SnakeGameAI, Direction, Point, BLOCK_SIZE
from model import Linear_QNet, QTrainer

MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001

class Agent:
    def __init__(self):
        self.n_games = 0
        self.epsilon = 0    # Exploration rate
        self.gamma = 0.9    # Discount rate
        self.memory = deque(maxlen=MAX_MEMORY) # Replay memory
        
        # Input features: 17 (11 original + 3 distance-to-collision + 3 BFS pocket sensors)
        self.model = Linear_QNet(17, 256, 3)
        self.target_model = Linear_QNet(17, 256, 3)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval() # Target network only used in eval mode for Bellman updates
        
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma, target_model=self.target_model)
        
    def _get_distance_to_collision(self, game, start_pt, vec):
        dist = 0
        pt = start_pt
        while True:
            pt = Point(pt.x + vec.x, pt.y + vec.y)
            dist += 1
            if game.is_collision(pt):
                return dist
            if dist > 40:
                return dist
    def _bfs_pocket_size(self, game, start_pt):
        # If the starting point is already a collision, pocket size is 0
        if game.is_collision(start_pt):
            return 0
            
        queue = deque([start_pt])
        visited = {start_pt}
        count = 0
        
        # Stop BFS early once count exceeds snake's length + 10 for hyper-fast execution
        limit = len(game.snake) + 10
        
        while queue:
            curr = queue.popleft()
            count += 1
            if count > limit:
                return count
                
            # Check 4 grid neighbors
            for dx, dy in [(-BLOCK_SIZE, 0), (BLOCK_SIZE, 0), (0, -BLOCK_SIZE), (0, BLOCK_SIZE)]:
                neighbor = Point(curr.x + dx, curr.y + dy)
                if 0 <= neighbor.x < game.w and 0 <= neighbor.y < game.h:
                    if neighbor not in game.snake and neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
                        
        return count

    def get_state(self, game):
        head = game.head
        
        # Neighboring cells relative to grid system
        point_l = Point(head.x - BLOCK_SIZE, head.y)
        point_r = Point(head.x + BLOCK_SIZE, head.y)
        point_u = Point(head.x, head.y - BLOCK_SIZE)
        point_d = Point(head.x, head.y + BLOCK_SIZE)
        
        # One-hot flags for current movement directions
        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN
        
        # Determine relative lookahead direction vectors based on current heading
        if dir_r:
            vec_straight = Point(BLOCK_SIZE, 0)
            vec_right = Point(0, BLOCK_SIZE)
            vec_left = Point(0, -BLOCK_SIZE)
        elif dir_l:
            vec_straight = Point(-BLOCK_SIZE, 0)
            vec_right = Point(0, -BLOCK_SIZE)
            vec_left = Point(0, BLOCK_SIZE)
        elif dir_u:
            vec_straight = Point(0, -BLOCK_SIZE)
            vec_right = Point(BLOCK_SIZE, 0)
            vec_left = Point(-BLOCK_SIZE, 0)
        else: # dir_d
            vec_straight = Point(0, BLOCK_SIZE)
            vec_right = Point(-BLOCK_SIZE, 0)
            vec_left = Point(BLOCK_SIZE, 0)

        # Compute continuous distance lookaheads to collision
        dist_s = self._get_distance_to_collision(game, head, vec_straight)
        dist_r = self._get_distance_to_collision(game, head, vec_right)
        dist_l = self._get_distance_to_collision(game, head, vec_left)

        # Calculate BFS pocket sizes from the immediate next coordinates in each relative direction
        pocket_s = self._bfs_pocket_size(game, Point(head.x + vec_straight.x, head.y + vec_straight.y))
        pocket_r = self._bfs_pocket_size(game, Point(head.x + vec_right.x, head.y + vec_right.y))
        pocket_l = self._bfs_pocket_size(game, Point(head.x + vec_left.x, head.y + vec_left.y))

        # Normalize relative to the snake's current length
        # 1.0 means the empty space is larger than the snake (safe)
        # < 1.0 means it is a trapping dead-end pocket smaller than the snake's body (unsafe)
        snake_len = len(game.snake)
        pocket_s_norm = min(1.0, pocket_s / snake_len) if snake_len > 0 else 1.0
        pocket_r_norm = min(1.0, pocket_r / snake_len) if snake_len > 0 else 1.0
        pocket_l_norm = min(1.0, pocket_l / snake_len) if snake_len > 0 else 1.0

        state = [
            # 1. Danger straight (based on heading direction)
            (dir_r and game.is_collision(point_r)) or 
            (dir_l and game.is_collision(point_l)) or 
            (dir_u and game.is_collision(point_u)) or 
            (dir_d and game.is_collision(point_d)),

            # 2. Danger right (clockwise turn)
            (dir_u and game.is_collision(point_r)) or 
            (dir_d and game.is_collision(point_l)) or 
            (dir_l and game.is_collision(point_u)) or 
            (dir_r and game.is_collision(point_d)),

            # 3. Danger left (counter-clockwise turn)
            (dir_d and game.is_collision(point_r)) or 
            (dir_u and game.is_collision(point_l)) or 
            (dir_r and game.is_collision(point_u)) or 
            (dir_l and game.is_collision(point_d)),
            
            # 4. Heading direction
            dir_l,
            dir_r,
            dir_u,
            dir_d,
            
            # 5. Food position relative to snake head
            game.food.x < game.head.x,  # food left
            game.food.x > game.head.x,  # food right
            game.food.y < game.head.y,  # food up
            game.food.y > game.head.y,  # food down
            
            # 6. Depth perception features (1 / distance_to_collision)
            1.0 / dist_s,
            1.0 / dist_r,
            1.0 / dist_l,
            
            # 7. BFS trapping pocket sensors
            pocket_s_norm,
            pocket_r_norm,
            pocket_l_norm
        ]
        
        # Convert state list to float numpy array
        return np.array(state, dtype=np.float32)
        
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
        
    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_sample = self.memory
            
        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)
        
        # Synchronize Target network weights for learning stability at the end of each game
        self.target_model.load_state_dict(self.model.state_dict())
        
    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)
        
    def get_action(self, state):
        # Epsilon-greedy logic: Explore randomly at first, exploit model predictions later.
        # Epsilon decreases linearly from 80 down to a minimum of 0 as training games progress.
        self.epsilon = max(0, 80 - self.n_games)
        final_move = [0, 0, 0]
        
        # Roll standard exploration chance (0 to 200)
        if random.randint(0, 200) < self.epsilon:
            move_idx = random.randint(0, 2)
            final_move[move_idx] = 1
        else:
            # Predict best action from the neural network
            state_tensor = torch.tensor(state, dtype=torch.float, device=self.model.device)
            prediction = self.model(state_tensor)
            move_idx = torch.argmax(prediction).item()
            final_move[move_idx] = 1
            
        return final_move
