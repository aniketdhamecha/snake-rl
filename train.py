import os
import torch
import argparse
from agent import Agent
from game import SnakeGameAI
from helper import plot

def train(headless=False):
    """
    Main orchestration loop for Reinforcement Learning Snake agent training.
    """
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    
    print("[Train] Initializing RL Agent & Game Environment...")
    agent = Agent()
    game = SnakeGameAI(headless=headless)
    
    # Check if a saved model exists to resume training seamlessly
    checkpoint_path = './model/model.pth'
    if os.path.exists(checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path, map_location=agent.model.device)
            state_dict = checkpoint['state_dict'] if (isinstance(checkpoint, dict) and 'state_dict' in checkpoint) else checkpoint
            
            # Dimension mismatch detection: check if first layer expects anything other than 20 inputs
            first_layer_weight = state_dict.get('linear1.weight')
            if first_layer_weight is not None and first_layer_weight.shape[1] != 20:
                old_size = first_layer_weight.shape[1]
                legacy_backup_path = f'./model/model_legacy_{old_size}.pth'
                import shutil
                shutil.copyfile(checkpoint_path, legacy_backup_path)
                print(f"[Model] Found legacy {old_size}-feature model. Saved a secure backup to: {legacy_backup_path}")
                raise ValueError(f"Legacy model mismatch ({old_size} inputs vs new 20 inputs).")
                
            if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                agent.model.load_state_dict(checkpoint['state_dict'])
                record = checkpoint.get('record', 0)
                agent.n_games = checkpoint.get('n_games', 0)
                print(f"[Model] Pre-trained weights loaded. Resuming from Game {agent.n_games} with loaded Record {record}...")
            else:
                agent.model.load_state_dict(checkpoint)
                print(f"[Model] Pre-trained weights loaded (legacy state_dict format). Resuming training...")
            
            # Set to standard training mode
            agent.model.train()
        except Exception as e:
            print(f"[Model] Resetting to new shape: {e}")
            print("[Model] Starting training a smarter 14-feature model from scratch.")
            record = 0
            agent.n_games = 0
            
    print("\n" + "="*50)
    print("  TRAINING LAUNCHED SUCCESSFULLY!")
    if headless:
        print("  - Running in HEADLESS mode (maximum execution speed)")
        print("  - Pygame rendering and Matplotlib plotting are bypassed")
    else:
        print("  - Use Up/Down Arrows to adjust Pygame speed")
        print("  - Use Spacebar to Pause/Resume")
    print("="*50 + "\n")
    
    while True:
        # 1. Observe current state
        state_old = agent.get_state(game)
        
        # 2. Choose action (Epsilon-greedy choice)
        final_move = agent.get_action(state_old)
        
        # 3. Perform action in environment and receive rewards & status
        reward, done, score = game.play_step(final_move)
        
        # 4. Observe new state
        state_new = agent.get_state(game)
        
        # 5. Train short-term memory (single step transition)
        agent.train_short_memory(state_old, final_move, reward, state_new, done)
        
        # 6. Store experience in Replay Memory buffer
        agent.remember(state_old, final_move, reward, state_new, done)
        
        # 7. If terminal state (collision or timeout): Reset and train long-term memory
        if done:
            game.reset()
            agent.n_games += 1
            
            # Train model on sampled batches from long term experience replay memory
            agent.train_long_memory()
            
            # Update and save the best model weights if high-score is beaten
            if score > record:
                record = score
                agent.model.save(record=record, n_games=agent.n_games)
                
            print(f"Game: {agent.n_games:<4} | Score: {score:<4} | Record: {record:<4} | Epsilon: {agent.epsilon:.1f}")
            
            # Record scores for dynamic plotting
            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            
            # Trigger real-time plotting (only when NOT in headless mode to optimize performance)
            if not headless:
                plot(plot_scores, plot_mean_scores)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train RL Snake Agent')
    parser.add_argument('--headless', action='store_true', help='Run in headless mode (no visual rendering) for maximum training speed')
    args = parser.parse_args()
    
    train(headless=args.headless)
