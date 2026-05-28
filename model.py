import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os

class Linear_QNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        # Determine target device (GPU if available)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)
        
        # Transfer model parameter tensors to designated device
        self.to(self.device)

    def forward(self, x):
        x = F.relu(self.linear1(x))
        x = self.linear2(x)
        return x

    def save(self, file_name='model.pth', record=0, n_games=0):
        model_folder_path = './model'
        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)

        file_name = os.path.join(model_folder_path, file_name)
        checkpoint = {
            'state_dict': self.state_dict(),
            'record': record,
            'n_games': n_games
        }
        torch.save(checkpoint, file_name)
        print(f"[Model] Saved model weights successfully (Record: {record}, Games: {n_games}) to: {file_name}")

class QTrainer:
    def __init__(self, model, lr, gamma, target_model=None):
        self.model = model
        self.target_model = target_model if target_model is not None else model
        self.lr = lr
        self.gamma = gamma
        self.optimizer = optim.Adam(model.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()

    def train_step(self, state, action, reward, next_state, done):
        # Convert state values to PyTorch Tensors on correct device
        device = self.model.device
        state = torch.tensor(np_array_or_list(state), dtype=torch.float, device=device)
        next_state = torch.tensor(np_array_or_list(next_state), dtype=torch.float, device=device)
        action = torch.tensor(np_array_or_list(action), dtype=torch.long, device=device)
        reward = torch.tensor(np_array_or_list(reward), dtype=torch.float, device=device)
        # done can be boolean array
        
        # Handle single sample inputs (shape: [num_features] instead of [batch_size, num_features])
        if len(state.shape) == 1:
            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            done = (done, )

        # 1: Predict Q values with current state
        pred = self.model(state)

        # 2: Target Q-values: Q_new = R + y * max(next_predicted_Q_value)
        # Clone pred so that we only update the action index that was actually taken
        target = pred.clone()
        
        for idx in range(len(done)):
            Q_new = reward[idx]
            if not done[idx]:
                # Bellman equation: Q_new = reward + gamma * max_Q(next_state) calculated via stable target model
                Q_new = reward[idx] + self.gamma * torch.max(self.target_model(next_state[idx]))

            # Set target value for action taken:
            # Action is encoded one-hot: e.g. [1, 0, 0], [0, 1, 0], [0, 0, 1]
            action_idx = torch.argmax(action[idx]).item()
            target[idx][action_idx] = Q_new
            
        # 3: Backpropagation
        self.optimizer.zero_grad()
        loss = self.criterion(target, pred)
        loss.backward()
        self.optimizer.step()

def np_array_or_list(obj):
    import numpy as np
    if isinstance(obj, np.ndarray):
        return obj
    return np.array(obj)
