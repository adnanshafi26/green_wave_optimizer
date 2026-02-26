import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque


class DQN(nn.Module):
    def __init__(self, state_size=4, action_size=10):
        super(DQN, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_size),
        )

    def forward(self, x):
        return self.network(x)


class DQNAgent:
    def __init__(self, state_size=4, action_size=10, lr=0.001):
        self.state_size = state_size
        self.action_size = action_size

        # main + target networks
        self.model = DQN(state_size, action_size)
        self.target_model = DQN(state_size, action_size)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

        # ✅ epsilon decay (FIXED)
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995

        self.gamma = 0.9

        # replay buffer
        self.memory = deque(maxlen=5000)
        self.batch_size = 32

        self.update_counter = 0
        self.target_update_freq = 20

    # ================= EPSILON DECAY =================
    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    # ================= MEMORY =================
    def store_experience(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    # ================= ACTION =================
    def choose_action(self, state_vector, valid_actions):
        if not valid_actions:
            return None

        if random.random() < self.epsilon:
            return random.choice(valid_actions)

        state_tensor = torch.FloatTensor(state_vector).unsqueeze(0)
        q_values = self.model(state_tensor).detach().numpy()[0]

        best_action = max(valid_actions, key=lambda a: q_values[a])
        return best_action

    # ================= TRAIN =================
    def train_from_memory(self):
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)

        states = []
        targets = []

        for state, action, reward, next_state, done in batch:
            state_t = torch.FloatTensor(state).unsqueeze(0)
            next_state_t = torch.FloatTensor(next_state).unsqueeze(0)

            q_values = self.model(state_t).detach().numpy()[0]
            next_q = self.target_model(next_state_t).detach().numpy()[0]

            target = q_values.copy()

            if done:
                target[action] = reward
            else:
                target[action] = reward + self.gamma * np.max(next_q)

            states.append(state)
            targets.append(target)

        states_tensor = torch.FloatTensor(np.array(states))
        targets_tensor = torch.FloatTensor(np.array(targets))

        predictions = self.model(states_tensor)
        loss = self.loss_fn(predictions, targets_tensor)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # update target network
        self.update_counter += 1
        if self.update_counter % self.target_update_freq == 0:
            self.target_model.load_state_dict(self.model.state_dict())