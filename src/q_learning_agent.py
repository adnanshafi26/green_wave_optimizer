import random
import numpy as np


class QLearningAgent:
    def __init__(self, actions, alpha=0.1, gamma=0.9, epsilon=0.2):
        self.q_table = {}
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.actions = actions

    def get_q(self, state, action):
        return self.q_table.get((state, action), 0.0)

    def choose_action(self, state, possible_actions):
        if not possible_actions:
            return None

        # exploration
        if random.random() < self.epsilon:
            return random.choice(possible_actions)

        # exploitation
        q_values = [self.get_q(state, a) for a in possible_actions]
        max_q = max(q_values)

        best_actions = [
            a for a, q in zip(possible_actions, q_values) if q == max_q
        ]
        return random.choice(best_actions)

    def update(self, state, action, reward, next_state, next_possible_actions):
        current_q = self.get_q(state, action)

        if next_possible_actions:
            next_q = max([self.get_q(next_state, a) for a in next_possible_actions])
        else:
            next_q = 0

        new_q = current_q + self.alpha * (
            reward + self.gamma * next_q - current_q
        )

        self.q_table[(state, action)] = new_q