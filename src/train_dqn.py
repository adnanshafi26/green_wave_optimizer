from environment import DeliveryEnvironment
from dqn_agent import DQNAgent
from state_encoder import encode_state
import matplotlib.pyplot as plt
import numpy as np
import os
import json

env = DeliveryEnvironment()
agent = DQNAgent()

episodes = 800
rewards = []

for ep in range(episodes):
    env.reset()
    state_vec = encode_state(env)
    total_reward = 0

    for step in range(60):
        possible_nodes = env.get_possible_actions()
        valid_actions = list(range(len(possible_nodes)))

        if not valid_actions:
            break

        action_idx = agent.choose_action(state_vec, valid_actions)
        next_node = possible_nodes[action_idx]

        _, reward, done, _ = env.step(next_node)
        next_state_vec = encode_state(env)

        agent.store_experience(
            state_vec,
            action_idx,
            reward,
            next_state_vec,
            done
        )

        agent.train_from_memory()

        state_vec = next_state_vec
        total_reward += reward

        if done:
            break

    rewards.append(total_reward)
    agent.decay_epsilon()

    # ================= ATOMIC LIVE LOGGING =================
    os.makedirs("results", exist_ok=True)

    temp_path = "results/live_rewards.tmp"
    final_path = "results/live_rewards.json"

    try:
        with open(temp_path, "w") as f:
            json.dump({"rewards": rewards}, f)
        os.replace(temp_path, final_path)
    except Exception:
        pass

env.close()

# ================= FINAL SMOOTH + CONFIDENCE =================
window = 20
rewards_arr = np.array(rewards)

if len(rewards_arr) >= window:
    smooth_rewards = np.convolve(
        rewards_arr,
        np.ones(window) / window,
        mode="valid"
    )

    rolling_std = [
        np.std(rewards_arr[max(0, i-window):i+1])
        for i in range(len(smooth_rewards))
    ]
    rolling_std = np.array(rolling_std)
else:
    smooth_rewards = rewards_arr
    rolling_std = np.zeros_like(rewards_arr)

x_vals = range(len(smooth_rewards))

plt.figure(figsize=(8, 5))
plt.plot(rewards_arr, alpha=0.25, label="Raw Reward")
plt.plot(x_vals, smooth_rewards, linewidth=2, label="Smoothed Reward")

plt.fill_between(
    x_vals,
    smooth_rewards - rolling_std,
    smooth_rewards + rolling_std,
    alpha=0.2,
    label="Confidence Band"
)

plt.title("DQN Training Performance (With Confidence Band)")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.legend()
plt.grid(True)

plt.savefig("results/dqn_training_curve.png")
plt.show()

print("✅ DQN training + atomic live logging complete.")