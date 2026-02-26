from fleet_manager import FleetManager
from dqn_agent import DQNAgent
from state_encoder import encode_state
import matplotlib.pyplot as plt
import numpy as np
import json
import os

NUM_VEHICLES = 3
EPISODES = 800

fleet = FleetManager(num_vehicles=NUM_VEHICLES)
agent = DQNAgent()

fleet_rewards = []

for ep in range(EPISODES):
    fleet.reset()
    episode_reward = 0

    for vehicle_idx in range(NUM_VEHICLES):
        env = fleet.vehicles[vehicle_idx]
        state_vec = encode_state(env)

        for step in range(60):
            possible_nodes = fleet.get_possible_actions(vehicle_idx)
            valid_actions = list(range(len(possible_nodes)))

            if not valid_actions:
                break

            action_idx = agent.choose_action(state_vec, valid_actions)
            next_node = possible_nodes[action_idx]

            _, reward, done, _ = fleet.step_vehicle(vehicle_idx, next_node)
            next_state_vec = encode_state(env)

            agent.store_experience(
                state_vec,
                action_idx,
                reward,
                next_state_vec,
                done,
            )

            agent.train_from_memory()

            state_vec = next_state_vec
            episode_reward += reward

            if done:
                break

    fleet_rewards.append(episode_reward)
    agent.decay_epsilon()

# ================= SAVE FLEET METRICS =================
metrics = fleet.get_fleet_metrics()

results = {
    "fleet_total_fuel": float(metrics["fleet_fuel"]),
    "fleet_total_carbon": float(metrics["fleet_carbon"]),
    "fleet_on_time_rate": float(metrics["fleet_on_time"]),
    "fleet_avg_reward": float(sum(fleet_rewards) / len(fleet_rewards)),
}

os.makedirs("results", exist_ok=True)

with open("results/fleet_metrics.json", "w") as f:
    json.dump(results, f, indent=4)

fleet.close()

print("✅ Fleet metrics saved.")

# ================= SMOOTH + CONFIDENCE =================
window = 20
rewards_arr = np.array(fleet_rewards)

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

plt.title("Fleet DQN Performance (With Confidence Band)")
plt.xlabel("Episode")
plt.ylabel("Fleet Reward")
plt.legend()
plt.grid(True)

plt.savefig("results/fleet_training_curve.png")
plt.show()

print("✅ Fleet curve with confidence band saved.")