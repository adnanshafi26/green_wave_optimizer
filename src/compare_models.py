import json
import os
from environment import DeliveryEnvironment
from q_learning_agent import QLearningAgent
from baseline import ShortestPathBaseline
import numpy as np

episodes = 200

# ================= RL MODEL =================
env = DeliveryEnvironment()
agent = QLearningAgent(actions=None)

rl_fuel = []
rl_carbon = []
rl_on_time = 0

for ep in range(episodes):
    state = env.reset()

    for step in range(50):
        actions = env.get_possible_actions()
        action = agent.choose_action(state, actions)

        if action is None:
            break

        next_state, reward, done, _ = env.step(action)
        next_actions = env.get_possible_actions()

        agent.update(state, action, reward, next_state, next_actions)
        state = next_state

        if done:
            break

    rl_fuel.append(env.total_fuel)
    rl_carbon.append(env.total_carbon)

    if env.on_time:
        rl_on_time += 1

env.close()

# ================= BASELINE =================
baseline = ShortestPathBaseline()

base_fuel = []
base_carbon = []
base_on_time = 0

for _ in range(episodes):
    f, c, on_time = baseline.run_episode()
    base_fuel.append(f)
    base_carbon.append(c)
    if on_time:
        base_on_time += 1

baseline.close()

# ================= RESULTS =================
print("\n===== PERFORMANCE COMPARISON =====")

print("\nRL Agent:")
print(f"Avg Fuel: {np.mean(rl_fuel):.2f}")
print(f"Avg Carbon: {np.mean(rl_carbon):.2f}")
print(f"On-time %: {(rl_on_time/episodes)*100:.2f}")

print("\nShortest Path Baseline:")
print(f"Avg Fuel: {np.mean(base_fuel):.2f}")
print(f"Avg Carbon: {np.mean(base_carbon):.2f}")
print(f"On-time %: {(base_on_time/episodes)*100:.2f}")

fuel_saving = (np.mean(base_fuel) - np.mean(rl_fuel)) / np.mean(base_fuel) * 100
carbon_saving = (np.mean(base_carbon) - np.mean(rl_carbon)) / np.mean(base_carbon) * 100

print("\n===== BUSINESS IMPACT =====")
print(f"Fuel Reduction: {fuel_saving:.2f}%")
print(f"Carbon Reduction: {carbon_saving:.2f}%")

# ================= SAVE RESULTS =================
results = {
    "rl_avg_fuel": float(np.mean(rl_fuel)),
    "rl_avg_carbon": float(np.mean(rl_carbon)),
    "rl_on_time": float((rl_on_time/episodes)*100),
    "baseline_avg_fuel": float(np.mean(base_fuel)),
    "baseline_avg_carbon": float(np.mean(base_carbon)),
    "baseline_on_time": float((base_on_time/episodes)*100),
    "fuel_reduction": float(fuel_saving),
    "carbon_reduction": float(carbon_saving),
}

os.makedirs("results", exist_ok=True)

with open("results/metrics.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nResults saved to results/metrics.json")