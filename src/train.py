from environment import DeliveryEnvironment
from q_learning_agent import QLearningAgent
import matplotlib.pyplot as plt

# Initialize environment and agent
env = DeliveryEnvironment()
agent = QLearningAgent(actions=None)

episodes = 200
rewards_per_episode = []
on_time_count = 0  # ✅ SLA counter

for ep in range(episodes):
    state = env.reset()
    total_reward = 0

    for step in range(50):
        possible_actions = env.get_possible_actions()
        action = agent.choose_action(state, possible_actions)

        if action is None:
            break

        next_state, reward, done, _ = env.step(action)
        next_possible = env.get_possible_actions()

        agent.update(state, action, reward, next_state, next_possible)

        state = next_state
        total_reward += reward

        if done:
            break

    # ✅ Track on-time delivery
    if env.on_time:
        on_time_count += 1

    rewards_per_episode.append(total_reward)

# Close environment
env.close()

# ✅ Calculate SLA
on_time_rate = (on_time_count / episodes) * 100
print(f"On-time delivery rate: {on_time_rate:.2f}%")

# ✅ Plot learning curve
plt.plot(rewards_per_episode)
plt.title("Training Performance")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.show()