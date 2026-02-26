import numpy as np


def encode_state(env):
    return np.array([
        hash(env.current_node) % 100 / 100,
        env.total_fuel / 100,
        env.total_carbon / 100,
        env.time_taken / 200,
    ], dtype=float)