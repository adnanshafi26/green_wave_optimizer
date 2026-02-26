import sqlite3
import random
import networkx as nx


class DeliveryEnvironment:
    def __init__(self, db_path="database.db"):
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        self.graph = nx.DiGraph()
        self._build_graph()
        self.reset()

    def _build_graph(self):
        self.cursor.execute("""
            SELECT source, destination, distance,
                   fuel_cost, carbon_emission,
                   traffic_level, weather_factor
            FROM routes
        """)
        rows = self.cursor.fetchall()

        for row in rows:
            src, dst, dist, fuel, carbon, traffic, weather = row
            self.graph.add_edge(
                src,
                dst,
                distance=dist,
                fuel=fuel,
                carbon=carbon,
                traffic=traffic,
                weather=weather,
            )

    def reset(self):
        self.current_node = random.choice(list(self.graph.nodes))
        self.total_fuel = 0
        self.total_carbon = 0
        self.time_taken = 0
        self.on_time = True
        return self.current_node

    def get_possible_actions(self):
        return list(self.graph.successors(self.current_node))

    def step(self, action):
        if action not in self.graph[self.current_node]:
            return self.current_node, -10, True, {}

        edge = self.graph[self.current_node][action]

        fuel = edge["fuel"]
        carbon = edge["carbon"]
        traffic = edge["traffic"]
        weather = edge["weather"]

        # update totals
        self.total_fuel += fuel
        self.total_carbon += carbon
        self.time_taken += edge["distance"] * traffic * weather

        # ✅ IMPROVED REWARD (balanced)
        reward = -(0.7 * fuel + 0.3 * carbon)

        # bonus for staying on time
        if self.time_taken <= 120:
            reward += 5

        done = False
        if self.time_taken > 120:
            reward -= 15  # softened penalty
            self.on_time = False
            done = True

        self.current_node = action
        return self.current_node, reward, done, {}

    def close(self):
        self.conn.close()