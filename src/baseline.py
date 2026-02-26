import sqlite3
import networkx as nx
import random


class ShortestPathBaseline:
    def __init__(self, db_path="database.db"):
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        self.graph = nx.DiGraph()
        self._build_graph()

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
                weight=dist,
                fuel=fuel,
                carbon=carbon,
                traffic=traffic,
                weather=weather,
            )

    def run_episode(self, max_time=120):
        nodes = list(self.graph.nodes)
        if len(nodes) < 2:
            return 0, 0, True

        source = random.choice(nodes)
        target = random.choice(nodes)

        if source == target:
            return 0, 0, True

        try:
            path = nx.shortest_path(self.graph, source, target, weight="weight")
        except nx.NetworkXNoPath:
            return 0, 0, False

        total_fuel = 0
        total_carbon = 0
        time_taken = 0

        for i in range(len(path) - 1):
            edge = self.graph[path[i]][path[i + 1]]

            total_fuel += edge["fuel"]
            total_carbon += edge["carbon"]
            time_taken += edge["weight"] * edge["traffic"] * edge["weather"]

        on_time = time_taken <= max_time
        return total_fuel, total_carbon, on_time

    def close(self):
        self.conn.close()