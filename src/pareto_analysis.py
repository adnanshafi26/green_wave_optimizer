import sqlite3
import networkx as nx
import matplotlib.pyplot as plt
import random


def build_graph(db_path="database.db"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT source, destination, distance,
               fuel_cost, carbon_emission,
               traffic_level, weather_factor
        FROM routes
    """)

    G = nx.DiGraph()

    for src, dst, dist, fuel, carbon, traffic, weather in cursor.fetchall():
        G.add_edge(
            src,
            dst,
            distance=dist,
            fuel=fuel,
            carbon=carbon,
            traffic=traffic,
            weather=weather,
        )

    conn.close()
    return G


def simulate_routes(G, simulations=200):
    fuel_list = []
    time_list = []

    nodes = list(G.nodes)

    for _ in range(simulations):
        if len(nodes) < 2:
            break

        source = random.choice(nodes)
        target = random.choice(nodes)

        if source == target:
            continue

        try:
            path = nx.shortest_path(G, source, target, weight="distance")
        except nx.NetworkXNoPath:
            continue

        total_fuel = 0
        total_time = 0

        for i in range(len(path) - 1):
            edge = G[path[i]][path[i + 1]]
            total_fuel += edge["fuel"]
            total_time += edge["distance"] * edge["traffic"] * edge["weather"]

        fuel_list.append(total_fuel)
        time_list.append(total_time)

    return fuel_list, time_list


def plot_pareto(fuel, time):
    plt.figure()
    plt.scatter(time, fuel)
    plt.title("Pareto Frontier: Fuel vs Delivery Time")
    plt.xlabel("Delivery Time")
    plt.ylabel("Fuel Consumption")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    G = build_graph()
    fuel, time = simulate_routes(G)
    plot_pareto(fuel, time)