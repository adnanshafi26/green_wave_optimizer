import sqlite3
import networkx as nx
import plotly.graph_objects as go
import random

def build_graph(db_path="database.db"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT source, destination, distance,
               traffic_level, weather_factor
        FROM routes
    """)

    G = nx.DiGraph()

    for src, dst, dist, traffic, weather in cursor.fetchall():
        weight = dist * traffic * weather
        G.add_edge(src, dst, weight=weight)

    conn.close()
    return G


def plot_graph(G):
    pos = nx.spring_layout(G, seed=42)

    edge_x = []
    edge_y = []

    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1),
        hoverinfo='none',
        mode='lines'
    )

    node_x = []
    node_y = []

    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode='markers+text',
        text=list(G.nodes()),
        textposition="top center",
        hoverinfo='text',
        marker=dict(size=12)
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title="Delivery Network Graph",
        showlegend=False
    )

    fig.show()


if __name__ == "__main__":
    G = build_graph()
    plot_graph(G)