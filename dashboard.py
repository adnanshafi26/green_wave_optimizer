import streamlit as st
import json
import os
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from streamlit_autorefresh import st_autorefresh

# ================= ABSOLUTE PATH FIX =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
LIVE_REWARD_PATH = os.path.join(RESULTS_DIR, "live_rewards.json")
LIVE_VEHICLE_PATH = os.path.join(RESULTS_DIR, "live_vehicle_positions.json")

st.set_page_config(
    page_title="Green Wave Supply Chain Optimizer",
    layout="wide"
)

st.title("🌱 Green Wave Supply Chain Optimizer")
st.subheader("Multi-Objective RL vs Shortest Path")

# ================= SIDEBAR =================
st.sidebar.header("⚙️ Controls")
show_data = st.sidebar.checkbox("Show Routes Table", value=True)
show_pareto = st.sidebar.checkbox("Enable Pareto Analysis", value=True)

# ================= LOAD MAIN METRICS =================
metrics_path = os.path.join(RESULTS_DIR, "metrics.json")

if not os.path.exists(metrics_path):
    st.error("❌ Metrics file not found. Run compare_models.py first.")
    st.stop()

with open(metrics_path, "r") as f:
    data = json.load(f)

# ================= KPI SECTION =================
st.header("📊 Key Performance Indicators")

col1, col2, col3 = st.columns(3)
col1.metric("Fuel Reduction", f"{data['fuel_reduction']:.2f}%")
col2.metric("Carbon Reduction", f"{data['carbon_reduction']:.2f}%")
col3.metric("RL On-Time Rate", f"{data['rl_on_time']:.2f}%")

st.divider()

# ================= 🚚 FLEET METRICS =================
fleet_path = os.path.join(RESULTS_DIR, "fleet_metrics.json")

if os.path.exists(fleet_path):
    st.header("🚚 Fleet Performance")

    with open(fleet_path, "r") as f:
        fleet_data = json.load(f)

    c1, c2, c3 = st.columns(3)
    c1.metric("Fleet Total Fuel", f"{fleet_data['fleet_total_fuel']:.2f}")
    c2.metric("Fleet Total Carbon", f"{fleet_data['fleet_total_carbon']:.2f}")
    c3.metric("Fleet On-Time %", f"{fleet_data['fleet_on_time_rate']:.2f}%")

    st.metric("Fleet Avg Reward", f"{fleet_data['fleet_avg_reward']:.2f}")

st.divider()

# ================= BAR COMPARISON (COMPACT) =================
st.header("📈 RL vs Shortest Path Comparison")

labels = ["Fuel", "Carbon", "On-Time %"]

rl_values = [
    data["rl_avg_fuel"],
    data["rl_avg_carbon"],
    data["rl_on_time"],
]

baseline_values = [
    data["baseline_avg_fuel"],
    data["baseline_avg_carbon"],
    data["baseline_on_time"],
]

fig, ax = plt.subplots(figsize=(5, 3))

x = range(len(labels))
ax.bar(x, rl_values, label="RL Agent")
ax.bar(x, baseline_values, alpha=0.6, label="Shortest Path")

ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.set_title("Performance Comparison")
ax.legend()

plt.tight_layout()
st.pyplot(fig)

st.divider()

# ================= DATABASE VIEW =================
if show_data:
    st.header("🗄️ Routes Database")

    try:
        conn = sqlite3.connect("database.db")
        df = pd.read_sql_query("SELECT * FROM routes LIMIT 500", conn)
        conn.close()
        st.dataframe(df, use_container_width=True)
    except Exception as e:
        st.error(f"Database error: {e}")

st.divider()

# ================= PARETO VIEW =================
if show_pareto:
    st.header("🌐 Pareto Trade-off View")

    if st.button("Generate Pareto Plot"):
        import networkx as nx
        import random

        conn = sqlite3.connect("database.db")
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

        fuel_list = []
        time_list = []
        nodes = list(G.nodes)

        for _ in range(200):
            if len(nodes) < 2:
                break

            s = random.choice(nodes)
            t = random.choice(nodes)

            if s == t:
                continue

            try:
                path = nx.shortest_path(G, s, t, weight="distance")
            except nx.NetworkXNoPath:
                continue

            tf, tt = 0, 0
            for i in range(len(path) - 1):
                edge = G[path[i]][path[i + 1]]
                tf += edge["fuel"]
                tt += edge["distance"] * edge["traffic"] * edge["weather"]

            fuel_list.append(tf)
            time_list.append(tt)

        fig2, ax2 = plt.subplots(figsize=(5, 3))
        ax2.scatter(time_list, fuel_list)
        ax2.set_title("Pareto Frontier")
        ax2.set_xlabel("Delivery Time")
        ax2.set_ylabel("Fuel Consumption")
        ax2.grid(True)

        plt.tight_layout()
        st.pyplot(fig2)

# ================= LIVE TRAINING MONITOR =================
st.divider()
st.header("🎬 Live Training Monitor")

auto_live = st.checkbox("🔄 Enable Live Training Monitor")

if auto_live:
    st_autorefresh(interval=2000, key="live_refresh")

    if not os.path.exists(LIVE_REWARD_PATH):
        st.warning("Live training file not found. Run training.")
    else:
        try:
            with open(LIVE_REWARD_PATH, "r") as f:
                data_live = json.load(f)

            rewards_live = data_live.get("rewards", [])

            if rewards_live:
                window = 20
                arr = np.array(rewards_live)

                if len(arr) >= window:
                    smooth = np.convolve(
                        arr,
                        np.ones(window) / window,
                        mode="valid"
                    )
                else:
                    smooth = arr

                fig_live, ax_live = plt.subplots(figsize=(5, 3))
                ax_live.plot(arr, alpha=0.25, label="Raw")
                ax_live.plot(range(len(smooth)), smooth, linewidth=2, label="Smoothed")
                ax_live.set_title("Live DQN Training")
                ax_live.set_xlabel("Episode")
                ax_live.set_ylabel("Reward")
                ax_live.legend()
                ax_live.grid(True)

                plt.tight_layout()
                st.pyplot(fig_live)

        except Exception:
            st.warning("Waiting for training data...")

# ================= LIVE FLEET MAP =================
st.divider()
st.header("🌍 Live Fleet Map")

auto_map = st.checkbox("🚚 Enable Live Fleet Map")

if auto_map:
    from streamlit_folium import st_folium
    import folium

    st_autorefresh(interval=2000, key="map_refresh")

    if not os.path.exists(LIVE_VEHICLE_PATH):
        st.warning("Vehicle position file not found. Start simulator.")
    else:
        try:
            with open(LIVE_VEHICLE_PATH, "r") as f:
                vehicle_data = json.load(f)

            vehicles = vehicle_data.get("vehicles", [])

            if vehicles:
                m = folium.Map(location=[20.5937, 78.9629], zoom_start=4)

                for v in vehicles:
                    folium.Marker(
                        location=[v["lat"], v["lon"]],
                        popup=f"Vehicle {v['vehicle_id']} ({v['start']}→{v['end']})",
                        icon=folium.Icon(color="green", icon="truck", prefix="fa"),
                    ).add_to(m)

                st_folium(m, width=700, height=450)
            else:
                st.warning("Waiting for vehicle updates...")

        except Exception:
            st.warning("Waiting for vehicle updates...")

st.success("✅ Dashboard fully loaded!")
