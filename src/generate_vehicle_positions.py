import json
import os
import random
import time
import math

# ===== City coordinates =====
CITY_COORDS = {
    "A": (17.3850, 78.4867),  # Hyderabad
    "B": (12.9716, 77.5946),  # Bangalore
    "C": (13.0827, 80.2707),  # Chennai
    "D": (19.0760, 72.8777),  # Mumbai
    "E": (28.7041, 77.1025),  # Delhi
}

NUM_VEHICLES = 3
OUTPUT_PATH = "results/live_vehicle_positions.json"

os.makedirs("results", exist_ok=True)

print("🚚 Realistic vehicle simulator started...")

# ================= VEHICLE STATE =================
vehicles = []
cities = list(CITY_COORDS.keys())

for vid in range(NUM_VEHICLES):
    start_city = random.choice(cities)
    end_city = random.choice([c for c in cities if c != start_city])

    lat1, lon1 = CITY_COORDS[start_city]
    lat2, lon2 = CITY_COORDS[end_city]

    vehicles.append({
        "vehicle_id": vid,
        "start": start_city,
        "end": end_city,
        "lat": lat1,
        "lon": lon1,
        "progress": 0.0,
        "lat1": lat1,
        "lon1": lon1,
        "lat2": lat2,
        "lon2": lon2,
    })

# ================= MAIN LOOP =================
while True:
    for v in vehicles:
        # move forward
        v["progress"] += 0.02  # speed control

        # if reached destination → pick new route
        if v["progress"] >= 1.0:
            start_city = v["end"]
            end_city = random.choice([c for c in cities if c != start_city])

            lat1, lon1 = CITY_COORDS[start_city]
            lat2, lon2 = CITY_COORDS[end_city]

            v.update({
                "start": start_city,
                "end": end_city,
                "lat1": lat1,
                "lon1": lon1,
                "lat2": lat2,
                "lon2": lon2,
                "progress": 0.0,
            })

        # interpolate position (smooth movement)
        v["lat"] = v["lat1"] + (v["lat2"] - v["lat1"]) * v["progress"]
        v["lon"] = v["lon1"] + (v["lon2"] - v["lon1"]) * v["progress"]

    # ===== atomic write =====
    temp_path = OUTPUT_PATH + ".tmp"
    with open(temp_path, "w") as f:
        json.dump({"vehicles": vehicles}, f)

    os.replace(temp_path, OUTPUT_PATH)

    time.sleep(1)  # smooth movement