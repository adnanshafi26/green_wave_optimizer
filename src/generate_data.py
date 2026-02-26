import sqlite3
import random

conn = sqlite3.connect("database.db")
cursor = conn.cursor()

cities = ["A", "B", "C", "D", "E"]

for _ in range(200):
    source = random.choice(cities)
    destination = random.choice(cities)

    if source == destination:
        continue

    distance = random.uniform(5, 50)
    traffic = random.uniform(0.5, 1.5)
    weather = random.uniform(0.7, 1.3)

    fuel_cost = distance * traffic * 0.2
    carbon = distance * 0.15

    cursor.execute("""
        INSERT INTO routes
        (source, destination, distance, traffic_level,
         weather_factor, fuel_cost, carbon_emission)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (source, destination, distance, traffic,
          weather, fuel_cost, carbon))

conn.commit()
conn.close()

print("Dummy data inserted!")