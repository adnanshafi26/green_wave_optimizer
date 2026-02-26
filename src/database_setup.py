import sqlite3

# Create connection
conn = sqlite3.connect("database.db")
cursor = conn.cursor()

# Create routes table
cursor.execute("""
CREATE TABLE IF NOT EXISTS routes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT,
    destination TEXT,
    distance REAL,
    traffic_level REAL,
    weather_factor REAL,
    fuel_cost REAL,
    carbon_emission REAL
)
""")

conn.commit()
conn.close()

print("Database and table created successfully!")