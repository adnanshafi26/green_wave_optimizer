# 🌱 Green Wave Supply Chain Optimizer

A Multi-Objective Reinforcement Learning system that optimizes delivery routes for **fuel efficiency, carbon reduction, and on-time performance**.

## 🚀 Key Features

* Deep Q-Learning route optimization
* Multi-objective cost (fuel + carbon + time)
* Fleet-level performance tracking
* Pareto trade-off analysis
* Live training monitor
* Real-time moving fleet map
* Interactive Streamlit dashboard

---

## 🧠 Business Impact

✔ Reduces operational fuel cost
✔ Improves ESG sustainability metrics
✔ Maintains high on-time delivery rate
✔ Demonstrates production-style ML monitoring

---

## 🛠 Tech Stack

* Python
* PyTorch (DQN)
* Streamlit
* NetworkX
* Folium
* SQLite

---

## ▶️ How to Run

### 1️⃣ Create environment

```bash
pip install -r requirements.txt
```

### 2️⃣ Start vehicle simulator

```bash
python src/generate_vehicle_positions.py
```

### 3️⃣ Start RL training

```bash
python src/train_dqn.py
```

### 4️⃣ Launch dashboard

```bash
streamlit run dashboard.py
```

---

## 📊 Dashboard Capabilities

* KPI monitoring
* RL vs Shortest Path comparison
* Fleet analytics
* Pareto frontier
* Live training curve
* Live vehicle movement

---

## 👤 Author

AI & Data Science Project – Green Logistics Optimization
