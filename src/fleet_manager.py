from environment import DeliveryEnvironment


class FleetManager:
    def __init__(self, num_vehicles=3):
        self.num_vehicles = num_vehicles
        self.vehicles = [DeliveryEnvironment() for _ in range(num_vehicles)]

    def reset(self):
        states = []
        for env in self.vehicles:
            states.append(env.reset())
        return states

    def step_vehicle(self, vehicle_idx, action):
        env = self.vehicles[vehicle_idx]
        return env.step(action)

    def get_possible_actions(self, vehicle_idx):
        return self.vehicles[vehicle_idx].get_possible_actions()

    # ================= FLEET METRICS =================
    def get_fleet_metrics(self):
        total_fuel = 0
        total_carbon = 0
        on_time_count = 0

        for env in self.vehicles:
            total_fuel += env.total_fuel
            total_carbon += env.total_carbon
            if env.on_time:
                on_time_count += 1

        on_time_rate = (on_time_count / self.num_vehicles) * 100

        return {
            "fleet_fuel": total_fuel,
            "fleet_carbon": total_carbon,
            "fleet_on_time": on_time_rate,
        }

    def close(self):
        for env in self.vehicles:
            env.close()