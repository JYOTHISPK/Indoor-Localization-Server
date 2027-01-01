import socket
import json
import threading
import numpy as np
import cv2
import time
from collections import deque

# --- CONFIGURATION ---
UDP_IP = "0.0.0.0"
UDP_PORT = 8080
NUM_PARTICLES = 100
NOISE_STD_DEV = 3.0
MAP_WIDTH, MAP_HEIGHT = 840, 480  # cm

class ParticleFilter:
    def __init__(self, n_particles):
        self.n_particles = n_particles
        self.particles = np.empty((n_particles, 3))
        self.respawn()

    def respawn(self):
        self.particles[:, 0] = np.clip(10 + np.random.normal(0, 5, self.n_particles), 0, 420)
        self.particles[:, 1] = np.clip(60 + np.random.normal(0, 5, self.n_particles), 0, 120)
        self.particles[:, 2] = 0.0 + np.random.normal(0, 0.05, self.n_particles)
        self.weights = np.ones(self.n_particles) / self.n_particles

    def predict_pdr(self, step_length, yaw):
        noisy_step = step_length + np.random.normal(0, NOISE_STD_DEV, self.n_particles)
        noisy_yaw = yaw + np.random.normal(0, 0.1, self.n_particles)

        self.particles[:, 0] += noisy_step * np.cos(noisy_yaw)
        self.particles[:, 1] += noisy_step * np.sin(noisy_yaw)
        self.particles[:, 2] = noisy_yaw

    def apply_map_constraints(self):
        x = self.particles[:, 0]
        y = self.particles[:, 1]
        valid = (x >= 0) & (x <= 420) & (y >= 0) & (y <= 120)
        self.weights[~valid] = 0.0

        weight_sum = np.sum(self.weights)
        if weight_sum == 0.0:
            print("SWARM ANNIHILATION: Hit wall. Respawning at start...")
            self.respawn()
        else:
            self.weights /= weight_sum

    def systematic_resample(self):
        n_eff = 1.0 / np.sum(np.square(self.weights))
        if n_eff >= self.n_particles / 2.0:
            return

        positions = (np.random.random() + np.arange(self.n_particles)) / self.n_particles
        cumulative_sum = np.cumsum(self.weights)
        cumulative_sum[-1] = 1.0
        indices = np.searchsorted(cumulative_sum, positions)

        self.particles = self.particles[indices]
        self.weights.fill(1.0 / self.n_particles)

    def get_centroid(self):
        return np.average(self.particles[:, :2], weights=self.weights, axis=0)


sensor_data = {"accel": deque(maxlen=50), "yaw": 0.0}
data_lock = threading.Lock()

def udp_listener():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_IP, UDP_PORT))
    print(f"PDR-Only Listener running on UDP {UDP_IP}:{UDP_PORT}...")

    last_gyro_ts = None
    current_yaw = 0.0

    while True:
        data, _ = sock.recvfrom(2048)
        try:
            payload = json.loads(data.decode("utf-8"))
            msg_type = payload.get("type")

            with data_lock:
                if msg_type == "android.sensor.accelerometer":
                    x, y, z = payload["values"]
                    accel_m = (x**2 + y**2 + z**2) ** 0.5 - 9.81
                    sensor_data["accel"].append(accel_m)

                elif msg_type == "android.sensor.gyroscope":
                    ts = payload["timestamp"]
                    if last_gyro_ts is not None:
                        dt = (ts - last_gyro_ts) / 1e9
                        z_rad_sec = payload["values"][2]
                        current_yaw += z_rad_sec * dt
                        sensor_data["yaw"] = current_yaw
                    last_gyro_ts = ts
        except Exception:
            pass

threading.Thread(target=udp_listener, daemon=True).start()


def main():
    pf = ParticleFilter(NUM_PARTICLES)
    canvas = np.zeros((MAP_HEIGHT, MAP_WIDTH, 3), dtype=np.uint8)

    last_step_time = time.time()
    STEP_COOLDOWN = 0.4
    WEINBERG_K_CALIBRATED = 20.0
    STEP_THRESHOLD = 2.0

    while True:
        with data_lock:
            if len(sensor_data["accel"]) >= 25:
                accel_window = np.array(sensor_data["accel"])
                a_max, a_min = np.max(accel_window), np.min(accel_window)
                current_time = time.time()

                if (a_max - a_min > STEP_THRESHOLD) and (current_time - last_step_time > STEP_COOLDOWN):
                    step_len = WEINBERG_K_CALIBRATED * np.power(a_max - a_min, 0.25)
                    yaw = sensor_data["yaw"]

                    pf.predict_pdr(step_len, yaw)
                    c = pf.get_centroid()
                    print(f"STEP: {step_len:.1f} cm | Yaw: {np.degrees(yaw):.1f}° | POS: ({c[0]:.1f}, {c[1]:.1f})")

                    last_step_time = current_time
                    sensor_data["accel"].clear()

        pf.apply_map_constraints()
        pf.systematic_resample()

        # Render
        canvas.fill(0)
        cv2.rectangle(canvas, (0, MAP_HEIGHT - 120), (420, MAP_HEIGHT), (50, 50, 50), -1)

        for p in pf.particles:
            cv2.circle(canvas, (int(p[0]), MAP_HEIGHT - int(p[1])), 2, (0, 0, 255), -1)

        centroid = pf.get_centroid()
        cv2.circle(canvas, (int(centroid[0]), MAP_HEIGHT - int(centroid[1])), 5, (0, 255, 0), -1)

        cv2.imshow("PDR Only Test", canvas)
        if cv2.waitKey(20) & 0xFF == 27:  # ESC to quit
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()