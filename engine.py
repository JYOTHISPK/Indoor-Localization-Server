import socket
import json
import threading
import numpy as np
import cv2
import time
import os
from collections import deque
from map_nav import OCCUPANCY_GRID, CELL_SIZE_CM, is_walkable, get_path
from metrics import MetricsLogger

# --- CONFIGURATION ---
UDP_IP = "0.0.0.0"
UDP_PORT = 8080
NUM_PARTICLES = 100
NOISE_STD_DEV = 3.0 # Motion noise
MAP_WIDTH, MAP_HEIGHT = 840, 480 # cm
#STEP_THRESHOLD = 1.5

# iBeacon known locations (x, y) in cm
BEACONS = {
    "beacon_1": np.array([0, 60]),
    "beacon_2": np.array([420, 60]),
    #"beacon_3": np.array([50, 200]),
    #"beacon_4": np.array([350, 200])
}

# --- BLE CALIBRATION & BUFFERS ---
TX_POWER = -58.0  # Replace with your measured RSSI at exactly 100cm (1m)
PATH_LOSS_N = 2.5 # Indoor hallway decay factor (2.0 to 3.0)

rssi_buffers = {
    "beacon_1": deque(maxlen=4),
    "beacon_2": deque(maxlen=4)
}

HAND_HEIGHT_CM = 105.0  # Your walking hand height off the floor

def rssi_to_cm(rssi):
    """Convert raw BLE RSSI (dBm) to 2D horizontal distance in cm."""
    dist_3d_cm = (10.0 ** ((TX_POWER - rssi) / (10.0 * PATH_LOSS_N))) * 100.0
    if dist_3d_cm <= HAND_HEIGHT_CM:
        return 0.0
    return float(np.sqrt(dist_3d_cm**2 - HAND_HEIGHT_CM**2))

class ParticleFilter:
    def __init__(self, n_particles):
        self.n_particles = n_particles
        self.particles = np.empty((n_particles, 3))
        
        self.particles[:, 0] = np.clip(10 + np.random.normal(0, 5, n_particles), 0, 420)
        self.particles[:, 1] = np.clip(60 + np.random.normal(0, 5, n_particles), 0, 120)
        self.particles[:, 2] = 0.0 + np.random.normal(0, 0.05, n_particles)
        
        self.weights = np.ones(n_particles) / n_particles
        self.last_valid_centroid = np.array([10.0, 60.0])
        self.last_yaw = 0.0

    def predict_pdr(self, step_length, yaw):
        """Move particles with Weinberg PDR + wall sliding + T-junction snapping."""
        old_x = self.particles[:, 0].copy()
        old_y = self.particles[:, 1].copy()

        noisy_step = step_length + np.random.normal(0, NOISE_STD_DEV, self.n_particles)
        noisy_yaw = yaw + np.random.normal(0, 0.1, self.n_particles)

        dx = noisy_step * np.cos(noisy_yaw)
        dy = noisy_step * np.sin(noisy_yaw)

        new_x = old_x + dx
        new_y = old_y + dy

        valid = is_walkable(new_x, new_y)
        hit = ~valid

        if np.any(hit):
            # 1. T-Junction Snap: near junction, pushing North into the horizontal wall
            near_junc = hit & (old_x >= 260) & (old_x <= 540) & (old_y <= 125) & (dy > 0)
            if np.any(near_junc):
                snapped_x = np.clip(420.0 + np.random.normal(0, 15, np.sum(near_junc)), 370, 470)
                snapped_y = np.clip(new_y[near_junc], 125, 475)
                new_x[near_junc] = snapped_x
                new_y[near_junc] = snapped_y
                hit = ~is_walkable(new_x, new_y)

            # 2. Wall Sliding: try moving along X only, then Y only, else stay at wall
            if np.any(hit):
                slide_x = hit & is_walkable(new_x, old_y)
                new_y[slide_x] = old_y[slide_x]

                still_hit = hit & ~slide_x
                slide_y = still_hit & is_walkable(old_x, new_y)
                new_x[slide_y] = old_x[slide_y]

                stuck = still_hit & ~slide_y
                new_x[stuck] = old_x[stuck]
                new_y[stuck] = old_y[stuck]

        self.particles[:, 0] = new_x
        self.particles[:, 1] = new_y
        self.particles[:, 2] = noisy_yaw
        self.last_yaw = yaw

    def apply_map_constraints(self):
        """Enforce T-junction walls with local respawn + junction corner-snapping."""
        valid = is_walkable(self.particles[:, 0], self.particles[:, 1])
        self.weights[~valid] = 0.0

        weight_sum = np.sum(self.weights)
        if weight_sum == 0.0:
            lx, ly = self.last_valid_centroid
            yaw_deg = np.degrees(self.last_yaw) % 360

            if (260 <= lx <= 540) and (ly <= 125) and (45 <= yaw_deg <= 135):
                print(f"JUNCTION SNAP from ({lx:.1f}, {ly:.1f}) -> (420, 140)")
                rx, ry = 420.0, 140.0
            else:
                print(f"WALL HIT: Respawning locally near ({lx:.1f}, {ly:.1f}) | Yaw: {yaw_deg:.1f}°")
                rx, ry = lx, ly

            self.particles[:, 0] = rx + np.random.normal(0, 15, self.n_particles)
            self.particles[:, 1] = ry + np.random.normal(0, 15, self.n_particles)
            self.particles[:, 2] = self.last_yaw + np.random.normal(0, 0.1, self.n_particles)

            valid_respawn = is_walkable(self.particles[:, 0], self.particles[:, 1])
            if not np.any(valid_respawn):
                self.particles[:, 0] = rx
                self.particles[:, 1] = ry
            else:
                self.particles[~valid_respawn] = self.particles[valid_respawn][0]

            self.weights.fill(1.0 / self.n_particles)
        else:
            self.weights /= weight_sum
            self.last_valid_centroid = self.get_centroid()  # <-- Without this, it always respawns at (10, 60)

    def update_weights_ble(self, beacon_id, measured_dist, rssi_variance):
        """Bayesian Fusion with Dynamic Variance Shield."""
        if beacon_id not in BEACONS: return
        
        beacon_loc = BEACONS[beacon_id]
        
        # Vectorized Euclidean distance from all particles to the beacon
        particle_dists = np.linalg.norm(self.particles[:, :2] - beacon_loc, axis=1)
        
        # Dynamic Variance: Higher RSSI variance = wider Gaussian (less trust in this reading)
        # Prevent division by zero with a minimum floor variance
        # Minimum 40cm uncertainty floor; scales up to ~150cm+ when RSSI is noisy
        dynamic_sigma = max(40.0, np.sqrt(rssi_variance) * 25.0) 

        # Proximity Checkpoint: strong close-range signal snaps lagging/overshooting swarm
        if measured_dist < 80.0:
            print(f">>> BLE CHECKPOINT [{beacon_id}] ({measured_dist:.1f} cm)")
            dynamic_sigma = 25.0
            # Gently pull 20% of the distance toward the checkpoint beacon
            self.particles[:, :2] += 0.2 * (beacon_loc - self.particles[:, :2])
        
        # Gaussian PDF for weight update
        likelihood = (1.0 / (np.sqrt(2.0 * np.pi) * dynamic_sigma)) * \
                     np.exp(-((particle_dists - measured_dist)**2) / (2 * dynamic_sigma**2))
                     
        self.weights *= likelihood
        self.weights += 1.e-300 # Avoid absolute zero div error
        self.weights /= np.sum(self.weights) # Normalize

    def systematic_resample(self):
        """Strict C-level Systematic Resampling. O(N) complexity."""
        # Calculate Effective Sample Size (N_eff)
        n_eff = 1.0 / np.sum(np.square(self.weights))
        if n_eff >= self.n_particles / 2.0:
            return # Don't resample if swarm is healthy

        # Vectorized Systematic Resampling
        positions = (np.random.random() + np.arange(self.n_particles)) / self.n_particles
        cumulative_sum = np.cumsum(self.weights)
        cumulative_sum[-1] = 1.0  # Prevent float precision IndexError
        indices = np.searchsorted(cumulative_sum, positions)
        
        # Reassign particles and reset weights
        self.particles = self.particles[indices]
        self.weights.fill(1.0 / self.n_particles)

    def get_centroid(self):
        return np.average(self.particles[:, :2], weights=self.weights, axis=0)


# Shared buffers for async thread communication
# Shared buffers for async thread communication
sensor_data = {"accel": deque(maxlen=50), "yaw": 0.0, "ble": []}
data_lock = threading.Lock()

def udp_listener():

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_IP, UDP_PORT))
    print(f"Listening on UDP {UDP_IP}:{UDP_PORT}...")
    
    last_gyro_ts = None
    current_yaw = 0.0 # We must manually integrate heading now

    os.makedirs("logs", exist_ok=True)
    log_file = open(f"logs/walk_{int(time.time())}.jsonl", "a", buffering=1)
    
    while True:
        data, _ = sock.recvfrom(2048)
        raw_str = data.decode('utf-8', errors='ignore')
        log_file.write(json.dumps({"t": time.time(), "raw": raw_str}) + "\n")
        try:
            payload = json.loads(data.decode('utf-8'))
            msg_type = payload.get("type")
            
            with data_lock:
                if msg_type == "android.sensor.accelerometer":
                    x, y, z = payload["values"]
                    # Calculate magnitude and strip gravity (9.81)
                    accel_m = (x**2 + y**2 + z**2)**0.5 - 9.81
                    sensor_data["accel"].append(accel_m)
                    
                elif msg_type == "android.sensor.gyroscope":
                    ts = payload["timestamp"]
                    if last_gyro_ts is not None:
                        dt = (ts - last_gyro_ts) / 1e9
                        z_rad_sec = payload["values"][2]
                        # Guard against UDP lag spikes + tiny noise floor only
                        if 0 < dt < 0.1 and abs(z_rad_sec) > 0.015:
                            current_yaw += z_rad_sec * dt
                            sensor_data["yaw"] = current_yaw
                    last_gyro_ts = ts
                    
                # We need to catch the BLE data when your teammate turns it on
                elif msg_type == "ble":
                    beacon_id = f"beacon_{payload['minor']}"
                    if beacon_id in BEACONS:
                        rssi = float(payload["rssi"])
                        rssi_buffers[beacon_id].append(rssi)
                        rssi_var = float(np.var(rssi_buffers[beacon_id])) if len(rssi_buffers[beacon_id]) >= 2 else 4.0
                        smooth_rssi = float(np.median(rssi_buffers[beacon_id]))
                        dist_cm = rssi_to_cm(smooth_rssi)
                        print(f"BLE [{beacon_id}] RSSI: {rssi} dBm -> {dist_cm:.1f} cm (var: {rssi_var:.1f})")
                        sensor_data["ble"].append({
                            "id": beacon_id,
                            "dist": dist_cm,
                            "rssi_var": rssi_var
                        })
                    
        except Exception:
            pass # Silently drop malformed network noise

# Start background listener
threading.Thread(target=udp_listener, daemon=True).start()


def main():
    pf = ParticleFilter(NUM_PARTICLES)
    GOAL_XY = (420, 420)
    active_path = get_path(pf.get_centroid(), GOAL_XY)
    canvas = np.zeros((MAP_HEIGHT, MAP_WIDTH, 3), dtype=np.uint8)
    
    # --- NEW: Step Cooldown State ---
    last_step_time = time.time()
    STEP_COOLDOWN = 0.4 # Force 400ms wait between steps
    WEINBERG_K_CALIBRATED = 25.0 # Dropped from 55.0 to stop the massive jumps
    STEP_THRESHOLD = 2.2 # Increased to ignore hand jitter

    with MetricsLogger() as logger:
        while True:
            with data_lock:
                # 1. Step Detection with Cooldown
                if len(sensor_data["accel"]) >= 25: 
                    accel_window = np.array(sensor_data["accel"])
                    a_max, a_min = np.max(accel_window), np.min(accel_window)
                    
                    current_time = time.time()
                    
                    # Check threshold AND ensure 400ms has passed since the last step
                    if (a_max - a_min > STEP_THRESHOLD) and (np.std(accel_window) > 0.4) and (current_time - last_step_time > STEP_COOLDOWN): 
                        # Calculate distance
                        step_len = WEINBERG_K_CALIBRATED * np.power(a_max - a_min, 0.25)
                        step_len = float(np.clip(step_len, 28.0, 65.0))
                        yaw = sensor_data["yaw"]
                        
                        # Move Swarm
                        pf.predict_pdr(step_len, yaw)
                        c = pf.get_centroid()
                        logger.log(c[0], c[1])
                        print(f"STEP: {step_len:.1f} cm | Yaw: {np.degrees(yaw):.1f}° | FUSED: ({c[0]:.1f}, {c[1]:.1f})")
                        
                        # Reset triggers
                        last_step_time = current_time
                        sensor_data["accel"].clear() 

                # 2. BLE Update (Ready for when you turn it on)
                while sensor_data["ble"]:
                    b_data = sensor_data["ble"].pop(0)
                    pf.update_weights_ble(b_data["id"], b_data["dist"], b_data["rssi_var"])
                
            # 3. Constrain & Resample
            pf.apply_map_constraints()
            pf.systematic_resample()
            
            # 4. UI Rendering (OpenCV)
            
            # Draw Test Corridor (Gray)
            # Draw T-junction walkable corridors from OCCUPANCY_GRID (Gray)
            grid_img = np.flipud(OCCUPANCY_GRID * 50)
            grid_bgr = cv2.cvtColor(grid_img, cv2.COLOR_GRAY2BGR)
            canvas = cv2.resize(grid_bgr, (MAP_WIDTH, MAP_HEIGHT), interpolation=cv2.INTER_NEAREST)

            # Draw A* Path (Yellow) & Goal (Magenta)
            if active_path:
                pts = np.array([[int(x), MAP_HEIGHT - int(y)] for x, y in active_path], dtype=np.int32)
                cv2.polylines(canvas, [pts], False, (0, 255, 255), 2)
            cv2.circle(canvas, (int(GOAL_XY[0]), MAP_HEIGHT - int(GOAL_XY[1])), 7, (255, 0, 255), -1)
            
            # Draw Beacons (Blue)
            cv2.circle(canvas, (0, MAP_HEIGHT - 60), 6, (255, 0, 0), -1)   # B1
            cv2.circle(canvas, (420, MAP_HEIGHT - 60), 6, (255, 0, 0), -1) # B2
            
            # Draw Particles (Red)
            for p in pf.particles:
                cv2.circle(canvas, (int(p[0]), MAP_HEIGHT - int(p[1])), 2, (0, 0, 255), -1)
                
            # Draw Centroid (Green)
            centroid = pf.get_centroid()
            cv2.circle(canvas, (int(centroid[0]), MAP_HEIGHT - int(centroid[1])), 5, (0, 255, 0), -1)
            
            cv2.imshow("T-Junction Navigation POC", canvas)
            if cv2.waitKey(20) & 0xFF == 27: # ESC to quit
                break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()