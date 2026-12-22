import socket
import json
import time
import math
import random

UDP_IP = "127.0.0.1" # Sending to localhost for testing
UDP_PORT = 8080

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

print(f"Blasting mock UDP data to {UDP_IP}:{UDP_PORT}...")

yaw = 0.0
step_counter = 0

while True:
    # 1. Simulate 50Hz IMU Data (Every 0.02 seconds)
    # Simulate a step impact (spike in accel_m) every ~1 second
    step_counter += 1
    if step_counter % 50 == 0:
        # Step impact: sudden spike above gravity (9.81)
        accel_m = random.uniform(2.5, 4.0) 
    else:
        # Baseline walking noise
        accel_m = random.uniform(0.1, 0.5)
    
    # Slight drift in yaw
    yaw += random.uniform(-0.05, 0.05) 
    
    imu_payload = {
        "accel_m": accel_m,
        "yaw": yaw
    }
    sock.sendto(json.dumps(imu_payload).encode('utf-8'), (UDP_IP, UDP_PORT))

    # 2. Simulate 10Hz BLE Data (Every 5th IMU packet)
    if step_counter % 5 == 0:
        # Simulating passing near beacon_1
        ble_payload = {
            "ble": {
                "id": "beacon_1",
                "dist": random.uniform(140.0, 160.0), # 150cm away +/- noise
                "rssi_var": random.uniform(1.0, 3.0)  # Variance for your Bayesian shield
            }
        }
        sock.sendto(json.dumps(ble_payload).encode('utf-8'), (UDP_IP, UDP_PORT))

    time.sleep(0.02) # Enforce 50Hz loop