# Indoor Localization Server

A small Python prototype for indoor localization experiments using smartphone sensor data. The project combines pedestrian dead reckoning (PDR), BLE beacon updates, and a particle filter to estimate a person's position on a simple indoor map.

## What this project includes

- UDP ingestion of phone sensor payloads (accelerometer/gyroscope/BLE)
- Step detection and heading integration for PDR
- Particle-filter-based position estimation
- A simple T-junction occupancy grid with A* pathfinding
- Log/replay utilities for debugging and repeatable tests

## Requirements

- Python 3.9+ (recommended)
- Dependencies from `requirements.txt`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick start

Run the main localization demo (UDP listener + particle filter + visualization):

```bash
python engine.py
```

Run the PDR-only demo (no BLE updates):

```bash
python pdr_only.py
```

Replay a recorded walk log to localhost UDP (`127.0.0.1:8080`):

```bash
python replay.py logs/walk_<timestamp>.jsonl
```

Run the map/pathfinding visualization test:

```bash
python map_nav.py
```

Send mock UDP packets for local testing:

```bash
python mock_simulator.py
```

## File overview

| File | Purpose |
|---|---|
| `engine.py` | Main demo: receives UDP sensor/BLE data, runs the particle filter (PDR + BLE updates), and renders the estimated position with OpenCV. Also writes received UDP payloads to `logs/walk_<timestamp>.jsonl`. |
| `pdr_only.py` | PDR-only variant of the localization demo (step detection + yaw integration + particle filter) without BLE fusion. Useful for isolating motion-tracking behavior. |
| `map_nav.py` | Defines the indoor occupancy grid (T-junction), walkability checks, nearest-walkable lookup, A* pathfinding, and a simple OpenCV path visualization/test harness. |
| `metrics.py` | Provides `MetricsLogger`, a small CSV logger for recording localization outputs (`timestamp,x_cm,y_cm`) into `logs/run<timestamp>.csv`. |
| `replay.py` | Replays a recorded JSONL UDP log to `127.0.0.1:8080` using the original message timing. |
| `mock_simulator.py` | Generates synthetic IMU/BLE UDP packets for local testing without a phone. |
| `calibration_log.md` | Manual calibration notes (e.g., measured step distances/timestamps) used to tune PDR parameters. |
| `requirements.txt` | Python dependency list (`numpy`, `opencv-python`). |
| `AGENTS.md` | Working notes/conventions for coding agents making changes in this repository. |
| `logs/` | Runtime logs and recorded walk sessions (`walk_*.jsonl`) and metrics CSV files (`run*.csv`). |

## Metrics logger (`metrics.py`)

`MetricsLogger` creates the log directory if needed and writes a CSV file named `run<timestamp>.csv`.

Example:

```python
from metrics import MetricsLogger

logger = MetricsLogger(log_dir="logs")
logger.log(x_cm=123.4, y_cm=56.7)
logger.close()
```

CSV columns:

- `timestamp` (Unix timestamp from `time.time()`)
- `x_cm`
- `y_cm`

## Notes

- The current demos use a simplified map/corridor setup and hardcoded configuration values.
- OpenCV windows are used for visualization; press `ESC` (or any key in some scripts) to close.
- UDP port defaults to `8080` in the demos.
