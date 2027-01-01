# Agent Notes

This repository is a small indoor localization prototype (sensor ingestion + particle filter + map/navigation utilities). These notes help coding agents work safely in the codebase.

## Project context

- **Language/runtime:** Python 3 (scripts, no package build)
- **Primary domain:** Pedestrian dead reckoning (PDR) + BLE-assisted particle filtering on a 2D indoor map
- **Key libraries:** `numpy`, `opencv-python` (`cv2`), standard library (`socket`, `json`, `threading`, `time`, `csv`, etc.)
- **Map units:** centimeters (cm)
- **Coordinate convention (rendering):** map logic uses origin at bottom-left; OpenCV drawing flips Y when rendering.

## How to run (common)

- Install deps: `pip install -r requirements.txt`
- Main fusion demo (UDP listener + particle filter + BLE): `python engine.py`
- PDR-only demo: `python pdr_only.py`
- Map/A* visualization test: `python map_nav.py`
- Replay recorded UDP log: `python replay.py logs/<file>.jsonl`
- Mock UDP simulator: `python mock_simulator.py`

> Some scripts open OpenCV windows and/or bind UDP port `8080`.

## Codebase conventions

- Keep scripts simple and runnable directly (`python <file>.py`).
- Preserve existing naming/style in each file (this repo mixes small utilities and demo scripts).
- Prefer small, focused changes; avoid refactors unless requested.
- Use centimeters for positions/distances unless a file clearly uses another unit.
- When adding logs/artifacts, write under `logs/` and keep formats easy to inspect (`.csv`, `.jsonl`).

## Data/log formats

- UDP replay logs (`logs/walk_*.jsonl`): one JSON object per line with keys like `t` and `raw` (raw UDP payload string).
- Metrics logs (`logs/run*.csv`): CSV with header `timestamp,x_cm,y_cm`.

## Editing guidance

- Do not delete or overwrite existing log files unless explicitly asked.
- There may be unrelated local changes in the working tree; do not revert them.
- If you add a new module, update `README.md` with a short description of what the file does.
- If behavior changes, prefer adding a small usage note over large documentation.

## Quick validation checklist

- `python -m py_compile *.py` (syntax check)
- For `metrics.py` changes, do a tiny local smoke test that creates a logger, logs one row, and closes cleanly.
