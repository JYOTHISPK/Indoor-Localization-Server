import csv
import os
import time


class MetricsLogger:
    """Logs localization estimates to a CSV file for later analysis."""

    def __init__(self, log_dir="logs"):
        self.log_dir = log_dir
        self._file = None
        self._writer = None
        self.filepath = None

        os.makedirs(self.log_dir, exist_ok=True)

        timestamp = int(time.time())
        self.filepath = os.path.join(self.log_dir, f"run{timestamp}.csv")

        self._file = open(self.filepath, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["timestamp", "x_cm", "y_cm"])
        self._file.flush()

    def log(self, x_cm, y_cm):
        """Append a timestamped position sample."""
        if self._file is None or self._file.closed:
            raise ValueError("MetricsLogger is closed.")

        self._writer.writerow([time.time(), x_cm, y_cm])

    def close(self):
        """Flush and close the log file cleanly."""
        if self._file is None:
            return

        if not self._file.closed:
            self._file.flush()
            self._file.close()

        self._file = None
        self._writer = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
