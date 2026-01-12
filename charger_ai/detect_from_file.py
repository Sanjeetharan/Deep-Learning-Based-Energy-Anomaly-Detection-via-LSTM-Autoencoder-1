import sys
import numpy as np
import torch
from collections import deque
import joblib
import pandas as pd

from config import (
    MODEL_FILE,
    SCALER_FILE,
    THRESH_FILE,
    SEQ_LEN,
    MIN_PERSISTENCE,
    DOMINANCE_RATIO,
    SENSOR_COLS,        # <-- FIXED sensor order from config.py
)
from preprocessing import load_from_csv, load_from_sqlite
from model import LSTMAutoencoder
from logic import classify_sensor_errors


# ------------------------------------------------------------
# Load trained model safely (CPU compatible)
# ------------------------------------------------------------
def load_model(n_features: int):
    model = LSTMAutoencoder(n_features=n_features)
    model.load_state_dict(
        torch.load(MODEL_FILE, map_location="cpu")
    )
    model.eval()
    return model


# ------------------------------------------------------------
# Main detection logic
# ------------------------------------------------------------
def run_detect(path_or_db, table=None, timestamp_col="timestamp"):
    # -------------------------------
    # Load data
    # -------------------------------
    if str(path_or_db).lower().endswith(".csv"):
        df = load_from_csv(path_or_db, timestamp_col)
    else:
        df = load_from_sqlite(path_or_db, table, timestamp_col)

    # -------------------------------
    # Enforce fixed sensor order
    # -------------------------------
    sensors = SENSOR_COLS
    print("Using sensors (fixed order):", sensors)

    # -------------------------------
    # NaN handling (MANDATORY)
    # -------------------------------
    df[sensors] = df[sensors].interpolate().bfill().ffill()
    values = df[sensors].values.astype(np.float32)

    # -------------------------------
    # Load scaler and scale data
    # -------------------------------
    scaler = joblib.load(SCALER_FILE)
    scaled = scaler.transform(values)

    # -------------------------------
    # Load model and thresholds
    # -------------------------------
    n_features = scaled.shape[1]
    model = load_model(n_features)
    thresholds = np.load(THRESH_FILE)

    # -------------------------------
    # Rolling window + persistence
    # -------------------------------
    history = deque(maxlen=SEQ_LEN)
    confirm = deque(maxlen=MIN_PERSISTENCE)

    for i in range(len(scaled)):
        history.append(scaled[i])

        if len(history) < SEQ_LEN:
            continue

        seq = np.array(history, dtype=np.float32)

        # ---------------------------
        # Model inference
        # ---------------------------
        with torch.no_grad():
            recon = model(
                torch.tensor(seq[np.newaxis, ...])
            ).numpy()[0]

        # Use LAST timestep only
        pred_last = recon[-1]
        actual_last = seq[-1]
        errors = np.abs(pred_last - actual_last)

        # ---------------------------
        # Classification
        # ---------------------------
        results, cause = classify_sensor_errors(
            errors,
            thresholds,
            sensor_names=sensors,
            dominance_ratio=DOMINANCE_RATIO,
        )

        abnormal = any(r[2] for r in results)

        if abnormal:
            confirm.append((df.iloc[i][timestamp_col], results, cause))

            if len(confirm) == MIN_PERSISTENCE:
                # Check if cause is consistent
                causes = [c for (_, _, c) in confirm if c is not None]
                if len(causes) == 0:
                    confirmed_cause = "UNCERTAIN"
                elif len(set(causes)) == 1:
                    confirmed_cause = causes[0]
                else:
                    confirmed_cause = "MULTI-SENSOR EVENT"

                ts, last_results, _ = confirm[-1]

                print("\n==============================")
                print(f"🚨 ANOMALY DETECTED at {ts}")
                print("==============================")

                for name, err, is_ab in last_results:
                    if is_ab:
                        print(f"{name}: ABNORMAL (error={err:.4f})")
                    else:
                        print(f"{name}: normal")

                print("Cause →", confirmed_cause)
                print("==============================\n")

                confirm.clear()
        else:
            confirm.clear()


# ------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(
            "Usage:\n"
            "  python detect_from_file.py path/to/data.csv\n"
            "  python detect_from_file.py path/to/data.db table_name"
        )
        sys.exit(1)

    path = sys.argv[1]
    table = sys.argv[2] if len(sys.argv) > 2 else None

    run_detect(path, table)
