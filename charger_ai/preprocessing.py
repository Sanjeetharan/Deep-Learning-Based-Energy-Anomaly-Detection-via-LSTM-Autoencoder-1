import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

from config import ARTIFACT_DIR, SCALER_FILE, SEQ_LEN

os.makedirs(ARTIFACT_DIR, exist_ok=True)


# --------------------------------------------------
# Load CSV data
# --------------------------------------------------
def load_from_csv(path, timestamp_col="timestamp"):
    df = pd.read_csv(path)

    df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")
    df = df.dropna(subset=[timestamp_col])

    df = df.sort_values(timestamp_col).reset_index(drop=True)
    return df


# --------------------------------------------------
# Load SQLite data
# NOTE: This function ONLY loads raw data.
# Sensor column selection & order is enforced elsewhere.
# --------------------------------------------------
def load_from_sqlite(db_path, table, timestamp_col="timestamp"):
    import sqlite3

    conn = sqlite3.connect(db_path)
    df = pd.read_sql(
        f"SELECT * FROM {table} ORDER BY {timestamp_col}",
        conn
    )
    conn.close()

    df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")
    df = df.dropna(subset=[timestamp_col]).reset_index(drop=True)

    return df


# --------------------------------------------------
# Create sliding windows
# --------------------------------------------------
def create_windows(values, seq_len=SEQ_LEN):
    """
    values: ndarray of shape (N, n_features)
    returns: ndarray of shape (N - seq_len, seq_len, n_features)
    """
    if len(values) <= seq_len:
        return np.empty((0, seq_len, values.shape[1]))

    X = []
    for i in range(len(values) - seq_len):
        X.append(values[i : i + seq_len])

    return np.array(X, dtype=np.float32)


# --------------------------------------------------
# Scaler utilities
# --------------------------------------------------
def fit_scaler(train_values):
    """
    Fit scaler on TRAINING DATA ONLY
    """
    scaler = StandardScaler()
    scaled = scaler.fit_transform(train_values)

    joblib.dump(scaler, SCALER_FILE)
    return scaler, scaled


def load_scaler():
    return joblib.load(SCALER_FILE)
