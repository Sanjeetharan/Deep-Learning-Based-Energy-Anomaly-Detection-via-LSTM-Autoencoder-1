import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from config import (
    ARTIFACT_DIR,
    MODEL_FILE,
    THRESH_FILE,
    SEQ_LEN,
    EPOCHS,
    LR,
    BATCH_SIZE,
    THRESH_PERCENTILE,
    SENSOR_COLS,          # <-- FIXED ORDER
)
from preprocessing import load_from_csv, load_from_sqlite, fit_scaler, create_windows
from model import LSTMAutoencoder

import pandas as pd

os.makedirs(ARTIFACT_DIR, exist_ok=True)


# --------------------------------------------------
# Load training data (CSV or SQLite)
# --------------------------------------------------
def load_data_auto(path_or_db, table=None, timestamp_col="timestamp"):
    if str(path_or_db).lower().endswith(".csv"):
        return load_from_csv(path_or_db, timestamp_col)

    if str(path_or_db).lower().endswith((".db", ".sqlite")):
        if table is None:
            raise ValueError("SQLite training requires a table name.")
        return load_from_sqlite(path_or_db, table, timestamp_col)

    raise ValueError("Unsupported training data format.")


# --------------------------------------------------
# Main training pipeline
# --------------------------------------------------
def main(train_path, table=None):
    print("Loading training data...")
    df = load_data_auto(train_path, table)

    # -------------------------------
    # Enforce fixed sensor order
    # -------------------------------
    print("Using sensor columns:", SENSOR_COLS)

    missing = set(SENSOR_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required sensor columns: {missing}")

    # -------------------------------
    # NaN handling (MANDATORY)
    # -------------------------------
    df[SENSOR_COLS] = df[SENSOR_COLS].interpolate().bfill().ffill()

    X_raw = df[SENSOR_COLS].values.astype(np.float32)

    # -------------------------------
    # Scaling (fit on training only)
    # -------------------------------
    scaler, X_scaled = fit_scaler(X_raw)

    # -------------------------------
    # Sliding windows
    # -------------------------------
    X_seq = create_windows(X_scaled, seq_len=SEQ_LEN)
    print("Windowed data shape:", X_seq.shape)

    if X_seq.shape[0] == 0:
        raise RuntimeError(
            f"Not enough data to create windows. "
            f"Rows={len(df)}, SEQ_LEN={SEQ_LEN}"
        )

    # -------------------------------
    # DataLoader
    # -------------------------------
    dataset = TensorDataset(torch.tensor(X_seq, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # -------------------------------
    # Model
    # -------------------------------
    n_features = X_seq.shape[2]
    model = LSTMAutoencoder(n_features=n_features)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = torch.nn.MSELoss()

    # -------------------------------
    # Training loop
    # -------------------------------
    model.train()
    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        for (batch,) in loader:
            optimizer.zero_grad()
            recon = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch.size(0)

        avg_loss = total_loss / len(loader.dataset)
        print(f"Epoch {epoch}/{EPOCHS} | Loss: {avg_loss:.6f}")

    # -------------------------------
    # Save model
    # -------------------------------
    torch.save(model.state_dict(), MODEL_FILE)
    print("Saved model:", MODEL_FILE)

    # -------------------------------
    # Threshold calculation
    # -------------------------------
    model.eval()
    with torch.no_grad():
        recon = model(torch.tensor(X_seq, dtype=torch.float32)).numpy()

    last_pred = recon[:, -1, :]
    last_actual = X_seq[:, -1, :]
    errors = np.abs(last_pred - last_actual)

    thresholds = np.percentile(errors, THRESH_PERCENTILE, axis=0)
    np.save(THRESH_FILE, thresholds)

    print("Saved thresholds:", THRESH_FILE)
    print("Thresholds per sensor:", thresholds)
    print("Training complete.")


# --------------------------------------------------
# CLI
# --------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python train_autoencoder.py path/to/train.csv")
        print("  python train_autoencoder.py path/to/train.db table_name")
        sys.exit(1)

    train_path = sys.argv[1]
    table = sys.argv[2] if len(sys.argv) > 2 else None

    main(train_path, table)
