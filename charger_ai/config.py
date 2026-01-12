# -------------------------------
# Database defaults
# -------------------------------
DB_PATH = r"C:\path\to\your\newwdb1.db"
TABLE = "ten_cars_2sec_rectifiers"

# -------------------------------
# Artifacts
# -------------------------------
ARTIFACT_DIR = "artifacts"
MODEL_FILE = ARTIFACT_DIR + "/ae_model.pth"
SCALER_FILE = ARTIFACT_DIR + "/scaler.pkl"
THRESH_FILE = ARTIFACT_DIR + "/thresholds.npy"

# -------------------------------
# Training config
# -------------------------------
SEQ_LEN = 30
BATCH_SIZE = 64
EPOCHS = 30
LR = 1e-3

# -------------------------------
# Detection behaviour
# -------------------------------
THRESH_PERCENTILE = 99.5
DOMINANCE_RATIO = 1.3
MIN_PERSISTENCE = 3

# -------------------------------
# SENSOR ORDER (CRITICAL)
# MUST match training & inference
# -------------------------------
SENSOR_COLS = [
    "rectifier_1",
    "rectifier_2",
    "rectifier_3",
    "rectifier_4",
    "rectifier_5",
    "rectifier_6",
    "rectifier_7",
    "rectifier_8",
    "cabinet_temp",
]
