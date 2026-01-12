import numpy as np

def classify_sensor_errors(errors, thresholds, sensor_names=None, dominance_ratio=1.3):
    """
    errors: np.ndarray of shape (n_features,)
    thresholds: np.ndarray of shape (n_features,)
    """

    # Defensive safety
    errors = np.nan_to_num(errors, nan=0.0, posinf=0.0, neginf=0.0)

    n = len(errors)
    sensor_names = sensor_names or [f"Sensor-{i}" for i in range(n)]

    results = []
    abnormal_indices = []

    # Per-sensor abnormality
    for i, name in enumerate(sensor_names):
        is_abnormal = errors[i] > thresholds[i]
        results.append((name, errors[i], is_abnormal))
        if is_abnormal:
            abnormal_indices.append(i)

    # -------------------------
    # Root cause determination
    # -------------------------
    if len(abnormal_indices) == 0:
        cause = None

    elif len(abnormal_indices) == 1:
        # Single abnormal sensor → check dominance (safe)
        idx = abnormal_indices[0]
        others = [errors[j] for j in range(n) if j != idx]

        if len(others) == 0 or errors[idx] > max(others) * dominance_ratio:
            cause = sensor_names[idx]
        else:
            cause = "SYSTEM OVERHEAT or MULTI-SENSOR EVENT"

    else:
        # Multiple sensors abnormal
        cause = "SYSTEM OVERHEAT or MULTI-SENSOR EVENT"

    return results, cause
