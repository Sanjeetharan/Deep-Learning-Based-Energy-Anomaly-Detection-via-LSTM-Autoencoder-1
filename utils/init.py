import pandas as pd

df = pd.read_csv("data/train_normal.csv")

df = df.rename(columns={
    "Timestamp": "timestamp",
    "Rectifier_1": "rectifier_1",
    "Rectifier_2": "rectifier_2",
    "Rectifier_3": "rectifier_3",
    "Rectifier_4": "rectifier_4",
    "Rectifier_5": "rectifier_5",
    "Rectifier_6": "rectifier_6",
    "Rectifier_7": "rectifier_7",
    "Rectifier_8": "rectifier_8",
    "Cabinet": "cabinet_temp",
})

df = df.drop(columns=["Car_ID"])

df.to_csv("data/train_normal_clean.csv", index=False)
print("Clean CSV saved")
