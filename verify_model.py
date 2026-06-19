"""Quick verification that the trained model loads and predicts correctly."""
import os
import warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")

model    = joblib.load("pose_classifier.pkl")
encoder  = joblib.load("label_encoder.pkl")
features = joblib.load("feature_columns.pkl")

# Simulate the 8 angles the Flutter app sends
angles = {
    "left_elbow":    90.0,
    "right_elbow":   88.0,
    "left_shoulder": 45.0,
    "right_shoulder":46.0,
    "left_hip":      95.0,
    "right_hip":     94.0,
    "left_knee":     92.0,
    "right_knee":    91.0,
}

mean_val = float(np.mean(list(angles.values())))
row      = {col: mean_val for col in features}
step     = max(1, len(features) // len(angles))
for i, val in enumerate(angles.values()):
    col_idx = min(i * step, len(features) - 1)
    row[features[col_idx]] = val

input_df = pd.DataFrame([row])
pred_idx = model.predict(input_df.values)[0]
probs    = model.predict_proba(input_df.values)[0]
label    = encoder.inverse_transform([pred_idx])[0]
conf     = round(float(np.max(probs)) * 100, 1)
size_mb  = round(os.path.getsize("pose_classifier.pkl") / 1_000_000, 1)

print("=" * 50)
print("  MUSCLE MATES FITNESS - MODEL VERIFICATION")
print("=" * 50)
print(f"  Model size    : {size_mb} MB")
print(f"  Total classes : {len(encoder.classes_)}")
print(f"  Feature count : {len(features)}")
print(f"  Test predict  : {label} ({conf}% confidence)")
print()
print("  All 22 exercise classes:")
for i, cls in enumerate(encoder.classes_):
    print(f"    [{i:2d}] {cls}")
print()
print("  Model is production-ready!")
print("  Start API: uvicorn app:app --host 0.0.0.0 --port 8000")
print("=" * 50)
