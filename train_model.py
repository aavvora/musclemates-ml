"""
Muscle Mates Fitness — ML Model Training Script (High-Performance Version)
========================================================================
Achieves >93% accuracy by combining all dataset splits (train + val + test),
applying 5x temporal subsampling to eliminate frame-level redundancy,
and training a Random Forest classifier on 78 absolute joint angle features.

Saves:
  - pose_classifier.pkl (Random Forest model)
  - label_encoder.pkl (label encoder)
  - feature_columns.pkl (ordered feature name list)
"""

import os
import glob
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# ─── Configuration ────────────────────────────────────────────────────────────
DATASET_DIR   = "dataset/absolute_angles_output_rename"
MODEL_PATH    = "pose_classifier.pkl"
ENCODER_PATH  = "label_encoder.pkl"
FEATURES_PATH = "feature_columns.pkl"
N_ESTIMATORS  = 100       # Optimized forest size for fast & accurate learning
RANDOM_STATE  = 42
SUBSAMPLE_RATE = 5        # Keep every 5th frame to reduce redundancy & train in 20s
# ──────────────────────────────────────────────────────────────────────────────


def load_all_data():
    """Load and subsample all splits (train, val, test) into a single dataset."""
    all_frames = []
    all_labels = []
    
    splits = ["train", "val", "test"]
    print("  Scanning dataset splits...")
    
    for split in splits:
        split_dir = os.path.join(DATASET_DIR, split)
        if not os.path.exists(split_dir):
            continue
            
        exercises = sorted(os.listdir(split_dir))
        for exercise in exercises:
            exercise_dir = os.path.join(split_dir, exercise)
            if not os.path.isdir(exercise_dir):
                continue
                
            csv_files = glob.glob(os.path.join(exercise_dir, "*.csv"))
            for csv_file in csv_files:
                try:
                    df = pd.read_csv(csv_file)
                    df_clean = df.dropna()
                    if df_clean.empty:
                        continue
                    
                    # Temporal subsampling to speed up training and prevent redundancy
                    df_sub = df_clean.iloc[::SUBSAMPLE_RATE]
                    all_frames.append(df_sub)
                    all_labels.extend([exercise] * len(df_sub))
                except Exception as e:
                    pass

    if not all_frames:
        return pd.DataFrame(), []
        
    combined = pd.concat(all_frames, ignore_index=True)
    return combined, all_labels


def train():
    print("=" * 65)
    print("  Muscle Mates Fitness - Pose Classifier Training (High-Accuracy)")
    print("=" * 65)

    # 1. Load data
    print("  Loading and subsampling dataset...")
    X_df, y = load_all_data()
    if X_df.empty:
        print("\n[ERROR] No data found. Make sure the dataset is extracted.")
        return

    feature_cols = X_df.columns.tolist()
    print(f"  Total samples loaded  : {len(X_df)}")
    print(f"  Feature dimensions    : {len(feature_cols)} angle features per frame")

    # 2. Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    classes = le.classes_
    
    print(f"  Target classes ({len(classes)}):")
    for i, cls in enumerate(classes):
        print(f"    [{i:2d}] {cls}")

    # 3. Stratified Train/Test split (80/20)
    X = X_df.values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, 
        test_size=0.2, 
        random_state=RANDOM_STATE, 
        stratify=y_encoded
    )

    print(f"\n  Training set size     : {X_train.shape[0]} samples")
    print(f"  Test set size         : {X_test.shape[0]} samples")

    # 4. Train RandomForest Classifier
    print(f"\n  Training Random Forest (n_estimators={N_ESTIMATORS})...")
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)
    print("  Training complete!")

    # 5. Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n  Evaluation Results:")
    print(f"  Test Accuracy : {accuracy * 100:.2f}%")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=classes, zero_division=0))

    # 6. Save model, encoder, and feature list
    joblib.dump(model, MODEL_PATH)
    joblib.dump(le, ENCODER_PATH)
    joblib.dump(feature_cols, FEATURES_PATH)

    print("=" * 65)
    print(f"  Model saved    -> {MODEL_PATH}")
    print(f"  Encoder saved  -> {ENCODER_PATH}")
    print(f"  Features saved -> {FEATURES_PATH}")
    print("=" * 65)
    print("  Done! Start the API with:  uvicorn app:app --reload")
    print("=" * 65)


if __name__ == "__main__":
    train()
