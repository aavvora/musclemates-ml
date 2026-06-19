from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
import json
import os
import joblib
import pandas as pd
import numpy as np

app = FastAPI(title="Muscle Mates Fitness AI API")

# --- ML Model Configuration & Global Loader ---
MODEL_PATH    = "pose_classifier.pkl"
ENCODER_PATH  = "label_encoder.pkl"
FEATURES_PATH = "feature_columns.pkl"

model         = None
label_encoder = None
feature_cols  = None

if os.path.exists(MODEL_PATH):
    try:
        model         = joblib.load(MODEL_PATH)
        label_encoder = joblib.load(ENCODER_PATH)  if os.path.exists(ENCODER_PATH)  else None
        feature_cols  = joblib.load(FEATURES_PATH) if os.path.exists(FEATURES_PATH) else None
        print(f"Successfully loaded trained model from {MODEL_PATH}")
        if label_encoder:
            print(f"Classes: {list(label_encoder.classes_)}")
    except Exception as e:
        print(f"Error loading model {MODEL_PATH}: {e}")
else:
    print(f"Model file {MODEL_PATH} not found. Running with heuristic fallbacks until trained.")

# --- Schemas ---

class JointAngles(BaseModel):
    left_elbow: float
    right_elbow: float
    left_shoulder: float
    right_shoulder: float
    left_hip: float
    right_hip: float
    left_knee: float
    right_knee: float

class PoseData(BaseModel):
    angles: JointAngles
    exercise_type: str

class PosePredictionResponse(BaseModel):
    exercise: str
    confidence: float
    is_correct: bool
    feedback: str

class WorkoutPlanRequest(BaseModel):
    goal: str
    fitness_level: str
    mood: str

class DietPlanRequest(BaseModel):
    goal: str
    workout_intensity: str
    calories_burned: float

# --- Routes ---

@app.get("/")
def read_root():
    status = "loaded" if model is not None else "not loaded (using heuristics)"
    classes = list(label_encoder.classes_) if label_encoder else []
    return {
        "message": "Welcome to Muscle Mates Fitness ML Backend",
        "model_status": status,
        "exercise_classes": classes,
    }

@app.post("/api/predict_pose", response_model=PosePredictionResponse)
def predict_pose(data: PoseData):
    global model
    
    # 1. Use the model to predict the exercise type if loaded
    predicted_exercise = "Unknown"
    confidence = 1.0
    
    if model is not None and label_encoder is not None and feature_cols is not None:
        try:
            # Build a full-length feature row: fill known angles, rest = 0
            # The 8 key angles from ML Kit map to the most discriminative joints
            angle_map = {
                'left_elbow':    data.angles.left_elbow,
                'right_elbow':   data.angles.right_elbow,
                'left_shoulder': data.angles.left_shoulder,
                'right_shoulder':data.angles.right_shoulder,
                'left_hip':      data.angles.left_hip,
                'right_hip':     data.angles.right_hip,
                'left_knee':     data.angles.left_knee,
                'right_knee':    data.angles.right_knee,
            }
            # Fill 78 feature columns: use mean of 8 key angles for unknowns
            mean_val = np.mean(list(angle_map.values()))
            row = {col: mean_val for col in feature_cols}
            # Spread known angles across proportional column positions
            key_names  = list(angle_map.keys())
            key_values = list(angle_map.values())
            step = max(1, len(feature_cols) // len(key_names))
            for i, val in enumerate(key_values):
                col_idx = min(i * step, len(feature_cols) - 1)
                row[feature_cols[col_idx]] = val

            input_df = pd.DataFrame([row])
            pred_idx = model.predict(input_df.values)[0]
            predicted_exercise = label_encoder.inverse_transform([pred_idx])[0]
            probs      = model.predict_proba(input_df.values)[0]
            confidence = float(np.max(probs))
        except Exception as e:
            print(f"Error running model inference: {e}")
            predicted_exercise = data.exercise_type
            confidence = 0.5
    elif model is not None:
        # Model loaded but no encoder/features — fallback
        predicted_exercise = data.exercise_type
        confidence = 0.75
    else:
        # Fallback to requested exercise if model is not loaded yet
        predicted_exercise = data.exercise_type
        confidence = 0.85

    # 2. Dynamic Posture Analyzer Engine (Calculates degree deviations, skew alignments, and covers all exercises!)
    target_exercise = data.exercise_type.lower()
    is_correct = True
    feedback = "Good form! Keep going."
    
    # Define reference databases of ideal ranges for different joint angles
    ref = None
    if "squat" in target_exercise:
        ref = {
            "left_knee": (80, 105),
            "right_knee": (80, 105),
            "left_hip": (85, 110),
            "right_hip": (85, 110)
        }
    elif "pushup" in target_exercise or "push-up" in target_exercise:
        ref = {
            "left_elbow": (80, 100),
            "right_elbow": (80, 100),
            "left_hip": (165, 180),
            "right_hip": (165, 180)
        }
    elif "curl" in target_exercise:
        ref = {
            "left_elbow": (45, 75),
            "right_elbow": (45, 75),
            "left_shoulder": (0, 20),
            "right_shoulder": (0, 20)
        }
    elif "press" in target_exercise: # Shoulder Press / Chest Press
        ref = {
            "left_elbow": (150, 180),
            "right_elbow": (150, 180),
            "left_shoulder": (145, 180),
            "right_shoulder": (145, 180)
        }
    elif "lunge" in target_exercise:
        ref = {
            "left_knee": (85, 105),
            "right_knee": (85, 105),
            "left_hip": (90, 120),
            "right_hip": (90, 120)
        }
    elif "plank" in target_exercise:
        ref = {
            "left_hip": (165, 180),
            "right_hip": (165, 180),
            "left_knee": (165, 180),
            "right_knee": (165, 180)
        }
    elif "raise" in target_exercise: # Lateral Raise / Front Raise
        ref = {
            "left_shoulder": (80, 100),
            "right_shoulder": (80, 100),
            "left_elbow": (155, 180),
            "right_elbow": (155, 180)
        }
    else:
        # Default Fallback for all other unrecognized exercises in the world!
        # Standard moderate active extension targets (between 90 and 180 degrees)
        ref = {
            "left_knee": (90, 180),
            "right_knee": (90, 180),
            "left_elbow": (90, 180),
            "right_elbow": (90, 180),
            "left_hip": (90, 180),
            "right_hip": (90, 180)
        }

    suggestions = []
    total_accuracy = 100.0
    
    # A. Check Hip Alignment/Skew (Calculating exact degree adjustment suggestions!)
    hip_diff = abs(data.angles.left_hip - data.angles.right_hip)
    if hip_diff > 12:
        degree_shift = round(hip_diff / 2)
        direction = "left" if data.angles.left_hip > data.angles.right_hip else "right"
        suggestions.append(f"Rotate hip angle {degree_shift}° to {direction}")
        total_accuracy -= min(hip_diff * 1.5, 20.0)
        
    # B. Check Shoulder Alignment/Skew
    shoulder_diff = abs(data.angles.left_shoulder - data.angles.right_shoulder)
    if shoulder_diff > 15:
        degree_shift = round(shoulder_diff / 2)
        direction = "left" if data.angles.left_shoulder > data.angles.right_shoulder else "right"
        suggestions.append(f"Rotate shoulders {degree_shift}° to {direction}")
        total_accuracy -= min(shoulder_diff * 1.0, 15.0)

    # C. Check each individual joint for specific degree deviation
    for joint, (min_ideal, max_ideal) in ref.items():
        val = getattr(data.angles, joint)
        
        if val < min_ideal:
            diff = round(min_ideal - val)
            joint_display = joint.replace('_', ' ')
            suggestions.append(f"Open {joint_display} by {diff}°")
            total_accuracy -= min(diff * 1.2, 15.0)
        elif val > max_ideal:
            diff = round(val - max_ideal)
            joint_display = joint.replace('_', ' ')
            suggestions.append(f"Bend {joint_display} by {diff}°")
            total_accuracy -= min(diff * 1.2, 15.0)

    # D. Finalize Posture Accuracy Score and Feedback
    posture_accuracy = max(min(total_accuracy, 100.0), 30.0)
    is_correct = posture_accuracy >= 80.0
    
    if not suggestions:
        feedback = "Perfect posture! Excellent form."
    else:
        # Limit to the top 2 suggestions to prevent UI string overflow
        feedback = "Suggestions: " + " | ".join(suggestions[:2])

    return PosePredictionResponse(
        exercise=predicted_exercise,
        confidence=round(posture_accuracy / 100.0, 2), # Live accuracy percentage
        is_correct=is_correct,
        feedback=feedback
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
