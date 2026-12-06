"""
Yoga pose detection demo (asana classification only).

Usage (run from the yoga-project folder, with yoga-env activated):
    python src/demo.py --image "path\\to\\photo.jpg"
    python src/demo.py --webcam

Pipeline: image/frame -> MediaPipe world landmarks -> features.compute_features
          -> models/pose_rf.joblib -> predicted asana + confidence.
"""
import argparse
import collections
import sys
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import compute_features  # same code used for training

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "pose_rf.joblib"
OUT_PATH = ROOT / "outputs" / "demo_result.jpg"

# MediaPipe's 33 landmarks in order; matches the w_<name>_x/y/z columns used in training
LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer", "left_ear", "right_ear",
    "mouth_left", "mouth_right", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_pinky", "right_pinky", "left_index", "right_index",
    "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
]

CONF_THRESHOLD = 0.50   # below this the webcam shows "unsure"
SMOOTH_FRAMES = 10      # webcam: average predictions over the last N frames

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils


def load_model():
    obj = joblib.load(MODEL_PATH)
    print("Loaded object of type:", type(obj))
    cols = None
    if isinstance(obj, dict):
        print("Dict keys:", list(obj.keys()))
        model = obj.get("model") or obj.get("clf") or obj.get("pipeline")
        cols = obj.get("features") or obj.get("feature_names") or obj.get("columns")
        if model is None:
            sys.exit("Saved file is a dict but I can't find the model key (see keys above).")
    else:
        model = obj
    if cols is None and hasattr(model, "feature_names_in_"):
        cols = list(model.feature_names_in_)
    return model, cols


def world_to_df(world_landmarks):
    row = {}
    for name, lm in zip(LANDMARK_NAMES, world_landmarks.landmark):
        row[f"w_{name}_x"] = lm.x
        row[f"w_{name}_y"] = lm.y
        row[f"w_{name}_z"] = lm.z
    return pd.DataFrame([row])


def predict_proba(model, cols, world_landmarks):
    X = compute_features(world_to_df(world_landmarks))
    if cols is not None:
        X = X[cols]
    n_expected = getattr(model, "n_features_in_", X.shape[1])
    if X.shape[1] != n_expected:
        sys.exit(f"Feature mismatch: model expects {n_expected}, got {X.shape[1]}. "
                 "Check which columns build_features.py / the training script used.")
    return model.predict_proba(X)[0]


def draw_overlay(frame, lines, color=(0, 255, 0)):
    y = 30
    for text in lines:
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        y += 32


def top_lines(classes, proba, k=2):
    order = np.argsort(proba)[::-1][:k]
    return [f"{classes[i]}: {proba[i] * 100:.0f}%" for i in order]


def run_image(path, model, cols):
    frame = cv2.imread(str(path))
    if frame is None:
        sys.exit(f"Could not read image: {path}")
    with mp_pose.Pose(static_image_mode=True, model_complexity=2) as pose:
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if res.pose_world_landmarks is None:
        draw_overlay(frame, ["No person detected"], (0, 0, 255))
    else:
        mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        proba = predict_proba(model, cols, res.pose_world_landmarks)
        lines = top_lines(model.classes_, proba)
        print("Prediction:", lines)
        draw_overlay(frame, lines)
    OUT_PATH.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(OUT_PATH), frame)
    print("Saved:", OUT_PATH)
    cv2.imshow("Yoga pose detection", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam(model, cols):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Could not open webcam (try index 1 in VideoCapture).")
    history = collections.deque(maxlen=SMOOTH_FRAMES)
    # NOTE: frames are NOT mirrored before processing, because flipping would
    # swap left/right and the model was trained on unflipped images.
    with mp_pose.Pose(static_image_mode=False, model_complexity=1,
                      min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks is None:
                history.clear()
                draw_overlay(frame, ["No person detected"], (0, 0, 255))
            else:
                mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                history.append(predict_proba(model, cols, res.pose_world_landmarks))
                avg = np.mean(history, axis=0)
                best = int(np.argmax(avg))
                if avg[best] < CONF_THRESHOLD:
                    draw_overlay(frame, ["Unsure"], (0, 200, 255))
                else:
                    draw_overlay(frame, top_lines(model.classes_, avg))
            cv2.imshow("Yoga pose detection (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="path to an image")
    ap.add_argument("--webcam", action="store_true", help="use webcam")
    args = ap.parse_args()
    model, cols = load_model()
    print("Classes:", list(model.classes_))
    if args.image:
        run_image(args.image, model, cols)
    elif args.webcam:
        run_webcam(model, cols)
    else:
        ap.print_help()