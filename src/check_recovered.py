import random
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from extract_landmarks import LM_NAMES

df = pd.read_csv("outputs/landmarks_all.csv")
CONNS = mp.solutions.pose.POSE_CONNECTIONS


def overlay(row, s=300):
    img = cv2.imread(row["path"])
    h, w = img.shape[:2]
    k = s / max(h, w)
    small = cv2.resize(img, (int(w * k), int(h * k)))
    sh, sw = small.shape[:2]
    pts = [(int(row[f"{n}_x"] * sw), int(row[f"{n}_y"] * sh)) for n in LM_NAMES]
    for a, b in CONNS:
        cv2.line(small, pts[a], pts[b], (0, 255, 0), 2)
    for p in pts:
        cv2.circle(small, p, 3, (0, 0, 255), -1)
    canvas = np.zeros((s, s, 3), np.uint8)
    canvas[:sh, :sw] = small
    return canvas


for method in ["low_conf", "padded"]:
    rows = df[df["detect_method"] == method]
    sample = rows.sample(min(8, len(rows)), random_state=7)
    tiles = [overlay(r) for _, r in sample.iterrows()]
    while len(tiles) < 8:
        tiles.append(np.zeros((300, 300, 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    cv2.imwrite(f"outputs/check_{method}.jpg", sheet)
    print("saved", method)