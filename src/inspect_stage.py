import sys
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from extract_landmarks import LM_NAMES

asana, step = sys.argv[1], int(sys.argv[2])
df = pd.read_csv("outputs/landmarks_all.csv")
df = df[(df.asana == asana) & (df.step == step)]
CONNS = mp.solutions.pose.POSE_CONNECTIONS
S = 320


def tile(row):
    img = cv2.imread(row["path"])
    h, w = img.shape[:2]
    k = S / max(h, w)
    small = cv2.resize(img, (int(w * k), int(h * k)))
    sh, sw = small.shape[:2]
    pts = [(int(row[f"{n}_x"] * sw), int(row[f"{n}_y"] * sh)) for n in LM_NAMES]
    for a, b in CONNS:
        cv2.line(small, pts[a], pts[b], (0, 255, 0), 2)
    canvas = np.zeros((S + 18, S, 3), np.uint8)
    canvas[18:18 + sh, :sw] = small
    label = row["step_folder"].replace(asana + " ", "")[:42]
    cv2.putText(canvas, label, (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return canvas


correct = df[df.is_correct == 1].sample(min(4, (df.is_correct == 1).sum()), random_state=3)
wrong = df[df.is_correct == 0].groupby("step_folder").sample(1, random_state=3).head(4)


def row_of(frame):
    tiles = [tile(r) for _, r in frame.iterrows()]
    while len(tiles) < 4:
        tiles.append(np.zeros((S + 18, S, 3), np.uint8))
    return np.hstack(tiles)


out = f"outputs/stage_{asana}_{step}.jpg"
cv2.imwrite(out, np.vstack([row_of(correct), row_of(wrong)]))
print("saved", out, "| top row = correct, bottom row = wrong")