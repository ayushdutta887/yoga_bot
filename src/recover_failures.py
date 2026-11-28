import os, random
import cv2
import numpy as np
import mediapipe as mp
import pandas as pd
from tqdm import tqdm

from extract_landmarks import parse_labels, build_row

mp_pose = mp.solutions.pose
ATTEMPTS = [("low_conf", 0.3, 0.0), ("padded", 0.3, 0.3)]  # (name, threshold, pad fraction)

paths = pd.read_csv(os.path.join("outputs", "failed_images.csv"))["path"].tolist()
print(f"Retrying {len(paths)} failed images...")


def tile(img, s=240):
    h, w = img.shape[:2]
    k = s / max(h, w)
    small = cv2.resize(img, (max(1, int(w * k)), max(1, int(h * k))))
    canvas = np.zeros((s, s, 3), np.uint8)
    canvas[:small.shape[0], :small.shape[1]] = small
    return canvas


# Contact sheet of random failures, so we can see why they fail
tiles = [tile(im) for im in (cv2.imread(p) for p in random.Random(1).sample(paths, 12)) if im is not None]
while len(tiles) < 12:
    tiles.append(np.zeros((240, 240, 3), np.uint8))
sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)])
cv2.imwrite(os.path.join("outputs", "failed_sample.jpg"), sheet)


def run_attempt(pose, img, pad_frac):
    h, w = img.shape[:2]
    pad = int(pad_frac * max(h, w))
    work = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0)) if pad else img
    res = pose.process(cv2.cvtColor(work, cv2.COLOR_BGR2RGB))
    if not res.pose_landmarks:
        return None
    if pad:  # map coordinates back to the original image
        Hp, Wp = work.shape[:2]
        for lm in res.pose_landmarks.landmark:
            lm.x = (lm.x * Wp - pad) / w
            lm.y = (lm.y * Hp - pad) / h
    return res


remaining, recovered = paths, []
for name, conf, pad_frac in ATTEMPTS:
    still = []
    with mp_pose.Pose(static_image_mode=True, model_complexity=2,
                      min_detection_confidence=conf) as pose:
        for p in tqdm(remaining, desc=name):
            img = cv2.imread(p)
            res = run_attempt(pose, img, pad_frac) if img is not None else None
            if res is None:
                still.append(p)
                continue
            h, w = img.shape[:2]
            row = build_row(parse_labels(p), res, w, h)
            row["detect_method"] = name
            recovered.append(row)
    print(f"{name}: recovered {len(remaining) - len(still)} of {len(remaining)}")
    remaining = still

base = pd.read_csv(os.path.join("outputs", "landmarks.csv"))
base["detect_method"] = "default"
merged = pd.concat([base, pd.DataFrame(recovered)], ignore_index=True)
merged.to_csv(os.path.join("outputs", "landmarks_all.csv"), index=False)
pd.DataFrame({"path": remaining}).to_csv(os.path.join("outputs", "failed_final.csv"), index=False)

total = len(merged) + len(remaining)
print(f"\nTotal usable: {len(merged)} / {total} ({len(merged) / total:.1%})")
fin = pd.Series([os.path.normpath(p).split(os.sep)[3] for p in remaining]).value_counts()
det = merged["asana"].value_counts()
print((100 * fin / (fin + det)).round(1).dropna().sort_values(ascending=False).rename("still failing %"))