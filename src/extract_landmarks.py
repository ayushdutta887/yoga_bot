import os, re, random, argparse
import cv2
import mediapipe as mp
import pandas as pd
from tqdm import tqdm

ROOT = os.path.join("data", "raw", "Images")
OUT_CSV = os.path.join("outputs", "landmarks.csv")
FAIL_CSV = os.path.join("outputs", "failed_images.csv")

mp_pose = mp.solutions.pose
LM_NAMES = [l.name.lower() for l in mp_pose.PoseLandmark]

ALIASES = {"leg": "legs", "legs": "legs", "hand": "hand", "hands": "hand",
           "palms": "hand", "knee": "knee", "knees": "knee", "neck": "neck",
           "head": "head", "ankle": "ankle", "back": "back", "standing": "standing"}


def normalize_errors(raw):
    raw = re.sub(r"\(.*?\)", "", raw).lower()
    tokens = [t.strip() for t in re.split(r"\band\b|,", raw)]
    return "|".join(sorted({ALIASES.get(t, t) for t in tokens if t}))


def parse_labels(path):
    parts = os.path.relpath(path, ROOT).split(os.sep)
    asana, side, step_folder = parts[0], parts[1], parts[2]
    is_correct = "right" in side.lower()
    m = re.search(r"steps?\s*(\d+)", step_folder, re.I)
    step = int(m.group(1)) if m else -1
    error_raw = "" if is_correct else re.split(r"\d+\s*-\s*", step_folder, maxsplit=1)[-1].strip()
    return {
        "asana": asana,
        "step": step,
        "is_correct": int(is_correct),
        "error_parts": "" if is_correct else normalize_errors(error_raw),
        "step_folder": step_folder,
        "filename": os.path.basename(path),
        "path": path,
    }


def build_row(meta, res, w, h):
    row = dict(meta)
    row["img_w"], row["img_h"] = w, h
    for name, lm in zip(LM_NAMES, res.pose_landmarks.landmark):
        row[f"{name}_x"], row[f"{name}_y"] = lm.x, lm.y
        row[f"{name}_z"], row[f"{name}_v"] = lm.z, lm.visibility
    for name, lm in zip(LM_NAMES, res.pose_world_landmarks.landmark):
        row[f"w_{name}_x"], row[f"w_{name}_y"], row[f"w_{name}_z"] = lm.x, lm.y, lm.z
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="test on a random sample")
    args = ap.parse_args()

    paths = [os.path.join(d, f) for d, _, fs in os.walk(ROOT)
             for f in fs if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    paths.sort()
    if args.limit:
        paths = random.Random(42).sample(paths, args.limit)
    print(f"Processing {len(paths)} images...")

    rows, failed = [], []
    with mp_pose.Pose(static_image_mode=True, model_complexity=1) as pose:
        for p in tqdm(paths):
            img = cv2.imread(p)
            if img is None:
                failed.append({"path": p, "reason": "unreadable"})
                continue
            h, w = img.shape[:2]
            res = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if not res.pose_landmarks:
                failed.append({"path": p, "reason": "no_person_detected"})
                continue
            rows.append(build_row(parse_labels(p), res, w, h))

    os.makedirs("outputs", exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    pd.DataFrame(failed).to_csv(FAIL_CSV, index=False)

    print(f"\nSaved {len(df)} rows to {OUT_CSV}")
    print(f"Detection rate: {len(df) / len(paths):.1%}  ({len(failed)} failed)")
    print("\nCorrect (1) vs wrong (0) per asana:")
    print(df.groupby(["asana", "is_correct"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()