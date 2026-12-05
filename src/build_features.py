import numpy as np
import pandas as pd

df = pd.read_csv("outputs/landmarks_all.csv")
META = ["asana", "step", "is_correct", "error_parts", "step_folder",
        "filename", "path", "detect_method"]


def P(name):
    return df[[f"w_{name}_x", f"w_{name}_y", f"w_{name}_z"]].to_numpy()


def angle(a, b, c):  # angle at point b, in degrees
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def dist(a, b):
    return np.linalg.norm(a - b, axis=1)


def tilt(v):  # angle between a vector and the vertical axis
    cos = v[:, 1] / (np.linalg.norm(v, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


f = {}
for side in ["left", "right"]:
    sh, el, wr = P(f"{side}_shoulder"), P(f"{side}_elbow"), P(f"{side}_wrist")
    hp, kn, an = P(f"{side}_hip"), P(f"{side}_knee"), P(f"{side}_ankle")
    ft, ear = P(f"{side}_foot_index"), P(f"{side}_ear")
    f[f"{side}_elbow"] = angle(sh, el, wr)
    f[f"{side}_shoulder"] = angle(hp, sh, el)
    f[f"{side}_hip"] = angle(sh, hp, kn)
    f[f"{side}_knee"] = angle(hp, kn, an)
    f[f"{side}_ankle"] = angle(kn, an, ft)
    f[f"{side}_neck"] = angle(ear, sh, hp)

lsh, rsh = P("left_shoulder"), P("right_shoulder")
lhp, rhp = P("left_hip"), P("right_hip")
mid_sh, mid_hp = (lsh + rsh) / 2, (lhp + rhp) / 2
torso = dist(mid_sh, mid_hp) + 1e-9

f["trunk_tilt"] = tilt(mid_sh - mid_hp)
f["shoulder_line_tilt"] = tilt(rsh - lsh)
f["hip_line_tilt"] = tilt(rhp - lhp)
f["head_trunk"] = angle(P("nose"), mid_sh, mid_hp)

for name, a, b in [("wrist", "left_wrist", "right_wrist"), ("elbow", "left_elbow", "right_elbow"),
                   ("knee", "left_knee", "right_knee"), ("ankle", "left_ankle", "right_ankle")]:
    f[f"{name}_dist"] = dist(P(a), P(b)) / torso
f["left_wrist_hip"] = dist(P("left_wrist"), lhp) / torso
f["right_wrist_hip"] = dist(P("right_wrist"), rhp) / torso

key = ["left_shoulder", "right_shoulder", "left_hip", "right_hip",
       "left_knee", "right_knee", "left_ankle", "right_ankle"]
f["vis_mean"] = df[[f"{k}_v" for k in key]].mean(axis=1).to_numpy()

feat = pd.DataFrame(f)
out = pd.concat([df[META].reset_index(drop=True), feat], axis=1)
out.to_csv("outputs/features.csv", index=False)
FEATS = list(feat.columns)
print(f"Saved {len(out)} rows, {len(FEATS)} features. NaNs: {int(feat.isna().sum().sum())}")

# Sanity check: which features separate correct from wrong, per asana?
print("\nTop 3 features separating correct vs wrong (effect size):")
for asana, g in out.groupby("asana"):
    c, w = g[g.is_correct == 1][FEATS], g[g.is_correct == 0][FEATS]
    d = ((c.mean() - w.mean()) / (g[FEATS].std() + 1e-9)).abs().sort_values(ascending=False).head(3)
    print(f"  {asana}: {({k: round(float(v), 2) for k, v in d.items()})}")

print("\nSample filenames:")
print(out.groupby("step_folder")["filename"].apply(lambda s: list(s.head(3))).head(6).to_string())