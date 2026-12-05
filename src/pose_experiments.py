import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

clean = pd.read_csv("outputs/clean_dataset.csv")
lm = pd.read_csv("outputs/landmarks_all.csv")
wcols = [c for c in lm.columns if c.startswith("w_")]
df = clean.merge(lm[["path"] + wcols], on="path", how="inner").reset_index(drop=True)
print(f"{len(df)} rows after merging with landmarks")

NOT_FEATURES = {"asana", "step", "is_correct", "error_parts", "step_folder", "filename", "path",
                "detect_method", "md5", "t", "date", "clip_id", "vis_mean"}
BASE = [c for c in clean.columns if c not in NOT_FEATURES]


def P(n):
    return df[[f"w_{n}_x", f"w_{n}_y", f"w_{n}_z"]].to_numpy()


def unit(v):
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


segs = {}
for s in ["left", "right"]:
    segs[f"{s}_upper_arm"] = (P(f"{s}_shoulder"), P(f"{s}_elbow"))
    segs[f"{s}_forearm"] = (P(f"{s}_elbow"), P(f"{s}_wrist"))
    segs[f"{s}_thigh"] = (P(f"{s}_hip"), P(f"{s}_knee"))
    segs[f"{s}_shin"] = (P(f"{s}_knee"), P(f"{s}_ankle"))
mid_sh = (P("left_shoulder") + P("right_shoulder")) / 2
mid_hp = (P("left_hip") + P("right_hip")) / 2
segs["trunk"] = (mid_hp, mid_sh)

seg = {}
for name, (a, b) in segs.items():
    u = unit(b - a)
    seg[f"{name}_vert"] = u[:, 1]          # up/down
    seg[f"{name}_horiz"] = np.abs(u[:, 0])  # sideways (sign removed)
    seg[f"{name}_depth"] = u[:, 2]         # toward/away from camera
SEG = pd.DataFrame(seg, index=df.index)


def symmetrize(X):
    out = X.copy()
    for c in [c for c in X.columns if c.startswith("left_")]:
        r = "right_" + c[len("left_"):]
        if r in X.columns:
            b = c[len("left_"):]
            out[f"{b}_mean"] = (X[c] + X[r]) / 2
            out[f"{b}_diff"] = (X[c] - X[r]).abs()
            out = out.drop(columns=[c, r])
    return out


configs = {
    "A  baseline": df[BASE],
    "B  + limb directions": pd.concat([df[BASE], SEG], axis=1),
    "C  side-invariant": symmetrize(df[BASE]),
    "D  side-invariant + limb directions": symmetrize(pd.concat([df[BASE], SEG], axis=1)),
}

y, groups = df["asana"].values, df["step_folder"].values


def evaluate(X, n_seeds=5):
    accs, f1s = [], []
    for seed in range(n_seeds):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                    random_state=seed, n_jobs=-1)
        pred = cross_val_predict(rf, X.values, y, cv=cv, groups=groups)
        accs.append(accuracy_score(y, pred))
        f1s.append(f1_score(y, pred, average="macro"))
    return np.mean(accs), np.std(accs), np.mean(f1s), np.std(f1s)


print(f"\n{'features':<38}{'#':>4}  {'accuracy':>16}  {'macro-F1':>16}")
for name, X in configs.items():
    a, sa, f, sf = evaluate(X)
    print(f"{name:<38}{X.shape[1]:>4}  {a:>8.3f} ± {sa:.3f}  {f:>8.3f} ± {sf:.3f}")