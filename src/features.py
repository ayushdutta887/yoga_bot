import numpy as np
import pandas as pd


def _P(df, name):
    return df[[f"w_{name}_x", f"w_{name}_y", f"w_{name}_z"]].to_numpy()


def _unit(v):
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


def _angle(a, b, c):  # angle at b, degrees
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _dist(a, b):
    return np.linalg.norm(a - b, axis=1)


def _tilt(v):  # angle between a vector and the vertical axis
    cos = v[:, 1] / (np.linalg.norm(v, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def compute_features(df):
    """df needs the w_<landmark>_x/y/z columns (MediaPipe world landmarks)."""
    P = lambda n: _P(df, n)
    f = {}
    for s in ["left", "right"]:
        sh, el, wr = P(f"{s}_shoulder"), P(f"{s}_elbow"), P(f"{s}_wrist")
        hp, kn, an = P(f"{s}_hip"), P(f"{s}_knee"), P(f"{s}_ankle")
        ft, ear = P(f"{s}_foot_index"), P(f"{s}_ear")
        f[f"{s}_elbow"] = _angle(sh, el, wr)
        f[f"{s}_shoulder"] = _angle(hp, sh, el)
        f[f"{s}_hip"] = _angle(sh, hp, kn)
        f[f"{s}_knee"] = _angle(hp, kn, an)
        f[f"{s}_ankle"] = _angle(kn, an, ft)
        f[f"{s}_neck"] = _angle(ear, sh, hp)

    lsh, rsh, lhp, rhp = P("left_shoulder"), P("right_shoulder"), P("left_hip"), P("right_hip")
    mid_sh, mid_hp = (lsh + rsh) / 2, (lhp + rhp) / 2
    torso = _dist(mid_sh, mid_hp) + 1e-9
    f["trunk_tilt"] = _tilt(mid_sh - mid_hp)
    f["shoulder_line_tilt"] = _tilt(rsh - lsh)
    f["hip_line_tilt"] = _tilt(rhp - lhp)
    f["head_trunk"] = _angle(P("nose"), mid_sh, mid_hp)
    for name in ["wrist", "elbow", "knee", "ankle"]:
        f[f"{name}_dist"] = _dist(P(f"left_{name}"), P(f"right_{name}")) / torso
    f["left_wrist_hip"] = _dist(P("left_wrist"), lhp) / torso
    f["right_wrist_hip"] = _dist(P("right_wrist"), rhp) / torso

    segs = {"trunk": (mid_hp, mid_sh)}
    for s in ["left", "right"]:
        segs[f"{s}_upper_arm"] = (P(f"{s}_shoulder"), P(f"{s}_elbow"))
        segs[f"{s}_forearm"] = (P(f"{s}_elbow"), P(f"{s}_wrist"))
        segs[f"{s}_thigh"] = (P(f"{s}_hip"), P(f"{s}_knee"))
        segs[f"{s}_shin"] = (P(f"{s}_knee"), P(f"{s}_ankle"))
    for name, (a, b) in segs.items():
        u = _unit(b - a)
        f[f"{name}_vert"] = u[:, 1]
        f[f"{name}_horiz"] = np.abs(u[:, 0])
        f[f"{name}_depth"] = u[:, 2]
    return pd.DataFrame(f, index=df.index)