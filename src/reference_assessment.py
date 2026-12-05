import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from features import compute_features

ASANAS = ["Parvatasana", "Tadasana", "Marjariasana", "Anantasana", "Bhujangasana"]
GROUP_NAMES = ["arms", "legs", "head_neck", "trunk"]
PART2GROUP = {"hand": "arms", "legs": "legs", "knee": "legs", "ankle": "legs",
              "neck": "head_neck", "head": "head_neck", "back": "trunk"}
TOLERANCE = 0.3  # minimum allowed spread, as a fraction of the feature's overall spread


def group_of(feat):
    if any(k in feat for k in ["wrist", "elbow", "forearm", "upper_arm"]) or feat.endswith("_shoulder"):
        return "arms"
    if "neck" in feat or "head" in feat:
        return "head_neck"
    if feat.startswith("trunk") or "line_tilt" in feat:
        return "trunk"
    return "legs"


clean = pd.read_csv("outputs/clean_dataset.csv", parse_dates=["t"])
lm = pd.read_csv("outputs/landmarks_all.csv")
wcols = [c for c in lm.columns if c.startswith("w_")]
df = (clean.merge(lm[["path"] + wcols], on="path")
      .sort_values(["step_folder", "t"]).reset_index(drop=True))
gap = df.groupby("step_folder")["t"].diff().dt.total_seconds()
burst = pd.Series((gap.isna() | (gap > 5)).cumsum().values, index=df.index)

X = compute_features(df)
fgroup = {f: group_of(f) for f in X.columns}


def abs_z(frame, ref, glob):
    scale = np.maximum(ref.std(), TOLERANCE * glob) + 1e-9
    return ((frame - ref.median()) / scale).abs()


def body_part_scores(z):
    return pd.DataFrame({g: z[[f for f in z.columns if fgroup[f] == g]].mean(axis=1)
                         for g in GROUP_NAMES})


rows, attrib = [], []
for asana in ASANAS:
    a = df["asana"] == asana
    glob = X[a & (df["is_correct"] == 1)].std()
    for step in sorted(df.loc[a, "step"].unique()):
        s = a & (df["step"] == step)
        c, w = s & (df["is_correct"] == 1), s & (df["is_correct"] == 0)
        nb = burst[c].nunique()
        if c.sum() < 40 or w.sum() < 40 or nb < 2:
            continue
        Xc, bc = X[c], burst[c].values

        # correct frames: reference built WITHOUT the held-out bursts
        z_c = pd.DataFrame(np.nan, index=Xc.index, columns=X.columns)
        for tr, te in GroupKFold(min(5, nb)).split(Xc, groups=bc):
            z_c.iloc[te] = abs_z(Xc.iloc[te], Xc.iloc[tr], glob).values
        gs_c = body_part_scores(z_c)
        gs_w = body_part_scores(abs_z(X[w], Xc, glob))

        sc_c, sc_w = gs_c.max(axis=1), gs_w.max(axis=1)
        auc = roc_auc_score([0] * len(sc_c) + [1] * len(sc_w), pd.concat([sc_c, sc_w]))
        rows.append({"asana": asana, "step": step, "n_correct": int(c.sum()),
                     "n_wrong": int(w.sum()), "auroc": auc})

        for idx, g in gs_w.idxmax(axis=1).items():
            parts = str(df.at[idx, "error_parts"]).split("|")
            targets = {PART2GROUP[p] for p in parts if p in PART2GROUP}
            if targets:
                attrib.append({"asana": asana, "hit": g in targets,
                               "chance": len(targets) / len(GROUP_NAMES),
                               "single": next(iter(targets)) if len(targets) == 1 else None})

res = pd.DataFrame(rows)
print("Stages evaluated (stages with too few frames are skipped):")
print(res.to_string(index=False, float_format="{:.2f}".format))
print("\nMean detection AUROC per asana (0.5 = no better than chance):")
print(res.groupby("asana")["auroc"].mean().round(3).to_string())

at = pd.DataFrame(attrib)
print("\nWhich body part to fix: top-1 hit rate vs chance")
print(at.groupby("asana")[["hit", "chance"]].mean().round(3).to_string())
print(f"\nOverall: hit {at['hit'].mean():.3f} vs chance {at['chance'].mean():.3f}  ({len(at)} wrong frames)")
print("\nBy mistake type (single-region errors only):")
print(at[at["single"].notna()].groupby("single")
      .agg(hit=("hit", "mean"), chance=("chance", "mean"), n=("hit", "size")).round(3).to_string())